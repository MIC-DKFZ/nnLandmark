from typing import Union, List
import os, json
import numpy as np
import torch
from acvl_utils.cropping_and_padding.bounding_boxes import insert_crop_into_image
from batchgenerators.utilities.file_and_folder_operations import load_json, save_pickle, join

from nnlandmark.paths import nnLM_raw
from nnlandmark.configuration import default_num_processes
from nnlandmark.training.dataloading.nnunet_dataset import nnUNetDatasetBlosc2
from nnlandmark.utilities.label_handling.label_handling import LabelManager
from nnlandmark.utilities.plans_handling.plans_handler import PlansManager, ConfigurationManager


@torch.inference_mode()
def convert_probabilities_to_segmentation(predicted_probabilities: torch.Tensor) -> torch.Tensor:
    """
    predicted_probabilities: (C, X, Y[, Z]) after nonlinearity.
    For each channel, keep the 27 highest voxels as segmentation.
    """

    seg = torch.zeros_like(predicted_probabilities[0], dtype=torch.int16)
    C, *spatial = predicted_probabilities.shape
    N = int(torch.tensor(spatial).prod())
    k = min(27, N)

    for ch, cls_id in enumerate(range(C)):
        flat = predicted_probabilities[ch].flatten()
        top_idx = torch.topk(flat, k).indices
        coords = torch.unravel_index(top_idx, spatial)
        seg[coords] = cls_id+1

    return seg


def convert_predicted_logits_to_segmentation_with_correct_shape(predicted_logits: Union[torch.Tensor, np.ndarray],
                                                                plans_manager: PlansManager,
                                                                configuration_manager: ConfigurationManager,
                                                                label_manager: LabelManager,
                                                                properties_dict: dict,
                                                                return_probabilities: bool = False,
                                                                num_threads_torch: int = default_num_processes):
    old_threads = torch.get_num_threads()
    torch.set_num_threads(num_threads_torch)

    segmentation_reverted_cropping, predicted_probabilities = _segmentation_and_cropped_probabilities(
        predicted_logits, plans_manager, configuration_manager, label_manager, properties_dict)

    # revert cropping
    predicted_probabilities = label_manager.revert_cropping_on_probabilities(predicted_probabilities,
                                                                                properties_dict[
                                                                                    'bbox_used_for_cropping'],
                                                                                properties_dict[
                                                                                    'shape_before_cropping'])
    predicted_probabilities = predicted_probabilities.cpu().numpy()
    # revert transpose
    predicted_probabilities = predicted_probabilities.transpose([0] + [i + 1 for i in
                                                                        plans_manager.transpose_backward])
    torch.set_num_threads(old_threads)

    return segmentation_reverted_cropping, predicted_probabilities


def _segmentation_and_cropped_probabilities(predicted_logits: Union[torch.Tensor, np.ndarray],
                                            plans_manager: PlansManager,
                                            configuration_manager: ConfigurationManager,
                                            label_manager: LabelManager,
                                            properties_dict: dict):
    """
    Resampling, sigmoid and the segmentation in the original geometry. The probabilities are returned as they are,
    i.e. still cropped to 'bbox_used_for_cropping' and in the transposed (preprocessed) axis order.
    """
    # resample to original shape
    spacing_transposed = [properties_dict['spacing'][i] for i in plans_manager.transpose_forward]
    current_spacing = configuration_manager.spacing if \
        len(configuration_manager.spacing) == \
        len(properties_dict['shape_after_cropping_and_before_resampling']) else \
        [spacing_transposed[0], *configuration_manager.spacing]
    predicted_logits = configuration_manager.resampling_fn_probabilities(predicted_logits,
                                            properties_dict['shape_after_cropping_and_before_resampling'],
                                            current_spacing,
                                            [properties_dict['spacing'][i] for i in plans_manager.transpose_forward])
    # return value of resampling_fn_probabilities can be ndarray or Tensor but that does not matter because
    # apply_inference_nonlin will convert to torch
    if isinstance(predicted_logits, np.ndarray):
            predicted_logits = torch.from_numpy(predicted_logits)
    predicted_probabilities = torch.sigmoid(predicted_logits)
    segmentation = convert_probabilities_to_segmentation(predicted_probabilities)
    del predicted_logits

    # put segmentation in bbox (revert cropping)
    segmentation_reverted_cropping = np.zeros(properties_dict['shape_before_cropping'],
                                              dtype=np.uint8 if len(label_manager.foreground_labels) < 255 else np.uint16)
    segmentation_reverted_cropping = insert_crop_into_image(segmentation_reverted_cropping, segmentation, properties_dict['bbox_used_for_cropping'])
    del segmentation

    # segmentation may be torch.Tensor but we continue with numpy
    if isinstance(segmentation_reverted_cropping, torch.Tensor):
        segmentation_reverted_cropping = segmentation_reverted_cropping.cpu().numpy()

    # revert transpose
    segmentation_reverted_cropping = segmentation_reverted_cropping.transpose(plans_manager.transpose_backward)

    return segmentation_reverted_cropping, predicted_probabilities

# ──────────────────────────────────────────────────────────────────────────────
#    returns (coord_tuple_or_None, likelihood)
#    coords are (x, y, z); likelihood is float in [0,1].
# ──────────────────────────────────────────────────────────────────────────────
def _extract_landmark_coord_and_likelihood(probs_zyx: np.ndarray,
                                           top_percent: float = 0.5):
    """
    probs_zyx: (Z, Y, X) ndarray with probabilities in [0,1].
    - Drop exact 1.0 plateaus (set to 0) to avoid degenerate flats.
    - Optionally restrict to the top `top_percent`% positive voxels.
    Returns:
      ( (x, y, z), likelihood_float ) or (None, 0.0) if empty.
    """
    a = np.asarray(probs_zyx, dtype=np.float32, order='C').copy()
    a[a == 1.0] = 0.0  # drop perfect plateaus as in your current logic

    if not np.any(a > 0):
        return None, 0.0

    # Mask to top k% of positive voxels (by value), default 0.5%
    vals = a[a > 0]
    n = vals.size
    k = max(1, int(np.ceil(n * (top_percent / 100.0))))
    if k < n:
        thr = np.partition(vals, n - k)[n - k]
        mask = a >= thr
    else:
        mask = a > 0

    if not np.any(mask):
        # Fall back to simple global argmax
        z, y, x = np.unravel_index(int(np.argmax(a)), a.shape)
        return (int(x), int(y), int(z)), float(a[z, y, x])

    # Argmax within mask
    masked = np.where(mask, a, 0.0)
    z, y, x = np.unravel_index(int(np.argmax(masked)), masked.shape)
    return (int(x), int(y), int(z)), float(a[z, y, x])


def _extract_landmark_coord_and_likelihood_from_crop(probs_cropped: np.ndarray,
                                                     bbox: List[List[int]],
                                                     shape_before_cropping: List[int],
                                                     transpose_backward: List[int],
                                                     top_percent: float = 0.5):
    """
    Same result as _extract_landmark_coord_and_likelihood on this channel after revert_cropping_on_probabilities
    and the backward transpose, without building the full-size volume.

    probs_cropped: one channel, cropped to bbox, in the transposed (preprocessed) axis order.
    Outside the bbox the reverted volume is 0 (or 1.0 in channel 0, which is set to 0 first), so these voxels
    never take part: the positive values, the top-k threshold and the masked argmax only involve the crop.
    The crop keeps the C-order scan order of the full volume, so argmax picks the same first maximum.
    """
    # the part of the crop that revert_cropping_on_probabilities (insert_crop_into_image) writes into the volume
    crop_slices, offset = [], []
    for (lo, hi), size in zip(bbox, shape_before_cropping):
        lo, hi = int(lo), int(hi)
        if hi <= 0 or lo >= size:
            return None, 0.0  # nothing is inserted
        img_lo, img_hi = max(lo, 0), min(hi, size)
        crop_slices.append(slice(img_lo - lo, img_lo - lo + img_hi - img_lo))
        offset.append(img_lo)
    probs_cropped = probs_cropped[tuple(crop_slices)]

    # revert transpose (on the crop only)
    a = np.array(np.asarray(probs_cropped).transpose(transpose_backward), dtype=np.float32, order='C')
    offset = [offset[i] for i in transpose_backward]
    if a.ndim == 2:  # (Y, X) -> (1, Y, X), as in export_prediction_from_logits
        a, offset = a[None], [0, *offset]

    a[a == 1.0] = 0.0  # drop perfect plateaus, as in _extract_landmark_coord_and_likelihood

    if not np.any(a > 0):
        return None, 0.0

    # Mask to top k% of positive voxels (by value), default 0.5%
    vals = a[a > 0]
    n = vals.size
    k = max(1, int(np.ceil(n * (top_percent / 100.0))))
    if k < n:
        thr = np.partition(vals, n - k)[n - k]
        mask = a >= thr
    else:
        mask = a > 0
    del vals

    if not np.any(mask):
        z, y, x = np.unravel_index(int(np.argmax(a)), a.shape)
    else:
        # Argmax within mask
        np.putmask(a, ~mask, 0.0)
        z, y, x = np.unravel_index(int(np.argmax(a)), a.shape)
    lik = float(a[z, y, x])
    return (int(x) + offset[2], int(y) + offset[1], int(z) + offset[0]), lik


# ──────────────────────────────────────────────────────────────────────────────
#    Assumes `probabilities_final` is (C, Z, Y, X) after all reversals!
# ──────────────────────────────────────────────────────────────────────────────
def export_prediction_from_logits(predicted_array_or_file: Union[np.ndarray, torch.Tensor],
                                  properties_dict: dict,
                                  configuration_manager: ConfigurationManager,
                                  plans_manager: PlansManager,
                                  dataset_json_dict_or_file: Union[dict, str],
                                  output_file_truncated: str,
                                  save_probabilities: bool = False,
                                  num_threads_torch: int = default_num_processes):

    if isinstance(dataset_json_dict_or_file, str):
        dataset_json_dict_or_file = load_json(dataset_json_dict_or_file)

    label_manager = plans_manager.get_label_manager(dataset_json_dict_or_file)

    # Convert & resample back to original geometry. The landmark coordinates are taken from the cropped
    # probabilities, one channel at a time, instead of from a full-size (C, Z, Y, X) probability volume and its
    # float32 copies; the result is the same (see _extract_landmark_coord_and_likelihood_from_crop).
    old_threads = torch.get_num_threads()
    torch.set_num_threads(num_threads_torch)
    segmentation_final, probs_cropped = _segmentation_and_cropped_probabilities(
        predicted_array_or_file, plans_manager, configuration_manager, label_manager, properties_dict)
    torch.set_num_threads(old_threads)
    del predicted_array_or_file

    # ── save multi-label segmentation (nnU-Net writer handles header/affine etc.)
    rw = plans_manager.image_reader_writer_class()
    rw.write_seg(segmentation_final, output_file_truncated + dataset_json_dict_or_file['file_ending'],
                 properties_dict)
    del segmentation_final

    # ── build flat per-class JSON (keys "1","2",..., no case wrapper), incl. likelihood
    if isinstance(probs_cropped, torch.Tensor):
        probs_cropped = probs_cropped.detach().cpu().numpy()

    # Foreground labels are the class ids (usually 1..C)
    class_ids = list(label_manager.foreground_labels)

    out_json = {}
    for ch, cls_id in enumerate(class_ids):
        coord, lik = _extract_landmark_coord_and_likelihood_from_crop(
            probs_cropped[ch], properties_dict['bbox_used_for_cropping'], properties_dict['shape_before_cropping'],
            plans_manager.transpose_backward)  # returns (x,y,z), float
        if coord is None:
            out_json[str(int(cls_id))] = {
                "coordinates": [None, None, None],
                "likelihood": 0.0
            }
        else:
            x, y, z = coord
            out_json[str(int(cls_id))] = {
                "coordinates": [int(x), int(y), int(z)],
                "likelihood": float(lik)
            }

    with open(output_file_truncated + ".json", "w") as f:
        json.dump(out_json, f, indent=4)


def resample_and_save(predicted: Union[torch.Tensor, np.ndarray], target_shape: List[int], output_file: str,
                      plans_manager: PlansManager, configuration_manager: ConfigurationManager, properties_dict: dict,
                      dataset_json_dict_or_file: Union[dict, str], num_threads_torch: int = default_num_processes,
                      dataset_class=None) \
        -> None:

    old_threads = torch.get_num_threads()
    torch.set_num_threads(num_threads_torch)

    if isinstance(dataset_json_dict_or_file, str):
        dataset_json_dict_or_file = load_json(dataset_json_dict_or_file)

    spacing_transposed = [properties_dict['spacing'][i] for i in plans_manager.transpose_forward]
    # resample to original shape
    current_spacing = configuration_manager.spacing if \
        len(configuration_manager.spacing) == len(properties_dict['shape_after_cropping_and_before_resampling']) else \
        [spacing_transposed[0], *configuration_manager.spacing]
    target_spacing = configuration_manager.spacing if len(configuration_manager.spacing) == \
        len(properties_dict['shape_after_cropping_and_before_resampling']) else \
        [spacing_transposed[0], *configuration_manager.spacing]
    predicted_array_or_file = configuration_manager.resampling_fn_probabilities(predicted,
                                                                                target_shape,
                                                                                current_spacing,
                                                                                target_spacing)

    # create segmentation (argmax, regions, etc)
    label_manager = plans_manager.get_label_manager(dataset_json_dict_or_file)
    segmentation = label_manager.convert_logits_to_segmentation(predicted_array_or_file)
    # segmentation may be torch.Tensor but we continue with numpy
    if isinstance(segmentation, torch.Tensor):
        segmentation = segmentation.cpu().numpy()

    if dataset_class is None:
        nnUNetDatasetBlosc2.save_seg(segmentation.astype(dtype=np.uint8 if len(label_manager.foreground_labels) < 255 else np.uint16), output_file)
    else:
        dataset_class.save_seg(segmentation.astype(dtype=np.uint8 if len(label_manager.foreground_labels) < 255 else np.uint16), output_file)
    torch.set_num_threads(old_threads)
