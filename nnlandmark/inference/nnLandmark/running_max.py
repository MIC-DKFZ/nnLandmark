"""
Running maximum over sliding-window patches (opt-in: nnLM_predict --running_max).

The default prediction averages the Gaussian-weighted logits of all sliding-window patches (and of all folds) into a
full (C, X, Y, Z) volume, resamples it to the original geometry and takes the peak of every landmark there. For large
images this volume dominates memory and export time.

With the running maximum, only the highest logit of every landmark seen so far, and its position, are kept while the
patches are predicted. Every patch is predicted by all folds and their logits are averaged (as in the default, so the
fold ensemble is kept; test-time mirroring is averaged too). Memory no longer depends on the image size. Differences
to the default:
- overlapping patches are not Gaussian-weighted and averaged. Instead, every patch only proposes peaks in the voxels
  it "owns": those for which it is the most central patch (nearest patch centre along every axis; the image borders
  belong to the outermost patches). The owned regions tile the image, so every voxel is considered exactly once, from
  the patch that sees it with the most context, like the Gaussian weighting, which trusts patch centres most. Without
  this, peaks near the inner border of a patch (little context) can win;
- the peak is found on the preprocessed grid and mapped to the original voxel grid (the logits are not resampled);
- only the landmark JSON is written (no segmentation, no probabilities).
"""
import json
import sys
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
from batchgenerators.utilities.file_and_folder_operations import load_json

from nnlandmark.utilities.plans_handling.plans_handler import PlansManager


@dataclass
class RunningMaxResult:
    peak_values: torch.Tensor  # (C,) float32, cpu: highest logit of every landmark
    peak_coordinates: torch.Tensor  # (C, 3) int64, cpu: its position in the (unpadded) preprocessed array
    prediction_shape: Tuple[int, int, int]  # spatial shape of the (unpadded) preprocessed array

    @staticmethod
    def create(num_channels: int, prediction_shape: Sequence[int]) -> "RunningMaxResult":
        return RunningMaxResult(peak_values=torch.full((num_channels,), -float('inf'), dtype=torch.float32),
                                peak_coordinates=torch.zeros((num_channels, 3), dtype=torch.int64),
                                prediction_shape=tuple(int(i) for i in prediction_shape))

    def update(self, patch_logits: torch.Tensor, patch_origin: Sequence[int],
               valid_bounds: Sequence[Tuple[int, int]],
               owned_bounds: Optional[Sequence[Tuple[int, int]]] = None) -> None:
        """
        patch_logits: (C, dx, dy, dz) logits of one patch whose first voxel is at patch_origin in the padded array.
        valid_bounds: (start, stop) of the unpadded image inside the padded array, per spatial axis. Padded voxels
        never become a peak.
        owned_bounds: optional (start, stop) per axis in the padded array (see owned_regions): only voxels inside them
        can become a peak.
        """
        search = valid_bounds if owned_bounds is None else \
            [(max(v[0], r[0]), min(v[1], r[1])) for v, r in zip(valid_bounds, owned_bounds)]
        lo = [max(b[0] - o, 0) for b, o in zip(search, patch_origin)]
        hi = [min(b[1] - o, s) for b, o, s in zip(search, patch_origin, patch_logits.shape[1:])]
        if any(h <= l for l, h in zip(lo, hi)):
            return  # nothing of the image (or of the owned region) in this patch
        valid = patch_logits[:, lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
        values, flat_index = valid.reshape(valid.shape[0], -1).max(dim=1)
        values = values.float().cpu()
        if not torch.isfinite(values).all():
            raise RuntimeError('Encountered NaN or inf in the predicted logits. Aborting...')
        local = torch.stack(torch.unravel_index(flat_index, valid.shape[1:]), dim=1).cpu()
        coordinates = local + torch.tensor([l + o - b[0] for l, o, b in zip(lo, patch_origin, valid_bounds)])
        better = values > self.peak_values
        self.peak_values[better] = values[better]
        self.peak_coordinates[better] = coordinates[better]



def owned_regions(patch_origins: Sequence[Sequence[int]], patch_size: Sequence[int]) -> List[List[Tuple[int, int]]]:
    """
    For every sliding-window patch (its first voxel in the padded array), the (start, stop) per axis of the voxels it
    owns: those whose nearest patch centre along that axis is this patch's. The outermost patches own everything up to
    the image border. The regions of a regular sliding-window grid tile the padded array and each lies inside its patch.
    """
    starts = [sorted({int(o[d]) for o in patch_origins}) for d in range(len(patch_size))]
    per_axis = []
    for d, st in enumerate(starts):
        bounds = {}
        for i, s in enumerate(st):
            # voxel v is at least as close to this centre (s + (p - 1) / 2) as to the previous/next one
            lo = -sys.maxsize if i == 0 else (st[i - 1] + s + patch_size[d] - 1) // 2 + 1
            hi = sys.maxsize if i == len(st) - 1 else (s + st[i + 1] + patch_size[d] - 1) // 2 + 1
            bounds[s] = (lo, hi)
        per_axis.append(bounds)
    return [[per_axis[d][int(o[d])] for d in range(len(patch_size))] for o in patch_origins]

def export_running_max_prediction(result: RunningMaxResult,
                                  properties_dict: dict,
                                  plans_manager: PlansManager,
                                  dataset_json_dict_or_file: Union[dict, str],
                                  output_file_truncated: Union[str, None] = None) -> dict:
    """
    Maps every landmark's peak to the original voxel grid and returns the landmark dict in the format of
    export_prediction_from_logits ({"1": {"coordinates": [x, y, z], "likelihood": p}, ...}). If
    output_file_truncated is given, it is also written to output_file_truncated + '.json'.
    """
    if isinstance(dataset_json_dict_or_file, str):
        dataset_json_dict_or_file = load_json(dataset_json_dict_or_file)
    class_ids = list(plans_manager.get_label_manager(dataset_json_dict_or_file).foreground_labels)
    assert len(class_ids) == len(result.peak_values), \
        f'{len(result.peak_values)} predicted channels but {len(class_ids)} landmarks in dataset.json'

    prediction_shape = np.array(result.prediction_shape, dtype=np.float64)
    cropped_shape = np.array(properties_dict['shape_after_cropping_and_before_resampling'], dtype=np.float64)
    bbox_start = np.array([b[0] for b in properties_dict['bbox_used_for_cropping']], dtype=np.float64)
    shape_before_cropping = np.array(properties_dict['shape_before_cropping'], dtype=np.float64)
    transpose_backward = list(plans_manager.transpose_backward)

    out = {}
    for c, class_id in enumerate(class_ids):
        p = result.peak_coordinates[c].numpy().astype(np.float64)
        # preprocessed grid -> cropped grid (voxel centres; identity if no resampling was needed)
        p = np.rint((p + 0.5) * cropped_shape / prediction_shape - 0.5)
        p = np.clip(p, 0, cropped_shape - 1) + bbox_start  # undo cropping
        p = np.clip(p, 0, shape_before_cropping - 1).astype(np.int64)
        z, y, x = p[transpose_backward]  # undo transpose_forward; the JSON stores (x, y, z)
        likelihood = torch.sigmoid(result.peak_values[c].double()).item()
        out[str(int(class_id))] = {"coordinates": [int(x), int(y), int(z)], "likelihood": float(likelihood)}

    if output_file_truncated is not None:
        with open(output_file_truncated + ".json", "w") as f:
            json.dump(out, f, indent=4)
    return out
