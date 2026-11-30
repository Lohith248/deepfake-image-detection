TensorFlow export of the ConvNeXt-T and Swin-S members; the CLIP and DINOv2 members are PyTorch only.

# TensorFlow export of ConvNeXt-Tiny and Swin-S

The PyTorch inference script is the primary deliverable. The TensorFlow SavedModel in `sm_ensemble/` is an equivalent alternative, not a replacement.

## What it is
- Source: `../model_weights.pt` (ConvNeXt-Tiny + Swin-S, equal mean of the two logits).
- Path: PyTorch -> ONNX (opset 17, static 1x3x224x224, simplified with onnxsim) -> onnx2tf SavedModel (NHWC), one per member, then combined into `sm_ensemble` (about 298 MB).
- `sm_ensemble` input: normalised NHWC float32 `[N,224,224,3]`. Outputs: per-member `logits` and `prob` = sigmoid of the float64 mean of the two logits.
- Preprocessing is the same as the PyTorch script (`decode_rgb`, /255, ImageNet mean/std) except for HWC layout.

## Run
```
pip install tensorflow numpy Pillow torch
python inference_tf.py --test_dir DIR --weights sm_ensemble --output predictions.csv
```
Run it from this folder or by path. It finds `deepfake_core_x1.py` in this folder or in the folder above (the submission package root), so it works as shipped. torch is imported by `deepfake_core_x1` but not used for compute. Same output format as the PyTorch script; it needs no GPU. Tested here with tensorflow 2.21.0 (see below).

## Scripts (`export-scripts/`, reference copies as they were run)
- `export_tf.py` (`--stage onnx|convert|combine|all`): builds the ONNX files, calls `convert_tf.py` per member, combines the SavedModels.
- `convert_tf.py <name>`: onnx2tf conversion. Replaces onnx2tf's sample-image download with random data.
- `check_onnx.py`, `check_equivalence.py`: the checks below. `common.py`: the 64 pool images (train folder only) and preprocessing.
- `equivalence.txt`, `onnx_check.txt`, `sha256_sm_ensemble.txt`: their saved output.

These scripts are provided for reading and re-export, not for the judges' run. They expect the project layout (paths at the top of `common.py`: a pool manifest, the training images, the weights bundle) and import `deepfake_core_x1` from the folder they are run in, so copy `../deepfake_core_x1.py` next to them to use them. The organiser data is not included.

## Equivalence results
Original check (export machine) on the first 64 images of the train pool manifest (`export-scripts/onnx_check.txt`, `export-scripts/equivalence.txt`). No test-set images were used.

| Check | Result |
|---|---|
| ONNX vs torch, max abs logit diff | convnext_tiny 1.81e-5, swin_s 1.79e-5 |
| TF vs PyTorch, max abs logit diff | convnext_tiny 1.34e-5, swin_s 2.00e-5 |
| TF vs PyTorch, max abs probability diff | 5.5e-7 |
| Labels identical | yes (28/64 positive) |
| CPU time, 64 images | TF 11.7 s, PyTorch 11.0 s |

Pass rule in `check_equivalence.py`: max prob diff <= 1e-4 and identical labels. Result: PASS. The CPU timing is one run on one machine and is not a T4 measurement.

Re-check of loading and parity on 13 Nov 2026 with tensorflow 2.21.0 (fresh Python 3.10 environment, CPU, `inference_tf.py` as shipped here, against the PyTorch script on CPU): 20 training-pool images, max abs probability difference 1.14e-6, 0 label differences.
## sha256 of `sm_ensemble` (`export-scripts/sha256_sm_ensemble.txt`)
```
2dc56fba1fa36c76ef5b16fb32bfaff65c933f69cbdd02c7ad445546bdd60495  fingerprint.pb
d512ca1410037e470026fc8e3130194e16a89dfa8a5a538fde4b656ba450d643  saved_model.pb
611e01ee5e06af5a20a27b9a6c1a1e01a0cb4239867df9dae84f61423c275025  variables/variables.data-00000-of-00001
ad2f553522afdfe3bbe162330072d51aacc3b7f997169de3c68eac7c673a64f4  variables/variables.index
```

## Library versions
The versions of the export toolchain (torch/ONNX/onnxsim/onnx2tf/TensorFlow at export time) were not recorded, so we cannot state them. What we can state: the SavedModel loads and runs with tensorflow 2.21.0, and parity was re-checked with that version on 13 Nov 2026 (20 images: max abs probability difference 1.14e-6, labels identical). The original 64-image check above (5.5e-7) used the export-time versions.
