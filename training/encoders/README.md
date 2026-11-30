# Training code for the CLIP and DINOv2 members

These are the training and check scripts for the two encoder members (E1 = CLIP ViT-L/14, E2 = DINOv2 ViT-L/14 with registers).

| File | What it does |
|---|---|
| `train_enc.py` | Trains one encoder member. It imports the shared pipeline (`train_p1.py`, `deepfake_core.py`, `e1_transforms.py`, `e1_metrics.py`) from `../source-code.zip`. |
| `run_queue.sh` | The exact queue of runs that produced the fits. |
| `parity_check.py` | Checks that the shipped encoder code gives the same logits as the training run. |
| `fp_delta.py` | Measures the difference between FP16 and FP32 inference. |
| `time_v4.sh` | The timing harness. |
| `SOURCE-HASHES.txt` | SHA-256 of the scripts as they were run. |

`../tools/make_encoder_bundle.py` merged each trained checkpoint with its base weights into the files in `../encoders/`.

## To retrain

1. Unzip `../source-code.zip`.
2. Copy `train_enc.py` into the unzipped source root, next to `train_p1.py`.
3. Run it there with the settings in `run_queue.sh`.

The `inference_script.py` inside `source-code.zip` covers only ConvNeXt-Tiny and Swin-S. For inference with all four members, use the script in this package's top folder.
