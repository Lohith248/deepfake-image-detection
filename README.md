# Four Eyes on a Face: real vs AI-manipulated face classifier

Submission by **Lohith** (team **lohithpasumarthi25**) for the Deepfake ML Hackathon, Synergy '26, IIIT Bangalore.

The model averages four networks: ConvNeXt-Tiny, Swin-S, CLIP ViT-L/14 and DINOv2 ViT-L/14. It takes a 224x224 face image and outputs label 0 (real) or 1 (AI-manipulated) with a confidence that the image is fake.

| | |
|---|---|
| Validation AUC (5 folds, out-of-fold) | **0.9116** |
| F1 at threshold 0.5 | 0.881 |
| Time for 3,000 images on a Tesla T4 | **132.7 s** (whole script, start to exit) |
| Training data | only the 7,000 provided images |

**Read first:** [`docs/report.pdf`](docs/report.pdf) (2 pages). The full write-up is [`docs/technical-report.pdf`](docs/technical-report.pdf) (12 pages).

This repository is the final submission (15 Nov 2026). An earlier two-model version, with the experiments that failed, is in [`docs/pair-baseline/`](docs/pair-baseline/).

## Run it

The weights are on the [v2.0 release](https://github.com/Lohith248/deepfake-image-detection/releases/tag/v2.0), not in the git tree. Get them first, from the repository root:

```
gh release download v2.0 -R Lohith248/deepfake-image-detection -p model_weights.pt
gh release download v2.0 -R Lohith248/deepfake-image-detection -p "E*.pt" -D encoders
```

Python 3.10, then:

```
pip install -r requirements.txt
python inference_script.py --test_dir ./test/images/ --weights ./model_weights.pt --output predictions.csv
```

Three things to know before running:

1. **Keep the files together and run from inside this folder.** The model is three weight files: `model_weights.pt`, `encoders/E1_clip_vit_l14.pt` and `encoders/E2_dinov2_vit_l14_reg4.pt`. The script also needs `deepfake_core_x1.py`, `deepfake_encoders.py` and `release_policy.json`.
2. **Put the encoders in `encoders/`.** The download command above does this.
3. **No internet is needed.** All weights are loaded from the files here. Nothing is downloaded.

`inferencescript.py` is the same script under the other spelling used on the Unstop page.

## What is in this repository

| Part | Files |
|---|---|
| Inference | `inference_script.py` (alias `inferencescript.py`), `deepfake_core_x1.py`, `deepfake_encoders.py`, `release_policy.json`, `requirements.txt` |
| Training, ConvNeXt-Tiny and Swin-S | `training/` (scripts, frozen protocols, checks) |
| Training, CLIP and DINOv2 | `training/encoders/`, `tools/make_encoder_bundle.py` |
| Reports | `docs/report.pdf`, `docs/technical-report.pdf`, `report-latex/` (source of `report.pdf`) |
| Logs | `logs/`: loss curves, per-fold metrics, timing and install checks |
| Grad-CAM and attention maps | `gradcam/` (all four members, with a README) |
| TensorFlow export | `tensorflow/` (scripts and checks for ConvNeXt-Tiny and Swin-S) |
| Experiments that were not adopted | `experiments/`, `docs/pair-baseline/` |
| Records | `provenance.json`, `SHA256SUMS`, `licenses/`, `LICENSE` (MIT, for our code) |
| [Release v2.0](https://github.com/Lohith248/deepfake-image-detection/releases/tag/v2.0) | `model_weights.pt` (307 MB), `E1_clip_vit_l14.pt` (1.21 GB), `E2_dinov2_vit_l14_reg4.pt` (1.22 GB), `sm_ensemble.zip` (TensorFlow SavedModel), `predictions.csv`, `source-code.zip` (training code with the fold manifests) |

The submitted package kept some files in other places: `source-encoders/` is `training/encoders/` here, `source-code.zip` is unpacked in `training/`, `tensorflow-savedmodel/` is `tensorflow/`, and both PDFs were in the top folder. The READMEs in those folders and `SHA256SUMS` use the package names. The dataset belongs to the organisers and is not included.

## The model

Each member outputs one logit. The final score is the plain mean of the four logits passed through a sigmoid, and the label is 1 when the score is at least 0.5. No ensemble weights or thresholds are fitted.

| Member | Base checkpoint | Licence | What is fine-tuned | Precision at inference |
|---|---|---|---|---|
| ConvNeXt-Tiny | torchvision, ImageNet-1K | BSD-3 (code) | all 28.6 M parameters | FP32 |
| Swin-S | torchvision, ImageNet-1K | BSD-3 (code) | all 49.6 M parameters | FP32 |
| CLIP ViT-L/14 (E1) | timm `vit_large_patch14_clip_224.openai` | MIT | LayerNorms and a linear head (102,400 + 1,025 parameters) | FP16 |
| DINOv2 ViT-L/14 with 4 registers (E2) | timm `vit_large_patch14_reg4_dinov2.lvd142m` | Apache-2.0 | LoRA (r=16, alpha=32) on attention qkv and proj, LayerNorms and a linear head (about 2.46 M parameters) | FP16 |

CLIP and DINOv2 are general-purpose vision models, not deepfake detectors. CLIP was pre-trained on web image-text pairs and DINOv2 by self-supervision on the LVD-142M image collection. The organisers confirmed that such models are allowed when the report names them.

Exact sources:

- **E1:** https://huggingface.co/timm/vit_large_patch14_clip_224.openai, revision `18d0535469bb561bf468d76c1d73aa35156c922b`; upstream https://github.com/openai/CLIP. Base file `pytorch_model.bin` (1,710,633,285 bytes), SHA-256 `eb70c15b117effa76315db43fcbd9f32a655292fc861798343939a02f561c6ae`. Licence text: `licenses/CLIP-LICENSE-MIT.txt` (the OpenAI repository is MIT; the timm card tags apache-2.0).
- **E2:** https://huggingface.co/timm/vit_large_patch14_reg4_dinov2.lvd142m, revision `f3c408e77602bb412aa65fb03dfa0d5f95cb3832`; upstream https://github.com/facebookresearch/dinov2. Base file `model.safetensors` (1,217,515,128 bytes), SHA-256 `c893d72294d4c327e631ff92f428dbc14c4f93cb5581b6c5f9d89bb5d17def27`. Licence text: `licenses/DINOv2-LICENSE-Apache-2.0.txt`.
- **ConvNeXt-Tiny and Swin-S:** torchvision's published ImageNet-1K weights. Hashes are in `provenance.json`.
- timm (Apache-2.0, `licenses/timm-LICENSE-Apache-2.0.txt`) supplies architecture code only.

Each file in `encoders/` holds the base weights merged with our fine-tuned parameters, stored in FP32.

## Training

- **Data.** Only the provided training set. ConvNeXt-Tiny and Swin-S were fitted on all 7,000 images. CLIP and DINOv2 were fitted on the 5,950-image development pool (the 1,050 holdout images were not used for them). No external data, no pseudo-labels, and test images were never used.
- **Loss.** Generalized Cross Entropy with q = 0.7 for all four members, because about 9% of the training labels behave like random flips (see `docs/report.pdf`, Section 5).
- **ConvNeXt-Tiny and Swin-S.** AdamW, 20 epochs, batch 32, EMA 0.999, seed 17. Code and full settings: `training/`.
- **CLIP and DINOv2.** AdamW, batch 32, 10 epochs (1 warm-up, then cosine), seed 17, mixed-precision training, last epoch kept. Learning rate 3e-4 (CLIP) or 2e-4 (DINOv2) on the tuned layers and 1e-3 on the head. Code: `training/encoders/train_enc.py`; the exact queue we ran: `training/encoders/run_queue.sh`.

## Results on validation data

All numbers are out-of-fold on five grouped folds of the development pool. The folds were also used to choose the design, so these are validation numbers and not test estimates.

| | ConvNeXt-Tiny + Swin-S | All four members |
|---|---|---|
| Mean AUC over 5 folds | 0.9071 | **0.9116** |
| Pooled AUC (5,950 images) | 0.9066 | **0.9114** |

The gain per fold is +0.0032, +0.0005, +0.0074, +0.0036 and +0.0078. The 95% bootstrap interval of the pooled gain is +0.0030 to +0.0067. About 9% flipped labels cap the measurable AUC near 0.91. We have no local data with unseen generators, so we make no measured claim about transfer to new manipulation methods.

## Time and hardware

Whole script on 3,000 images, batch 64, timed from process start to exit:

| GPU | Time |
|---|---|
| Tesla T4 (Kaggle, 16 GB) | **132.7 s** median (runs of 132.1 s and 133.3 s; first run 129.4 s) |
| RTX 3060 Laptop (6 GB) | about 2 minutes (119 s to 124 s across sessions; a laptop's speed varies) |
| RTX 5060 Ti | 66.6 s and 66.4 s |

- All runs exit with code 0 and write 3,000 rows. All are inside the 5-minute tier for full efficiency marks.
- With the encoders in FP32 the RTX 5060 Ti takes 268.9 s, about four times slower. To try it, set `"encoder_precision": "fp32"` in `release_policy.json`.
- On a CPU the script runs but needs about 2.8 s per image, so use a GPU.
- Package size: about 3.1 GB (the two encoder files are 2.4 GB of it). The limit is 5 GB.

## Install notes

`requirements.txt` pins torch 2.7.1, torchvision 0.22.1, timm 1.0.22 and the other packages.

- **Linux:** `pip install -r requirements.txt` installs the CUDA 12.6 build, which supports the T4.
- **Windows:** plain PyPI installs a CPU-only torch. Use the CUDA wheels instead:
  ```
  python -m venv venv
  venv\Scripts\python -m pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu126
  ```
  Check with `python -c "import torch;print(torch.__version__, torch.cuda.is_available())"`. It should print `2.7.1+cu126 True`.
- A very new GPU such as the RTX 5060 Ti needs the CUDA 12.8 build of torch 2.7.1.

## How the script behaves

- It reads a flat folder of images and writes one row per file name (without extension).
- An image that cannot be decoded gets a row with confidence 0.5 and a warning, so no row is ever missing.
- An empty folder, or a folder with no images, exits with code 2 and one error line.
- The output file is replaced atomically, so a failed run never leaves a half-written CSV.
- `--batch_size`, `--workers` and `--threshold` are accepted and ignored (batch 64, threshold 0.5), so the output does not depend on them. On Linux up to 4 worker processes decode images.
- The script looks for `encoders/` next to the weights file, then next to the script, then in the current directory. A missing encoder file is an error with the paths it tried. It never falls back silently to a smaller model.
- `release_policy.json` selects the members (`"configuration": "K4"` means all four) and the encoder precision. `--configuration` and `--encoder_precision` override it and are for testing only.

## Reproducing `predictions.csv`

The shipped `predictions.csv` was written by the command above on an NVIDIA RTX 3060 Laptop GPU (6 GB), Windows 11, torch 2.7.1+cu126, with all four members and FP16 encoders.

- The same GPU and software give a byte-identical file.
- Another GPU or a CPU gives slightly different confidences because the encoders run in FP16. On 64 development images, CPU against RTX 3060 differed by at most 2.7e-4, with no label change.
- So please compare a re-run with our file on labels, or with a tolerance of about 1e-3, and not byte by byte.

FP16 against FP32 on the 1,191 fold-0 images: the largest change in the final probability is 0.00564, no label changes, and AUC changes by +2.8e-6. The single encoders move more (CLIP up to 0.0271, DINOv2 up to 0.00977).

## Checks we ran

- `sha256sum -c SHA256SUMS` passes for every file.
- **Fresh install.** A new Python 3.10 environment built from `requirements.txt` on an RTX 3060 Laptop GPU ran 11 edge-case folders and 300 development images with exit code 0 and correct rows. Two runs gave byte-identical CSVs. No network was needed. Record: `logs/fresh_venv_gpu_check.txt`.
- **Edge cases.** CMYK and grey images, 256x256 images, a truncated JPEG, a PNG named `.jpg`, zero-byte and non-image files, duplicate file stems, upper-case extensions and a nested folder all give exit code 0 and one row per stem.
- **Encoder code.** The shipped encoder code reproduces the training run's FP32 logits exactly (largest difference 0.0 on 1,191 fold-0 images, fold-0 checkpoints).
- Test images were used only to write `predictions.csv`.

## Integrity

SHA-256 of the weight files:

- `model_weights.pt`: `01bbdc959f23213751d126e595b4f390d7239575a80c4800b8e62ddab8825306`
- `encoders/E1_clip_vit_l14.pt`: `8af5c9d153f2c38b5feb89c69e6cd9bfbc412aa27f815581689af17952dcc8d6`
- `encoders/E2_dinov2_vit_l14_reg4.pt`: `92a9be0e677a36b0a7f3afe70f626b5ef661aab2fdab2d34f917ce998da7f5c2`

`SHA256SUMS` lists the other files as they were in the submitted package.
