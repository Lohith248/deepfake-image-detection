# Source code: final-v3 deepfake classifier (ConvNeXt-Tiny + Swin-S ensemble)

Binary classifier (0 = real, 1 = AI-manipulated) for 224x224 face images. Two ImageNet-1K-initialised
backbones (ConvNeXt-Tiny, Swin-S) are fine-tuned on the provided training images only; the final score is
the mean of the two logits passed through a sigmoid, thresholded at 0.5. Python 3.10, PyTorch 2.7.1.
Contains no images, no weights and no credentials (the manifests list image ids, labels, group ids and folds only).

## Inference (what the judges run)
    pip install -r requirements.txt
    python inference_script.py --test_dir <flat folder of .jpg> --weights model_weights.pt --output predictions.csv
Put `model_weights.pt` (and `release_policy.json`, which enables the verified CPU fallback) next to the weights;
`deepfake_core_x1.py` must be next to `inference_script.py`. `--device cpu` forces CPU.
Output header: `image_id,label,confidence`. An image that cannot be decoded gets confidence 0.5 and a warning on stderr; a truncated JPEG is decoded as far as possible; two files with the same stem give one row.

## Files
| File | Role |
|---|---|
| `inference_script.py` | Required entry point (`--test_dir --weights --output`) |
| `inferencescript.py` | Alias that calls the same `main()` |
| `deepfake_core_x1.py` | Model construction, preprocessing, bundle loading, prediction, CSV writing (used by inference and training) |
| `deepfake_core.py` | Earlier version of the shared core (one default label reworded; see `REDACTIONS.md`) |
| `e1_transforms.py` | Fixed label-independent train/validation transforms and corruptions |
| `e1_metrics.py` | Exact weighted AUC with ties |
| `requirements.txt` | Pinned packages |
| `scripts/prepare_groups.py` | Builds the source-group split: `scan` finds near-duplicate candidate pairs, `freeze` writes the grouped manifest and fold assignment (see "Manifests and folds") |
| `full_manifest.csv`, `pool_manifest.csv`, `splits/train_manifest.csv`, `splits/freeze.json` | The manifests and folds the final run used (image ids, labels, group ids, folds; see "Manifests and folds") |
| `scripts/make_training_folder.py` | Checks the manifest hashes, copies the organiser images into the layout the trainer expects, writes `source-hashes.json` (see "Training") |
| `scripts/x1_setup_weights.py` | One-time download of torchvision ImageNet-1K starting weights |
| `scripts/train_e1.py`, `scripts/train_p1.py` | Earlier screening experiments (fit recipe the final run reuses) |
| `scripts/analyze_p1.py` | Audit of the P1/P2 screening experiments |
| `scripts/train_final_v3.py` | Final training: pool fit, one holdout readout, all-data refit for both members |
| `scripts/final_release_v3.py` | Packs the two checkpoints into `model_weights.pt` and runs release gates |
| `scripts/e1_checks.py`, `contract_checks.py`, `final_runner_checks_v3.py`, `final_interface_checks_v3.py`, `final_cli_runner_v3.py` | CPU checks of transforms, the score contract and the command line |
| `scripts/gradcam_v1.py`, `experiments/gradcam_selection_v1.json` | Grad-CAM maps of the technical report (Section 8) and the fixed list of the twelve development-pool images they were computed for (see "Grad-CAM") |
| `LICENSE` | MIT licence |
| `scripts/remote_final_bootstrap_v3.sh` | Order in which the steps above were run on the training machine |
| `experiments/` | Frozen protocol files (e1, p1, l1, x1, final-v3); the last two are redacted copies |
| `scripts/release_p1.py` | Prediction-file reader imported by `final_release_v3.py` (redacted copy) |
| `REDACTIONS.md` | Lists the redacted files with original and redacted hashes |

## Training (how final-v3 was produced)
This README, the scripts and the manifests are in this archive; the trained weights and `provenance.json` are not (they are in the package root next to this archive, not inside it). The launcher `scripts/train_final_v3.py` runs on Linux (it locks its folder with `fcntl`) with an NVIDIA GPU that has at least 10 GB free. Work inside the unpacked `source-code/` folder. The eight steps below have the same numbers and content as Section 12.2 of the technical report.
1. **Data.** Put the organiser's training folder anywhere and call it `<TRAIN>`. It must contain `real/` and `fake/` with the 7,000 `<image_id>.jpg` files.
2. **Environment.** Python 3.10, torch 2.7.1 (CUDA 12.8 build), torchvision 0.22.1, numpy 2.2.6, Pillow 11.2.1 (the versions we trained with, recorded in `provenance.json`).
3. **Initial weights.** `python scripts/x1_setup_weights.py --archs convnext_tiny swin_s` downloads torchvision's ImageNet-1K weights to `~/x1/weights` (this step needs internet access; inference and the later training steps need none) and checks their SHA-256 against the values pinned in `experiments/final_protocol_v3.json`.
4. **Manifests and folds (shipped).** The archive contains `full_manifest.csv`, `pool_manifest.csv`, `splits/train_manifest.csv` and `splits/freeze.json` (details under "Manifests and folds" below). Their SHA-256 equal the values pinned in the protocol file, and the trainer stops if they differ. `scripts/prepare_groups.py` documents how the groups were built but cannot be re-run from this archive, and does not need to be.
5. **Lay out the folder.** `python scripts/make_training_folder.py --train-dir <TRAIN> --relax-environment-checks`. The script checks the manifest hashes, copies each image to `pool-images/` or `holdout-images/` after checking its SHA-256 against `full_manifest.csv`, and writes `source-hashes.json`. Expected output: "manifests match the hashes pinned...", "images: 7000 copied", "source-hashes.json written". `--pool-only` copies only the 5,950 pool images (enough for the dry run in step 6). `--relax-environment-checks` is needed for step 7 on any machine other than our training machine (the dry run does not need it): the original launcher refuses to start unless the GPU is that machine's RTX 5060 Ti (exact GPU id) with Python 3.10.22 and torch 2.7.1+cu128. The option replaces exactly those three checks in your copy of `scripts/train_p1.py` and `scripts/train_final_v3.py` (the training code is untouched) and then hashes the files.
6. **Check.** `python scripts/train_final_v3.py --root . --dry-run` must print one line beginning `FINAL_DRY_RUN` with `"status": "passed"`, `"pool_images_verified": 5950` and `"full_manifest_rows": 7000`.
7. **Train.** `python scripts/train_final_v3.py --root . --execute-frozen` runs the whole pipeline in one command: the two full-pool fits, one read-out of the 1,050-image holdout, the two all-data fits and then the release step; `scripts/final_release_v3.py` is called from inside this command and is not a separate step. The trained checkpoints land in `final-results/all_data_convnext_tiny/checkpoint.pt` and `final-results/all_data_swin_s/checkpoint.pt` (the full-pool fits in `final-results/full_pool_*/`); the release step packs them into `final-results/release/model_weights.pt` and copies that bundle, the inference files and the records into `delivery/`. On our RTX 5060 Ti the four fits took 342.0 + 657.3 + 401.9 + 771.2 s of wall time (36 min); image loading, the read-out and the release checks come on top. The checkpoints (and so the shipped `model_weights.pt`) hold the EMA weights: `train_final_v3.py` saves the EMA copy of each model. `scripts/remote_final_bootstrap_v3.sh` shows the order in which we ran the steps on the training machine.
8. **Expected result.** Weights that are not bit-identical to ours (mixed precision and non-deterministic GPU kernels; another GPU gives a different hash) from the same recipe; we expect a development AUC within fold noise (about 0.004 per fold), which we have not re-measured from this package. Only steps 5 and 6 (with the 5,950 pool images, `--pool-only`, about 17 s) were re-run from this package layout; the full training was not repeated after packaging.

## Manifests and folds (how the splits are produced)
The manifests are included: `full_manifest.csv` (all 7,000 rows), `pool_manifest.csv` (5,950 pool rows), `splits/train_manifest.csv` and `splits/freeze.json` (counts, seed, input hashes). They contain only image ids, labels, source-group ids, partition, fold and the SHA-256 of each image, all derived from the organiser's training metadata; the images are not included. Their SHA-256 are pinned in `experiments/final_protocol_v3.json` (`manifest_hashes`) and match, and `train_final_v3.py` refuses to start if they differ. How they were built (all deterministic):
1. `python scripts/prepare_groups.py scan` reads the training images, compares each with mirrored copies and border strips of the others (perceptual hashes + SSIM) and writes candidate near-duplicate pairs and contact sheets. Candidates are reviewed by hand and recorded in `review.csv` (decision `group`, `conservative_group` or `reject`, with a reason); `review.csv` is not included.
2. `python scripts/prepare_groups.py freeze` merges the reviewed pairs with earlier audit pairs into connected groups (6,599 groups, seed 20261031), allocates whole groups to one 15% holdout and five 17% bins by largest-group-first class-count balancing (labels only, never model results), and writes `splits/train_manifest.csv` (columns `image_id,label,relative_path,group_id,partition,fold`; partition `holdout` or `pool`, folds 0-4 inside the pool) and `splits/freeze.json`. The script refuses to overwrite a different frozen file.
3. `pool_manifest.csv` and `full_manifest.csv` are the same rows with a `sha256` column and image paths relative to `pool-images/` and `holdout-images/`.
The hand-review file `review.csv` and the similarity-audit inputs that `prepare_groups.py` reads (`planning-evidence/...`) are not included, so `prepare_groups.py` cannot be re-run from this archive. The included manifests are the result of that step, so they are all that training needs: use them (step 4 above) instead of regenerating them.

## Grad-CAM (technical report Section 8)
`scripts/gradcam_v1.py` computed the maps in the report's Grad-CAM figures (the package folder `gradcam/`). It runs Grad-CAM on the last feature stage of each member and explains the ensemble's predicted class, for the twelve development-pool images listed in `experiments/gradcam_selection_v1.json` (a selection rule fixed before any map was computed). **The maps come from the fold-0 development checkpoints** (each member fit on four of the five folds, GCE, seed 17), not from the shipped weights, so every image was out-of-fold for the model that explains it. Those two checkpoints are not shipped: the script names them in `MEMBERS` with their SHA-256 and refuses to run on other files. The script therefore documents the method; to run it you need the two checkpoints, the twelve images copied from the training folder into `images/` as `<image_id>.jpg`, a CUDA GPU, and the checkpoint paths in `MEMBERS` set to your own. It prints the maps as a compressed array (`gradcam_maps.npz`, base64 on stdout). The PNG panels in the package were drawn from that array; the drawing code and the code of the randomisation check in Section 8 are not included, nor are the scripts of the analyses behind Sections 2.3, 2.4 and 7.2 of the report, which are reported as aggregates only. One path differs from the project copy of `gradcam_v1.py` (the selection file is read from `experiments/`); see `REDACTIONS.md`.

## Redacted files
Five files (`experiments/final_protocol_v3.json`, `experiments/x1_protocol_v2.json`, `experiments/l1_protocol.json`,
`scripts/release_p1.py`, `scripts/prepare_groups.py`) are included as redacted copies: the private training machine's address, account name, home
path and GPU UUID were replaced by placeholders (`<GPU_HOST>`, `<USER>`, `<HOME>`, `<GPU_UUID>`, `<private access>`), one internal review-note file name was replaced by a neutral file name, and two internal folder or method labels in `prepare_groups.py` were renamed. No technical content changed.
Because of this their file hashes differ from the originals; see `REDACTIONS.md`. To re-run training end to end, set
your own host and paths in `final_protocol_v3.json` and the default paths in `release_p1.py`.
Separately, three wording-only changes (a default label in `deepfake_core.py`, one docstring line in `scripts/train_final_v3.py`, one path in the added `scripts/gradcam_v1.py`) are listed with their hashes at the end of `REDACTIONS.md`; they are not redactions.

## Licence
MIT; see `LICENSE`. torchvision's ConvNeXt and Swin architectures and weights are used under their own terms.
