# Grad-CAM and attention maps

Maps for all four members. They are discussed in `technical-report.pdf`, Section 8, and shown in Figure 2 of `report.pdf`.

| File | Members | Images |
|---|---|---|
| `gradcam_ctss_overview.png` | ConvNeXt-Tiny and Swin-S | 4 of the 12 (the ones used in the reports) |
| `gradcam_ctss_fold0_oof.png` | ConvNeXt-Tiny and Swin-S | all 12 |
| `attention_clip_dinov2_overview.png` | CLIP and DINOv2 | the same 4 |
| `attention_clip_dinov2_all12.png` | CLIP and DINOv2 | all 12 |

## The 12 images

Twelve development-pool images, chosen by a rule fixed before any map was computed (`experiments/gradcam_selection_v1.json` in `source-code.zip`): the first four correct fakes, four correct reals, two false positives and two false negatives of the ConvNeXt-Tiny + Swin-S pair on fold 0, by image id. No holdout or test image was used.

## ConvNeXt-Tiny and Swin-S (Grad-CAM)

- **Which model.** The maps come from the **fold-0 development checkpoints** of the two members. Each was fitted on four of the five development folds with the same recipe as the shipped models (GCE loss, seed 17). They do **not** come from the shipped `model_weights.pt`, which was refitted on all 7,000 images. So every explained image was out-of-fold for the model that explains it.
- **Method.** Grad-CAM on the last feature stage of each member, explaining the ensemble's predicted class (the fake logit when the ensemble says fake, the negative logit when it says real). Maps are upsampled to 224 px and normalised per image. Logits recomputed for the maps match the out-of-fold logits to within 5e-6, and every map is finite.
- **What the 12 images show.** On average 58% (ConvNeXt-Tiny) and 54% (Swin-S) of the heat-map mass lies in the central half of the image, against 25% for a uniform map. In the correct cases the heat sits on the face. In the four errors at least one member puts much of its attention on hair, background or the image edge. ConvNeXt-Tiny's maps are small and focused and Swin-S's are broad. We did not test whether this bears on accuracy.
- **Code.** `scripts/gradcam_v1.py` in `source-code.zip` computes the maps (see the "Grad-CAM" section of its `README.md`). The drawing code for the PNG panels is not included.

## CLIP and DINOv2 (Grad-CAM on patch tokens)

- **Which model.** The shipped encoder files, run in FP32. The encoders were fine-tuned on all 5,950 pool images, which include these 12, so these maps explain images the model was fitted on, not unseen ones.
- **Method.** Grad-CAM on the patch tokens entering the last transformer block. The channel weights are the mean gradient of the member's logit over the 256 patch tokens. The weighted sum goes through a ReLU, is reshaped to 16x16 and enlarged to 224 px. The class token and the register tokens are left out. The explained class is the member's own prediction.
- **Reading the panels.** The label under each image is the category of the ConvNeXt-Tiny + Swin-S pair. The probability under each map is that member's own, which often differs.
- **What the 12 images show.** On average 32% (CLIP) and 46% (DINOv2) of the map mass lies in the central half of the image, against 25% for a uniform map. The CLIP maps are scattered small spots. The DINOv2 maps are more concentrated, often on the eyes and mouth for real faces, and broad or background-heavy for several fakes.

## Limits

Grad-CAM shows where the score is sensitive, not why an image is fake. Twelve images are illustrations, not a measurement, and we make no accuracy claim from them.

We ran a model-randomisation sanity check. For ConvNeXt-Tiny and Swin-S the maps depend on the learned weights, but similarity was already near zero after randomising only the head, so the maps are weak evidence of which regions matter. For CLIP and DINOv2 the mean correlation between the original and the randomised map over the 12 images was 0.18 and -0.10 after re-initialising the head, and 0.21 and 0.01 after re-initialising the last block. A few CLIP maps stayed highly correlated (up to 0.97), so some CLIP maps depend only weakly on the weights.
