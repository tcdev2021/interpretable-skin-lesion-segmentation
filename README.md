# Evaluating Interpretability and Predictive Performance in Deep Learning-Based Skin Lesion Segmentation

## Overview

This project compares U-Net and Attention U-Net for skin lesion segmentation using ISIC 2018. The aim is to investigate whether attention gates improve predictive performance and whether the resulting explanations are better localized and more faithful to model predictions.

## Dataset

The [ISIC 2018 challenge](https://challenge.isic-archive.com/landing/2018/) provides 2,594 image-mask pairs. Five duplicate images were excluded in my [previous robustness project](https://github.com/tcdev2021/robust-skin-lesion-segmentation). The same group-aware splits were reused here.

| Split | Samples |
|---|---:|
| Training | 1,804 |
| Validation | 392 |
| Test | 393 |
| Total | 2,589 |

No duplicate groups overlap between splits. The split CSV files are included, but the original dataset is not redistributed.

## Methodology

Images and masks were resized to 256 × 256. Training augmentation consisted of horizontal and vertical flips and random 90-degree rotations. Images were normalized using ImageNet statistics.

Both models use an ImageNet-pretrained ResNet34 encoder and a shared decoder design. The baseline uses standard skip connections, while Attention U-Net applies additive attention gates to skip features. Shared weights were initialized identically before training.

| Training setting | Value |
|---|---|
| Batch size | 16 |
| Epochs | 15 per model |
| Optimizer | AdamW |
| Learning rate | 0.0001 |
| Loss | BCE + soft Dice loss |
| Early stopping patience | 5 |
| Seed | 42 |
| Prediction threshold | 0.5 |
| GPU | Tesla T4 |

Mixed precision was used for training. The checkpoint with the highest validation Dice was selected for each model.

## Predictive performance

Metrics were calculated per test image and averaged over all 393 test samples.

| Model | Best validation Dice | Test Dice | IoU | Precision | Recall |
|---|---:|---:|---:|---:|---:|
| U-Net | 0.8866 | 0.8883 | 0.8114 | 0.8759 | 0.9311 |
| Attention U-Net | 0.8902 | 0.8947 | 0.8213 | 0.9079 | 0.9093 |

Attention U-Net improved test Dice by approximately 0.64 percentage points and achieved higher IoU and precision. Standard U-Net retained higher recall.

![Predictive performance](figures/performance_comparison.png)

## Interpretability analysis

Grad-CAM was applied to the final decoder block of each model. The target was the mean foreground logit over the predicted lesion region, with the whole image used if no foreground was predicted.

The same 50 randomly selected test images were used for both models.

**Localization:** The fraction of normalized Grad-CAM activation within the ground truth lesion mask. The average lesion area was 0.2089 of the image, providing a spatial reference.

**Faithfulness:** The top 20% of pixels ranked by Grad-CAM were replaced with the ImageNet mean color and compared with an equal number of randomly selected pixels. The change in mean foreground probability was measured over the original, fixed prediction region.

Faithfulness = Important Drop − Random Drop

| Model | Localization | Important Drop | Random Drop | Faithfulness |
|---|---:|---:|---:|---:|
| U-Net | 0.9569 | 0.0482 | 0.0911 | -0.0429 |
| Attention U-Net | 0.9626 | 0.4231 | 0.0892 | 0.3339 |

![Interpretability comparison](figures/interpretability_comparison.png)

Both models concentrated most of their Grad-CAM activation within lesion masks. However, removing highlighted pixels reduced the Attention U-Net prediction score more than random removal, whereas the opposite was observed on average for U-Net. This suggests that strong localization alone does not guarantee faithfulness under the selected perturbation test.

## Repository structure

```text
interpretable-skin-lesion-segmentation/
├── interpretable_skin_lesion_segmentation.ipynb
├── README.md
├── requirements.txt
├── .gitignore
├── splits/
│   ├── train.csv
│   ├── validation.csv
│   └── test.csv
├── results/
│   ├── UNet_history.csv
│   ├── Attention_UNet_history.csv
│   ├── test_performance.csv
│   ├── interpretability_comparison.csv
│   └── interpretability_per_sample.csv
└── figures/
    ├── performance_comparison.png
    └── interpretability_comparison.png
```

## How to run

1. Open the notebook in Google Colab and enable a GPU runtime.
2. Run the cells sequentially. The notebook installs additional packages and downloads the dataset and saved splits from the previous repository.
3. If the previous repository is unavailable, use the included split CSV files in `/content/interpretable_skin_segmentation/splits/` instead of downloading them.
4. Train both models, evaluate the saved checkpoints and generate the figures and result exports.

`requirements.txt` records the versions from the original Colab environment. CUDA-specific PyTorch builds may require a matching package index and runtime; the file is an environment record rather than a guaranteed portable installation command. Exact numerical reproduction is not guaranteed because GPU operations and data augmentation can be nondeterministic.

The original dataset and model checkpoints are not included. Image-based sample and Grad-CAM outputs are omitted from the public copy pending confirmation of redistribution permissions; the notebook can regenerate them.

## Limitations

The study uses one dataset, one training run per model, and 50 test images for interpretability analysis. No statistical significance or external generalization was established. The final decoder is closely related to the segmentation output, which can favor lesion localization. Pixel masking may introduce artificial patterns, and different prediction regions or perturbation strategies may change the faithfulness results. The findings should not be interpreted as evidence of clinical reliability or universal superiority of attention mechanisms.

## Conclusion

Attention U-Net achieved a modest improvement in predictive performance and a larger improvement in measured explanation faithfulness in this experiment. Evaluating explanation quality alongside segmentation accuracy provides a more complete view of model behavior.

## Author

Tapas Dev Rahul
