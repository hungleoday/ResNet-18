<h1 align="center">ResNet-18 Animal Classification on Animals-10</h1>
<p align="center">
  <strong>Transfer learning for multi-class image classification of ten animal classes</strong><br>
</p>

## 1. Introduction

This project studies transfer learning with a ResNet-18 model pretrained on ImageNet-1K. The original 1,000-class output layer is replaced with ten independent outputs for cat, cow, dog, horse, sheep, spider, chicken, squirrel, butterfly and elephant.

The task is multi-class image classification: one image just contain one species. The model predicts whether the species is present in the image.

**Project objective:** In the previous phase, we evaluate two transfer learning strategies on a balanced dataset: feature extraction (frezzing the backbone network and training only the final classification head) and full-network fine-tuning. In this extension, we train the models on an imbalanced dataset to investigate how class distribution affects classification accuracy and overall model performance

**Main questions:**

- How well does a pretrained ResNet-18 classify the ten animal wether each image has only species?
- How does class imbalance across species during training affect model performance compared to training on a balanced dataset?
- In both of condition, which classes are most often missed or falsely predicted?

## II. Experiment

### 2.1 Task and Dataset

This experiment studies **single-label, 10-class image classification** on the Animals-10 dataset. Each image belongs to exactly one class according to its folder name:

`butterfly`, `cat`, `chicken`, `cow`, `dog`, `elephant`, `horse`, `sheep`, `spider`, and `squirrel`.

The source images are stored in `raw-img/<class_name>/`. The dataset contains **26,179 images**. The original class distribution is imbalanced, so two training-set distributions are compared while validation and test images remain fixed and shared.

### 2.2 Dataset Split Design

A seeded, per-class shuffle (`seed = 42`) is applied before assigning images. For every class, 10 images are assigned to validation and the next 65 images are assigned to a common training pool. All remaining images form one shared holdout test set.

The 650-image training pool is sampled in two ways:

- **Balanced:** 30 training images per class, 300 total.
- **Unbalanced:** the quotas shown below, also 300 total. The requested anchor counts are dog = 65, cow = 55, cat = 10, and sheep = 10. The remaining 160 images are allocated proportionally to the raw counts of the other six classes using the largest-remainder method.

The 350 images left in the training pool for each scenario are marked **unused**. They are excluded from both training and holdout test. The validation set and holdout test set are identical for all four model runs.

| Class | Images | Training pool | Balanced train | Unbalanced train | Validation | Holdout test |
|:---|---:|---:|---:|---:|---:|---:|
| butterfly | 2,112 | 65 | 30 | 21 | 10 | 2,037 |
| cat | 1,668 | 65 | 30 | 10  | 10 | 1,593 |
| chicken | 3,098 | 65 | 30 | 31 | 10 | 3,023 |
| cow | 1,866 | 65 | 30 | 55 | 10 | 1,791 |
| dog | 4,863 | 65 | 30 | 65 | 10 | 4,788 |
| elephant | 1,446 | 65 | 30 | 15 | 10 | 1,371 |
| horse | 2,623 | 65 | 30 | 26 | 10 | 2,548 |
| sheep | 1,820 | 65 | 30 | 10 | 10 | 1,745 |
| spider | 4,821 | 65 | 30 | 48 | 10 | 4,746 |
| squirrel | 1,862 | 65 | 30 | 19 | 10 | 1,787 |
| **Total** | **26,179** | **650** | **300** | **300** | **100** | **25,429** |



## III. Backbone Architecture: ResNet-18

The experiment uses Torchvision ResNet-18 with ImageNet-1K V1 pretrained weights. The ImageNet 1,000-class fully connected layer is replaced by a 10-logit classification layer. The convolutional feature extractor and global average pooling are retained.

A ResNet residual block combines a learned transformation with a shortcut connection:

$$
\mathbf{y} = \mathcal{F}(\mathbf{x}, \{W_i\}) + \mathbf{x}.$$

For an input image resized/cropped to **224 × 224 × 3**, ResNet-18 produces a **512-dimensional pooled feature vector**. The new linear layer maps that vector to one logit per animal class. The highest logit is the top-1 prediction.


Training images use random resized crops and random horizontal flips. Validation and test images use resize plus center crop. All images are normalized with the ImageNet channel means and standard deviations.

## IV. Classification Head and Training Strategies

### 4.1 Task-Specific Classification Head

The original ImageNet classifier is replaced with a linear layer for the ten Animals-10 labels:


$$\mathbf{z} = W_{\mathrm{head}}\mathbf{h} + \mathbf{b}_{\mathrm{head}},
\qquad W_{\mathrm{head}} \in \mathbb{R}^{10 \times 512}$$

where $\mathbf{h}$ is the pooled ResNet feature vector and $\mathbf{z}$ contains the ten class logits. The model is trained with multiclass cross-entropy loss:


$$\mathcal{L}_{CE} = -\log\left(\frac{e^{z_y}}{\sum_{k=1}^{10}e^{z_k}}\right)$$

where $y$ is the ground-truth class index.

### 4.2 Comparison of Training Strategies

| Setting | Head-only (frozen backbone) | Fine-tuning |
|:---|:---|:---|
| Backbone parameters | Frozen | Trainable |
| Classifier head | Trainable | Trainable |
| Head learning rate | 1e-3 | 1e-3 |
| Backbone learning rate | No | 1e-5 |
| Optimizer | AdamW | AdamW with separate parameter groups |
| Weight decay | 1e-4 | 1e-4 |
| Batch size | 16 | 16 |
| Maximum epochs | 20 | 20 |
| Early-stopping patience | 5 epochs | 5 epochs |
| Checkpoint selection | Lowest validation cross-entropy | Lowest validation cross-entropy |

BatchNorm running statistics are held fixed during training. No class weights or weighted sampler are used; the class distribution of the training set is the variable under study. Training and evaluation ran on CPU for this experiment.

## V. Evaluation Metrics


| Metric | Formula  | Interpretation |
| :--- | :--- | :--- |
| Accuracy | Correct predictions / number of images | Overall fraction of correct predictions; it can be influenced by the larger classes in the naturally imbalanced test set. |
| Precision for class $c$ | $\frac{\mathrm{TP}_c}{\mathrm{TP}_c + \mathrm{FP}_c}$ | Of images predicted as class $c$, the fraction that truly belongs to $c$. |
| Recall for class $c$ | $\frac{\mathrm{TP}_c}{\mathrm{TP}_c + \mathrm{FN}_c}$ | Of images truly in class $c$, the fraction correctly recovered. |
| F1 for class $c$ | $\frac{2P_c R_c}{P_c + R_c}$ | Harmonic mean of class precision and recall. |
| Macro-F1 | Mean of the 10 class-level F1 scores | Weights each class equally, so rare classes contribute as much as common classes. |
| Weighted-F1 | Mean of class-level F1 weighted by each class support | Reflects the test-set class frequencies. |
| Cross-entropy loss | Mean multiclass negative log-likelihood | Used to select the best checkpoint on validation. |
| Confusion matrix | A $10 \times 10$ table of actual versus predicted labels | Shows which classes the model confuses with one another. Rows are actual labels; columns are predicted labels. |

Per-class one-vs-rest accuracy is also included in the detailed CSV. For each class, `TP`, `FP`, `FN`, and `TN` are computed against the other nine classes.

## VI. Results

### 6.1 Overall Comparison

| Training distribution | Strategy | Evaluation set | Images | Accuracy | Macro Precision | Macro Recall | Macro-F1 | Weighted-F1 | Cross-entropy |
|:---|:---|:---|---:|---:|---:|---:|---:|---:|---:|
| Balanced | Head-only | Validation | 100 | 0.9400 | 0.9445 | 0.9400 | 0.9403 | 0.9403 | 0.1917 |
| Balanced | Fine-tuning | Validation | 100 | 0.9400 | 0.9470 | 0.9400 | 0.9402 | 0.9402 | 0.2258 |
| Unbalanced | Head-only | Validation | 100 | 0.9400 | 0.9467 | 0.9400 | 0.9402 | 0.9402 | 0.2555 |
| Unbalanced | Fine-tuning | Validation | 100 | 0.9400 | 0.9465 | 0.9400 | 0.9384 | 0.9384 | 0.2395 |
| **Balanced** | **Head-only** | **Holdout test** | **25,429** | **0.9312** | **0.9187** | **0.9328** | **0.9252** | **0.9314** | **0.2501** |
| Balanced | Fine-tuning | Holdout test | 25,429 | 0.9151 | 0.8994 | 0.9122 | 0.9040 | 0.9155 | 0.2674 |
| Unbalanced | Head-only | Holdout test | 25,429 | 0.9238 | 0.9291 | 0.9065 | 0.9126 | 0.9241 | 0.2611 |
| Unbalanced | Fine-tuning | Holdout test | 25,429 | 0.9123 | 0.9051 | 0.8932 | 0.8968 | 0.9109 | 0.2756 |

### 6.2 Best Checkpoints

| Training distribution | Strategy | Best epoch | Lowest validation loss | Validation Accuracy | Validation Macro-F1 | Test Accuracy | Test Macro-F1 |
|:---|:---|---:|---:|---:|---:|---:|---:|
| Balanced | Head-only | 20 | 0.1917 | 0.9400 | 0.9403 | **0.9312** | **0.9252** |
| Balanced | Fine-tuning | 5 | 0.2258 | 0.9400 | 0.9402 | 0.9151 | 0.9040 |
| Unbalanced | Head-only | 20 | 0.2555 | 0.9400 | 0.9402 | 0.9238 | 0.9126 |
| Unbalanced | Fine-tuning | 6 | 0.2395 | 0.9400 | 0.9384 | 0.9123 | 0.8968 |

### 6.3 Per-Class Test Metrics: Best Run

The following table shows the per-class results for **Balanced + Head-only**, the best run by holdout-test Macro-F1. The complete per-class metrics for all four runs and both evaluation sets are available in [`animals10_singlelabel/per_class_metrics.csv`](animals10_singlelabel/per_class_metrics.csv).

| Class | Image | OVR Accuracy | Precision | Recall | F1 |
|:---|---:|---:|---:|---:|---:|
| butterfly | 2,037 | 0.9917 | 0.9351 | 0.9627 | 0.9487 |
| cat | 1,593 | 0.9918 | 0.9164 | 0.9567 | 0.9361 |
| chicken | 3,023 | 0.9927 | 0.9730 | 0.9656 | 0.9693 |
| cow | 1,791 | 0.9785 | 0.8608 | 0.8286 | 0.8444 |
| dog | 4,788 | 0.9717 | 0.9569 | 0.8897 | 0.9221 |
| elephant | 1,371 | 0.9935 | 0.9113 | 0.9737 | 0.9415 |
| horse | 2,548 | 0.9764 | 0.8669 | 0.9027 | 0.8844 |
| sheep | 1,745 | 0.9820 | 0.8326 | 0.9232 | 0.8755 |
| spider | 4,746 | 0.9905 | 0.9872 | 0.9614 | 0.9742 |
| squirrel | 1,787 | 0.9937 | 0.9472 | 0.9636 | 0.9553 |

### 6.4 Training Curves

The plots show train loss and validation loss alongside validation Accuracy and Macro-F1 for each strategy across epochs.

![Balanced training curves](animals10_singlelabel/training_curves_balanced.png)

![Unbalanced training curves](animals10_singlelabel/training_curves_unbalanced.png)

### 6.5 Confusion Matrices

![Balanced validation confusion matrix](animals10_singlelabel/confusion_matrix_balanced_validation.png)

![Balanced holdout-test confusion matrix](animals10_singlelabel/confusion_matrix_balanced_test.png)

![Unbalanced validation confusion matrix](animals10_singlelabel/confusion_matrix_unbalanced_validation.png)

![Unbalanced holdout-test confusion matrix](animals10_singlelabel/confusion_matrix_unbalanced_test.png)

![Per-class test F1 comparison](animals10_singlelabel/per_class_f1_test.png)

### 6.6 t-SNE Visualization

To inspect the learned feature space, the saved checkpoints are reloaded and each test image is passed through ResNet-18 up to the global average pooling layer. This produces one 512-dimensional feature vector before the final `fc` classifier. No model is retrained.

A reproducible, stratified sample of 150 images per class (1,500 total) is drawn from the shared holdout test set. The same sampled images are used for all four checkpoints. `sklearn.manifold.TSNE` reduces each checkpoint's feature vectors to two dimensions (`perplexity=30`, `init=pca`, `learning_rate=auto`, 1,000 iterations, seed 42).

![Four-panel t-SNE visualization of Animals-10 features](animals10_singlelabel/tsne/tsne_feature_space.png)

Point colors show the folder-derived ground-truth class. Black `×` markers show samples misclassified by that panel's model. The sample Accuracy and Macro-F1 shown in panel titles are calculated on these 1,500 images and are not the full 25,429-image test metrics reported above.

| Checkpoint | Sample Accuracy | Sample Macro-F1 |
|:---|---:|---:|
| Balanced · Head-only | 0.9287 | 0.9284 |
| Balanced · Fine-tune | 0.9120 | 0.9114 |
| Unbalanced · Head-only | 0.8940 | 0.8937 |
| Unbalanced · Fine-tune | 0.8847 | 0.8834 |

The plot is a qualitative view of class grouping and overlap. Each t-SNE panel is fitted independently, so the axes can rotate or scale differently; compare within-panel grouping patterns and do not interpret absolute coordinates or distances between panels as directly comparable measurements.

The analysis code is [`visualize_tsne_animals10.py`](visualize_tsne_animals10.py). To regenerate the plot from the existing checkpoints, run this from the repository root:

```powershell
python .\11-18\visualize_tsne_animals10.py `
  --split-root ".\11-18\animals10_splits" `
  --results-dir ".\11-18\animals10_singlelabel" `
  --per-class 150 --seed 42 --perplexity 30 --iterations 1000 --batch-size 16 --device cpu
```

Outputs are written to `animals10_singlelabel/tsne/`: `tsne_feature_space.png` and `.svg` contain the plot, `embeddings.csv` contains coordinates and predictions for every sample/checkpoint, `sample_manifest.csv` records the shared sample, and `summary.json` stores the parameters and sample metrics.

## VII. Example Predictions and Error Review

The three examples below come from the Balanced + Head-only holdout-test predictions. Class labels are the labels inherited from the image folders. In this single-label multiclass task, every wrong prediction is both a false negative for the actual folder class and a false positive for the predicted class.

| Correct classification | False negative for the folder class | Borderline false positive for the predicted class |
|:---:|:---:|:---:|
| ![Correct butterfly classification](animals10_singlelabel/qualitative_images/butterfly__OIP-39DZZXHW0VQwcFBD-01USQAAAA.jpg) | ![Image in cat folder classified as dog](animals10_singlelabel/qualitative_images/cat__1446.jpg) | ![Image in spider folder classified as butterfly](animals10_singlelabel/qualitative_images/review_borderline_spider_as_butterfly.jpeg) |
| `OIP-39DZZXHW0VQwcFBD-01USQAAAA.jpeg`<br>Actual: **butterfly**<br>Score: **1.0000**<br>Predicted: **butterfly** | `1446.jpeg`<br>Folder label: **cat**<br>Score: **0.9964**<br>Predicted: **dog** | `OIP-tpJTm9Vgs4yJJLibYio1xAHaFj.jpeg`<br>Folder label: **spider**<br>Predicted: **butterfly** (**0.5002**)<br>Spider score: **0.4311** |

### What the examples show

- **Correct classification:** the butterfly is clearly visible and the model predicts the folder label correctly with a high score.
- **Possible source-label error:** the image stored in the `cat` folder visibly appears to show a dog. The model predicts `dog` with confidence `0.9964`. This looks like a possible mislabeled source image, so it should be checked against the original dataset before counting it as a genuine model error on a cat.
- **Low-confidence class confusion:** the image stored in the `spider` folder is predicted as `butterfly`. The predicted-class score is `0.5002`, while the spider score is `0.4311`, a difference of `0.0691`. This is a borderline example based on the model's class scores. Multiclass softmax does not use a binary `0.5` decision threshold; `0.5002` is reported as the top-class probability, not as a threshold test.

These image reviews are observations, not explanations of the model's internal reasoning. Folder labels can be noisy, and some photos can contain multiple animals. Inspect the original image and label before drawing conclusions about a particular error.

For more examples, open the generated galleries:
- [Balanced validation predictions](animals10_singlelabel/validation_predictions_balanced.html)
- [Unbalanced validation predictions](animals10_singlelabel/validation_predictions_unbalanced.html)
- [Balanced holdout-test error gallery](animals10_singlelabel/test_error_gallery_balanced.html)
- [Unbalanced holdout-test error gallery](animals10_singlelabel/test_error_gallery_unbalanced.html)

Per-image predictions and confidence scores are saved in `predictions_balanced_validation.csv`, `predictions_balanced_test.csv`, `predictions_unbalanced_validation.csv`, and `predictions_unbalanced_test.csv`. Short error notes in the gallery are heuristic descriptions based on the predicted class and confidence; they are not causal explanations of the model. Inspect the image and its folder-derived label before deciding why a particular prediction is wrong.

## VIII. Discussion and Conclusion

In this run, Head-only achieved the higher holdout-test Macro-F1 for both training distributions: `0.9252` versus `0.9040` for Balanced, and `0.9126` versus `0.8968` for Unbalanced. The Balanced training set also produced the higher test Macro-F1 for both strategies. These results suggest that, under this small 300-image training budget, the frozen ImageNet feature extractor generalized better than full fine-tuning in this particular split.

For the best run, chicken and spider have the highest class F1 scores (`0.9693` and `0.9742`). Cow (`0.8444`), sheep (`0.8755`), and horse (`0.8844`) are more difficult classes. The unbalanced Head-only model has notably lower Recall for sheep (`0.6642`) than the balanced Head-only model (`0.9232`), consistent with the much smaller sheep training quota in the unbalanced case. This is an observed association in this experiment and does not by itself prove the cause of every error.

The validation set contains only 100 images (10 per class), so validation metrics have high sampling uncertainty. Results are from one seeded split and one training run per condition. Repeating the experiment over multiple seeds would provide a more reliable estimate of the effect of class balance and training strategy. The holdout test follows the original Animals-10 distribution, so Accuracy should be interpreted together with Macro-F1, per-class Recall, and the confusion matrices.

## IX. Project Files

### Run the experiment

From the repository root, install the required packages if needed:

```powershell
python -m pip install torch torchvision pillow matplotlib numpy
```

Run the script with a separate output directory to preserve the results reported above:

```powershell
python .\11-18\train_animals10_singlelabel.py `
  --raw-root ".\11-18\raw-img" `
  --split-root ".\11-18\animals10_splits" `
  --output-dir ".\11-18\animals10_singlelabel_reproduced" `
  --seed 42 --epochs 20 --patience 5 --batch-size 16 --eval-batch-size 64
```

The script creates the split folders if they do not exist, then trains all four configurations and writes the metrics, plots, prediction tables, and galleries. Add `--prepare-only` to create the split without starting training. The model weights are saved as `best.pt` under each scenario/mode folder in the selected output directory.



### Output files

```text
├── train_animals10_singlelabel.py          # Split preparation, training, evaluation, plotting, and report generation
├── animals10_splits/
│   ├── split_manifest.csv                  # Per-image assignment to validation, train pool, unused pool, or holdout test
│   └── split_summary.json                  # Seed, class counts, and split totals
└── animals10_singlelabel/
    ├── README.md                           # Automatically generated experiment summary
    ├── REPORT.md                           # Detailed results and interpretation report
    ├── comparison.csv                      # Overall metrics for the four configurations on validation and holdout test
    ├── per_class_metrics.csv               # Per-class metrics and one-vs-rest confusion counts
    ├── predictions_*.csv                   # Per-image actual label, predicted labels, and confidence scores
    ├── confusion_matrix_*.png              # Confusion matrix plots
    ├── training_curves_*.png               # Loss, Accuracy, and Macro-F1 curves by epoch
    ├── test_error_gallery_*.html           # Browser-viewable test error examples with images
    └── {balanced,unbalanced}/
        └── <strategy>/
            └── best.pt                     # Best validation-loss checkpoint for each run
```
## References

1. K. He, X. Zhang, S. Ren, and J. Sun, “Deep Residual Learning for Image Recognition,” CVPR 2016.
2. Torchvision ResNet-18 implementation and pretrained ImageNet weights: [ResNet-18 model documentation](https://pytorch.org/vision/stable/models/resnet.html).
3. [Animals-10 dataset on Kaggle](https://www.kaggle.com/datasets/alessiocorrado99/animals10)