# Transfer-Learning Image Classifier

Train an image classifier on **your own dataset** by re-using a pre-trained network (MobileNetV2, ResNet50, EfficientNetB0, DenseNet121 or VGG16). You choose the base model and **how many of its layers are trainable** with command-line flags. The script trains with data augmentation, exports the model and writes a **performance report**.

Put all files in **one folder** (they import each other).

## Files

| File | Purpose |
|------|---------|
| `data.py` | Lazy `tf.data` pipelines from a folder-per-class dataset, stratified train/val/test split, augmentation |
| `model.py` | Pre-trained base without top layers + new classification head; `set_trainable_layers` |
| `train.py` | Command-line entry point: two-phase training, evaluation, export, report |
| `report.py` | Test metrics, confusion matrix, training curves and `report.md` |
| `export.py` | Saves the model, class names and config (optionally a TF SavedModel) |
| `predict.py` | Classify new images with an exported model |
| `seeding.py` | Seeds Python, NumPy and TensorFlow for reproducible runs |
| `make_sample_dataset.py` | Creates a small synthetic shapes dataset for a quick test |
| `test_data_model.py`, `test_report.py` | pytest suite |

## Setup

Use Python 3.9 to 3.12.

```bash
pip install -r requirements.txt
pytest -q          # optional
```

The pre-trained ImageNet weights are downloaded automatically on the first run (MobileNetV2 is about 10 MB).

## Dataset format

One sub-folder per class; the folder name is the class name:

```
my_dataset/
    cats/   a.jpg  b.jpg ...
    dogs/   ...
    birds/  ...
```

JPG, PNG, BMP and GIF are supported. Use at least about 20 images per class. The data is split automatically into 70% train, 15% validation and 15% test, stratified so every class appears in every split. No dataset yet? Run `python make_sample_dataset.py` to create `sample_data/`.

## Quick start

```bash
# 1. Feature extraction: base frozen, only the new head is trained (default)
python train.py --data-dir my_dataset

# 2. Fine-tune the last 30 layers of the base
python train.py --data-dir my_dataset --trainable-layers 30

# 3. Another base model, everything trainable, smaller images
python train.py --data-dir my_dataset --base-model resnet50 --trainable-layers -1 --img-size 160

# 4. Try it on the synthetic sample data
python make_sample_dataset.py
python train.py --data-dir sample_data --img-size 96 --head-epochs 5 --trainable-layers 20

# Classify a new image
python predict.py --model-dir outputs/mobilenet_v2_tl30 photo.jpg
```

## The trainable-layers flag

`--trainable-layers N` controls how much of the pre-trained base is updated, counted **from the end** of the base network:

| Value | Meaning | Use when |
|---|---|---|
| `0` (default) | Freeze the whole base; train only the new head | small dataset, or very similar to ImageNet |
| `N > 0` | Unfreeze the last N layers of the base | medium dataset; usually 20-50 gives a good gain |
| `-1` | Unfreeze every layer | large dataset, or very different images |

Notes:
- **BatchNormalization layers always stay frozen**, even inside the unfrozen part. This is the recommended practice and keeps fine-tuning stable.
- If N is larger than the number of layers, everything is unfrozen.
- The report shows how many parameters ended up trainable.

## How training works

1. **Load** the pre-trained base without its top (`include_top=False`).
2. **New head:** GlobalAveragePooling -> Dense(128, ReLU) -> Dropout -> Dense(num_classes, softmax).
3. **Phase 1 (head):** the base is frozen and only the new head is trained (`--head-epochs`, learning rate `--lr` = 1e-3).
4. **Phase 2 (fine-tuning)**, only if `--trainable-layers` is not 0: the chosen layers are unfrozen, the model is recompiled with a much lower learning rate (`--finetune-lr` = 1e-5) and trained further (`--finetune-epochs`). Training the head first matters: otherwise the randomly initialised head sends large gradients into the pre-trained layers and damages them.
5. Each phase uses **early stopping** (restores the best weights) and `ReduceLROnPlateau`.
6. The model is evaluated **once on the held-out test set**, exported, and the report is written.

Loss is `sparse_categorical_crossentropy` (integer labels), optimizer is Adam.

## Data augmentation

On by default for the training set only (`--no-augment` turns it off): random horizontal flip, rotation (up to about 36 degrees), zoom (15%) and contrast (15%). Validation and test images are never augmented. Augmentation runs before the base model's own preprocessing, on raw 0-255 pixels.

## Outputs

Written to `outputs/<base-model>_tl<N>/` (change with `--output-dir`):

| File | Content |
|---|---|
| `final_model.keras` | the trained model |
| `saved_model/` | TensorFlow SavedModel, only with `--saved-model` |
| `class_names.json`, `config.json` | class order and every setting used, including which preprocessing the model needs |
| `report.md` | **performance report** |
| `training_curves.png` | loss/accuracy per epoch, with a marker where fine-tuning starts |
| `confusion_matrix.png` | row-normalised confusion matrix on the test set |

The report contains: configuration, dataset split sizes, parameter counts (total vs trainable), training time, model size, test accuracy, loss, macro and weighted F1, a per-class precision/recall/F1 table, and both figures.

## All options

| Flag | Default | Meaning |
|---|---|---|
| `--data-dir` | required | dataset folder |
| `--base-model` | mobilenet_v2 | `mobilenet_v2`, `resnet50`, `efficientnet_b0`, `densenet121`, `vgg16` |
| `--trainable-layers` | 0 | see above |
| `--weights` | imagenet | `imagenet` or `none` (random init) |
| `--img-size` | 224 | images are resized to SIZE x SIZE |
| `--batch-size` | 32 | |
| `--head-epochs` / `--finetune-epochs` | 10 / 10 | maximum epochs per phase |
| `--lr` / `--finetune-lr` | 1e-3 / 1e-5 | learning rates |
| `--patience` | 4 | early-stopping patience |
| `--dropout`, `--head-units` | 0.3, 128 | head settings |
| `--val-split`, `--test-split` | 0.15, 0.15 | |
| `--augment` / `--no-augment` | on | |
| `--seed`, `--deterministic` | 42, off | reproducibility (`--deterministic` is slower on GPU) |
| `--saved-model` | off | also export a SavedModel |
| `--output-dir` | outputs/<base>_tl<N> | |

## Design notes

- **Lazy loading:** only file paths are held in memory; images are read, resized, augmented and batched on the fly by `tf.data` with parallel workers and prefetching, so large datasets work.
- **No leakage:** the split is done once on file paths with a fixed seed, so no image appears in two splits. Only the training set is shuffled and augmented.
- **Preprocessing matches the base model:** each base network expects different input scaling. The right `preprocess_input` is applied in the data pipeline, recorded in `config.json`, and re-applied by `predict.py`.
- **Reproducibility:** `seeding.py` seeds everything at the start of a run.

## Tests

```bash
pytest -q
```

Covers file discovery and errors, stratified splitting (disjoint, complete, reproducible), the trainable-layers logic (including BatchNorm handling), the CLI, metrics and the report. Tests named `test_real_*` build real Keras models and `tf.data` pipelines without downloading weights.
