# Log of deviations from the protocol

This file lists everything that differs from the original papers or from the
planned protocol, and every analysis choice made after the results were known.
It is the public version of our internal working log. It is based on the code
and result files of this repository.

Contents: 1. Training and re-evaluation environments, 2. Seeds and splits,
3. Model selection and data leakage, 4. Technical changes without effect on the
method, 5. Differences from the original papers, 6. Datasets, 7. Models that
were not trained, 8. Choices made after seeing the results, 9. Re-evaluation
by inference, 10. Interruptions, 11. Counts.

## 1. Training and re-evaluation environments

| Item | Training | Re-evaluation (inference only) |
|---|---|---|
| Machine | iMac (Mac15,5), Apple M3: 8 CPU cores, 10 GPU cores | PC with an Intel i7-13620H, no graphics card |
| Memory | 8 GB, shared by CPU and GPU | - |
| Software | Python 3.11, PyTorch with the Apple MPS backend (CPU fallback for unsupported operations); packages in `requirements-fer.txt` | conda environment, PyTorch 2.5.1 |

All 84 trainings were run on the iMac. The 8 GB of memory forced smaller batch
sizes for some models (section 5).

## 2. Seeds and splits

- The same three seeds are used for **all** models: 2001, 2002, 2003
  (`harmonisation.SEEDS`). Before this change, each notebook used its own seed
  (2001, 42 or 1234).
- The train/validation split is **fixed once** (`harmonisation.SPLIT_SEED = 2001`)
  and is therefore the same for the three seeds. In three models (ResEmoteNet,
  EmoNeXt, ResMaskingNet) it used to depend on the training seed.
- Splits are not strictly identical from one model to another: ResEmoteNet,
  EmoNeXt and the four models of section 3 use a stratified 10 % validation
  set. ResMaskingNet uses a random (not stratified) 10 % draw. FER-former has
  no validation set.

## 3. Model selection and data leakage

Four models (LOGO-Former, MSSTNet, ShuffViT-DFER, MIMIC) originally evaluated
the **test set** at every epoch and kept the epoch with the best test
accuracy. This is a leak: the test set was used to choose the model and to
measure it.

Correction for these models:
- 10 % of the training set is kept as a stratified validation set (evaluation
  transforms, no augmentation).
- The best epoch is chosen on **validation** accuracy, its weights are
  reloaded, and the test set is evaluated **once**, at the end.
- Each result file records `extra.selection = "validation"`, the chosen epoch
  and its validation accuracy.
- The number of epochs is unchanged, so these models train on 10 % fewer images.

The selection rule is **not the same for all models**. No epoch was ever
chosen on a test set, but:
- ResEmoteNet, EmoNeXt and ResMaskingNet choose on a validation set.
- FER-former has no validation set and reports its last epoch.
- In the **combined training** (RQ4), MSSTNet, ShuffViT-DFER and LOGO-Former
  train on all 55,529 images, validation images included, and report their
  last epoch.
- EmoNeXt combined: the recorded results were computed with the averaged
  weights (EMA) of the **last** epoch kept in memory, not with the best
  validation epoch that was saved on disk. We found this when reloading the
  saved weights (section 9). The saved weights match the record for seed 2002
  (best epoch = last epoch) and differ for seeds 2001 (best epoch 16) and
  2003 (best epoch 19), by up to 167 predictions.
- MIMIC pre-training uses all training-folder images, validation included,
  but **without labels**.

## 4. Technical changes without effect on the method

- **Device.** `torch.device("cuda" if ... else "cpu")` was replaced by
  `get_device()`: CUDA, then MPS (Apple GPU), then CPU.
- **FER-former on MPS.** One pooling layer (`AdaptiveAvgPool2d`, 14x14 to
  12x12) is computed on the CPU because MPS does not support it. The result
  is mathematically identical and the gradient is kept.
- **Automatic runs and resuming.** `run_all.py` runs each notebook from start
  to end, one seed after another. `resumable.py` saves a checkpoint at each
  epoch so that an interrupted run restarts at the last finished epoch.
  `run_all.py` also stops and restarts a notebook whose CPU time does not
  increase for 20 minutes (up to 3 attempts).
- **Image loading.** The number of loading processes (`FER_NUM_WORKERS`) is
  4 for ShuffViT-DFER and FER-former, and 0 for the models limited by the GPU
  (LOGO-Former, MSSTNet, ResEmoteNet, EmoNeXt, ResMaskingNet). With several
  processes, the random augmentations do not follow the same sequence as with
  one process. Results stay reproducible for a given configuration. The first
  ShuffViT-DFER run (seed 2001) was started before this change and ran with a
  single process.
- **EmoNeXt test batch.** The per-dataset evaluation of EmoNeXt uses TenCrop
  (10 crops of 224 px per image), so its test batch size is 4 images on the
  iMac. This does not change the result (the model is in evaluation mode and
  uses LayerNorm).
- **Bugs found and fixed before or during the runs:**
  - Resuming EmoNeXt was impossible with recent PyTorch (`torch.load` refuses
    numpy scalars by default). Fixed with `weights_only=False`; the files are
    produced locally by the notebooks themselves.
  - In EmoNeXt, three evaluation methods ran without `torch.no_grad()`, which
    saturated memory. Fixed; evaluation does not use gradients, so results are
    unchanged.
  - In ResMaskingNet (RQ4 cell), the test that saves a checkpoint at each
    improvement of the validation accuracy was always false, so a power cut
    lost about 6 hours. Fixed; it has no effect on training or on the choice
    of the best model.
  - ShuffViT-DFER: a plotting cell still read the old key `test_acc`.

## 5. Differences from the original papers

Training settings used here, compared with the published ones. Several
published settings come from other datasets (KDEF, KMU-FED, DFEW, FERV39K) and
several papers rely on MS-Celeb-1M, which is no longer distributed. Running the
published settings would have needed about 2,100 hours on the iMac instead of
about 165 hours for five models, so we kept settings that are **fixed in advance
and identical for all datasets and seeds**. No hyperparameter search was run.

| Model | Published setting | Setting used here | Main differences |
|---|---|---|---|
| ResEmoteNet | SGD, batch 16, 80 epochs, cross-entropy, horizontal flip | SGD (lr 1e-3, momentum 0.9), batch 16, 80 epochs at most, early stopping (patience 15), flip | The learning-rate reduction on plateau described in the paper is not in the notebook (constant rate). Trained on 90 % of the training images (10 % kept for validation) |
| ShuffViT-DFER | Adam, lr 1e-4, batch 32, 400 epochs (KDEF); other settings on KMU-FED | AdamW (lr 1e-4, wd 1e-4), batch 32, 20 epochs, cosine, label smoothing 0.1; ShuffleNetV2 pre-trained on ImageNet, EfficientViT random | Epochs divided by 20, optimizer, label smoothing |
| FER-former | SGD, lr 1e-4 divided by 10 every 30 epochs, batch 16, 112 px, IR-50 pre-trained on MS-Celeb-1M; total epochs not given | AdamW (lr 1e-4, wd 5e-4), batch 16, 112 px, **10 epochs**, cosine; IR-50 random; CLIP text encoder random | Optimizer, epochs, no pre-training of IR-50 and of the text encoder |
| LOGO-Former | SGD + SAM, lr 0.001, batch 32, 100 epochs, ResNet-18 pre-trained on MS-Celeb-1M (video datasets) | AdamW (lr 1e-4, wd 0.05), batch 16, 10 epochs, cosine; ResNet-18 pre-trained on ImageNet; 8 frames | No SAM, epochs divided by 10, batch size, pre-training |
| MSSTNet | SGD, lr 0.1, 40 epochs, 16 frames | AdamW (lr 1e-4, wd 0.05), batch 16, 10 epochs, cosine; ResNet-18 pre-trained on ImageNet; 8 frames | Optimizer, epochs divided by 4, frames |
| EmoNeXt | AdamW, lr 1e-4, cosine, ConvNeXt-Tiny pre-trained on ImageNet-22k, 224 px | AdamW, lr 1e-4, cosine with warm-up, ConvNeXt-Tiny pre-trained on ImageNet-22k, **batch 16** (published 32), 20 epochs | Number of epochs is not given in the paper; batch size. The code is a reworked public version (EmoNeXt-FER-Refined), not the authors' original code |
| ResMaskingNet | batch 48, lr 1e-4, 50 epochs at most, stop after 8 epochs without progress, ImageNet weights | **batch 16**, lr 1e-4, RAdam, 30 epochs at most, same stopping rule; ResNet-34 pre-trained on ImageNet | 30 instead of 50 epochs, batch size. Random (not stratified) validation draw |

Other points:
- EmoNeXt: the per-dataset models are tested with ten crops (TenCrop) and the
  averaged weights (EMA); the combined model is tested with one central crop.
- ResMaskingNet: the repository's augmentation was replaced by mirror and small
  rotations.
- Pseudo-clips for LOGO-Former and MSSTNet: 8 identical frames (the usual
  video protocol uses 16).
- The batch size and the pre-training used are recorded in each result file.

## 6. Datasets

- **AffectNet.** We could not access the official distribution and used a
  Kaggle redistribution, called "AffectNet variant" in the article: 96x96 px
  images, 8 classes (contempt included), 16,108 training and 14,518 test
  images. Comparisons with published AffectNet values are therefore not
  comparable.
- **Image source in the AffectNet variant.** According to file names, 4,925
  training and 5,785 test images come from the FFHQ face collection. In
  training they appear only in "happy" (2,295 of 2,340 images) and "neutral"
  (2,630 of 2,758). In the test set, all the "happy" and "neutral" images
  (5,072, 35 % of the test set) come from FFHQ, as well as 713 images labelled
  surprise (574 of 1,920), contempt (92 of 1,312) or disgust (47 of 1,248),
  three classes with no FFHQ image in training. Source and class are therefore
  mixed in training, and in a different way in the test set. No label was
  re-annotated.
- **FER2013.** The test folder of our copy has 7,178 images: PublicTest and
  PrivateTest (3,589 each, told apart by file-name prefixes) are merged. The
  official split was not followed for the main evaluation; comparisons with
  published values use PrivateTest only.
- **RAF-DB.** Basic version, 7 classes, 12,271 training and 3,068 test images.
- **Duplicates between training and test images** (same dataset). Exact
  copies of test images found in the training set: FER2013 7.9 % (568 of
  7,178), AffectNet variant 11.6 % (1,688 of 14,518), RAF-DB none. Almost
  identical images: 10.3 %, 13.7 % and 1.2 %. The label is identical in 97 to
  99 % of the copies. Removing the exact copies from the test set lowers the
  accuracy by 1.5 to 2.8 points on FER2013 and by 2.3 to 2.7 points on the
  AffectNet variant. No leak was found between datasets (0 exact copy).

## 7. Models that were not trained

- **MIMIC.** The pre-training by masked reconstruction ended normally, but in
  the functional test (reduced data, 24 images per class, seed 2001, batch 16)
  the training loss was NaN from the first fine-tuning epoch. The model then
  predicts always the same class. Isolated forward passes and four full
  training steps on random data gave finite values. The cause was not
  identified (remaining leads: loading of the pre-trained encoder, the real
  two-view data pipeline, the learning-rate schedule, the smaller batch size,
  numerical behaviour of the Apple GPU). MIMIC is reported as a result of the
  study and not as missing data; its notebook can still be run by hand
  (`python run_all.py --models MIMIC`).
- **Latent-OFER.** It was not trained.

## 8. Choices made after seeing the results

The protocol was written down before the full runs, but it was not registered
in a public time-stamped registry. The following choices were made after
seeing results and are reported as such: pooled paired tests, seven-class
evaluation and a control without AffectNet for RQ4, McNemar tests, the
duplicate audit, the analysis of image sources, resampling of the test images,
the one-point threshold for "retrieved" published values, Friedman test on
three blocks, the per-model reading of RQ3, the Holm correction for RQ4, and
every analysis of the re-evaluation (section 9).

Other analysis choices: AffectNet accuracy of the per-dataset models is
recomputed on the 7 common classes (from the confusion matrices) for the RQ4
comparison.

## 9. Re-evaluation by inference

Saved weights were reloaded on a PC without graphics card, and one prediction
per test image was kept (`analyse/reevaluation/`). No training and no
download. Scope: three seeds for EmoNeXt; seed 2003 for ResMaskingNet,
ResEmoteNet, MSSTNet (per-dataset models only), ShuffViT-DFER and LOGO-Former.
There are **no weights for FER-former**: its training script wrote a resume
file at each epoch and deleted it once the results were recorded; the final
model was not saved. Its recorded accuracies, F1 scores and confusion matrices
are used, but the image-by-image analyses cover six models.

Checks:
- For the five models other than EmoNeXt, the confusion matrices are identical
  to those recorded on the iMac (LOGO-Former combined: identical accuracies).
- EmoNeXt per dataset with ten crops on FER2013: 5 or 6 predictions differ out
  of 7,178 per seed (accuracy difference of 0.04 point at most).
- Duplicate totals recomputed image by image are identical to the first audit.

## 10. Interruptions

The iMac stopped 15 times (power cuts, one of them lasting from 4 to 14
November), and one LOGO-Former run froze (a known risk of the `fork` mode on
macOS; a watchdog was added, see section 4). Every run restarted from its last
checkpoint. No result was lost or duplicated, and only the epoch in progress
had to be redone, except for the ResMaskingNet checkpoint bug of section 4.

## 11. Counts

84 trainings (7 models x 4 trainings x 3 seeds: three per-dataset trainings and
one combined training per model and seed). Each combined model is evaluated on
the three test sets, which gives **126 result files** in `results/` (18 per
architecture, no duplicate).
