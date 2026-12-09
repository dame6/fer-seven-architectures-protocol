# Seven facial expression recognition architectures under a common protocol

Code, raw results and analysis scripts for our comparative study of seven
facial expression recognition (FER) architectures on three public datasets
(FER2013, RAF-DB and a Kaggle redistribution of AffectNet).

We train existing models under the same conditions, with three seeds
(2001, 2002, 2003) and no model selection on the test data. We then compare
our accuracies with the published values.

## What is in this repository

| Folder or file | Content |
|---|---|
| `EmoNeXt-FER-Refined/`, `ResidualMaskingNetwork/`, `ResEmoteNet/`, `FER-former/`, `Shuffle/`, `LOGO-Former/`, `MSSTNET/` | Code and training notebook (`train_test.ipynb`) of the seven studied models |
| `MIMIC/`, `Latent-OFER/` | Code of two models that we could not train (see the article, section VI) |
| `run_all.py`, `harmonisation.py`, `combined_dataset.py`, `results_io.py`, `resumable.py` | Common protocol: seeds, splits, combined training, result files, resuming a run |
| `results/` | One JSON file per training run (126 files) |
| `analyse/` | Scripts and outputs for the analyses of the article (duplicates between training and test images, image sources in AffectNet, McNemar tests, bootstrap) |
| `DEVIATIONS.md` | Log of all deviations from the original papers and from the planned protocol, and of the analysis choices made after seeing the results |
| `requirements-fer.txt` | Python packages used for the training runs |
| `Colab_Quickstart.ipynb`, `Resultats_Comparatifs.ipynb` | Quick start on Google Colab and a notebook that compares the results |

## What is not in this repository

- **The datasets.** We do not redistribute them. Please download FER2013,
  RAF-DB and AffectNet from their own sources, and see `combined_dataset.py`
  for the folder layout that the code expects (`dataset/FER2013`,
  `dataset/RafDB`, `dataset/affectnet`).
- **The trained weights** (`.pt`, `.pth`), which are too large for GitHub.
- **The original papers** (PDF files) of the studied models.

## How to run

```bash
conda create -n fer python=3.11 -y
conda activate fer
pip install -r requirements-fer.txt
python run_all.py            # runs the default models, one seed after another
python run_all.py --models EmoNeXt-FER-Refined   # one model only
```

A run that was interrupted can be started again: finished runs are skipped
and a training resumes at the last saved epoch.

## Notes

- The code of each model comes from the public repository of its authors
  (see the `README.md` and `LICENSE` files inside each folder when they exist).
  We adapted it to the common protocol.
- Comments and some notebook texts are written in French.

## License

The code written for this study (`run_all.py`, `harmonisation.py`,
`combined_dataset.py`, `results_io.py`, `resumable.py`, the analysis scripts and
our adaptations) is released under the MIT License (see `LICENSE`). The code of
each studied model comes from its authors and keeps its own license: see the
`LICENSE` file in its folder when there is one, and the original repository
otherwise. The datasets keep the licenses of their own providers.

## Citation

The reference of the article will be added here once it is published.
