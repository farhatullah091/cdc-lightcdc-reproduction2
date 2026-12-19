# Reproducing LightCDC on the CDC benchmark: seed variance, label noise and an audit of the test labels

Code, raw results and report for the CS877 (AI & ML, SEECS, NUST) semester project, Deliverable 3.
Author: Farhat Ullah Achakzai (Reg. No. 32399).

The project reproduces LightCDC (Islam et al., 2025, *Engineering Applications of Artificial Intelligence* 144, 110117,
doi:10.1016/j.engappai.2025.110117) on the Crop Damage Classification (CDC) dataset over five seeds. It compares LightCDC with four
lightweight backbones under one protocol, tests Confident Learning for training-label cleaning against random-removal
controls, and audits the official test labels blind.

## Repository layout

| Path | Contents |
|---|---|
| `notebooks/LightCDC_v11_architecture_comparison.ipynb` | Full implementation, executed with all outputs (Colab, GPU). Every training run, sweep and audit. |
| `results/` | Raw per-seed results (CSV/JSON). Each row names the notebook cell that printed it (`source_cell`). |
| `results/tables/` | Table values written by `scripts/tables.py`. |
| `scripts/verify_results.py` | Checks every value in `results/*.csv` against the output of its notebook cell. |
| `scripts/tables.py` | Recomputes Tables 1–5 (means, SDs, t-tests, Fisher/Wilson intervals) from `results/`. |
| `scripts/make_figures.py` | Redraws Figs. 1–3 from `results/` into `figures/`. |
| `scripts/cost.py` | Counts parameters and GMACs of every model in Table 2; writes `results/cost.csv`. |
| `paper/` | Report PDF, manuscript plan and LaTeX source (Elsevier CAS template). |

## Setup

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Regenerate each table and figure

Run from the repository root. None of these commands need a GPU or the dataset; they work from the raw results in `results/`.

| Report item | Command | Output |
|---|---|---|
| Check raw results against the notebook | `python scripts/verify_results.py` | prints `0 not found` |
| Table 1 (training settings and hyperparameters, this work vs paper) | `python scripts/tables.py --table 1` | `results/tables/table1.csv` (from `results/hyperparameters.csv`) |
| Table 2 (reproduction of the headline result) | `python scripts/tables.py --table 2` | `results/tables/table2.csv` |
| Table 3, cost columns (parameters, GMACs) | `python scripts/cost.py` | `results/cost.csv` |
| Table 3 (architecture comparison) | `python scripts/tables.py --table 3` (run `cost.py` first) | `results/tables/table3.csv` |
| Table 4 (learning-rate / batch-size sweep) | `python scripts/tables.py --table 4` | `results/tables/table4.csv` |
| Table 5 (per-class results, five seeds) | `python scripts/tables.py --table 5` | `results/tables/table5.csv` |
| Table 6 (Confident Learning interventions) | `python scripts/tables.py --table 6` | `results/tables/table6.csv` |
| Table 7 (blind audits, flagged test images) | `python scripts/tables.py --table 7` | `results/tables/table7a.csv`, `table7b.csv` |
| Table 8 (what this work adds to the reference paper) | qualitative; its numbers come from Tables 2–7 | – |
| Fig. 1 (test accuracy, every run) | `python scripts/make_figures.py` | `figures/fig1_main.pdf` |
| Fig. 2 (sensitivity) | `python scripts/make_figures.py` | `figures/fig2_sensitivity.pdf` |
| Fig. 3 (CL interventions vs random controls) | `python scripts/make_figures.py` | `figures/fig3_cl.pdf` |
| Everything | `python scripts/verify_results.py && python scripts/cost.py && python scripts/tables.py && python scripts/make_figures.py` | all of the above |

The values reported by other papers (LightCDC's 89.44 %, EnCropNet, CropHealthyNet) are listed with their sources in
`results/reported_by_others.csv`. They are not regenerated here.

## Re-running the experiments from scratch

1. Open `notebooks/LightCDC_v11_architecture_comparison.ipynb` in Google Colab with a GPU runtime and mount Google Drive
   (checkpoints are saved to `MyDrive/LightCDC_checkpoints/`, so runs resume after a disconnect).
2. The dataset (`tanvirnwu/crop-damage-classification-dataset-cdc-dataset`) is downloaded in Section 1 with `kagglehub`; Kaggle may ask you to sign in.
3. Run the sections in order. The ones behind each table:

| Notebook section | Produces |
|---|---|
| 6B–6D | LightCDC (frozen), five seeds, both selection rules; per-seed confusion matrices (Tables 2, 5) |
| 6E | LightCDC from scratch (Tables 2, 3) |
| 6F | Learning-rate and batch-size sweep (Table 4, Fig. 2) |
| 6G.1–6G.2 | 5-fold Confident Learning on the training set; remove-all vs random removal (Table 6) |
| 7 | Blind audits of training and test labels; Confident Learning on the test set (Table 7) |
| 8 | Strong-flag removal, relabelling, down-weighting; errors on flagged test images (Tables 6, 7) |
| 9 | ShuffleNetV2-0.5, MobileNetV2, EfficientNet-B0, GoogLeNet with linear heads, five seeds (Table 3) |

The full notebook ran in 195 minutes on Colab (cell 74). The blind audits (Section 7) are interactive and need a person to label the images.

## Raw result files written by the notebook

The notebook also writes per-run CSV/JSON files to Google Drive under `MyDrive/LightCDC_checkpoints/`, for example
`section9_architecture_comparison/architecture_comparison_all_seeds.csv`, `confusion_matrices_6D/*.csv`,
`10_blind_audit/unblinded_train_me.csv`, `10_blind_audit/unblinded_test_me.csv` and `10_blind_audit/test_flagged_by_CL.csv`.
Copies of these files are in `results/drive_export/`.

## Notes on the protocol

- Split: 80/20 train/validation of the 21,000 training images with the authors' seed 42; the official 2,000-image test set is used once per run.
- Training (authors' released code): Adam, lr 0.001, batch 64, 256×256, ImageNet normalisation, no augmentation, ≤ 50 epochs,
  best checkpoint by lowest validation loss (min delta 1e-4, patience 10). Seeds 1–5.
- LightCDC runs keep the whole network in training mode, as in the authors' code, so batch-normalisation statistics of the frozen
  backbone adapt to CDC images. The Section 9 comparison models keep them fixed at ImageNet values. See the limitations in the report.

## Citation

If you use this code, cite the original LightCDC paper (above) and this repository.
