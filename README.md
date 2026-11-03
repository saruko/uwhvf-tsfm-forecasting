# Time-series foundation models for visual field forecasting (UWHVF)

Code and analysis plan for a study of visual field forecasting in the public UWHVF dataset. A manuscript is in preparation; the citation will be added after publication.

The study forecasts Humphrey 24-2 visual field sensitivities (52 locations) from each eye's first k tests (k = 3–10), one to three tests ahead. It compares zero-shot time-series foundation models (Chronos-Bolt, Chronos-2, TimesFM 2.5/3.0, Moirai 2.0), fine-tuned foundation models, trained models (mixed model, ridge regression, GRU), and simple methods including exponential smoothing, with patient-level 5-fold cross-validation.

## Contents

| Path | What it is |
|---|---|
| `analysis_plan_v2.md` | Analysis plan, fixed before the analyses (Japanese). The end of the file records implementation notes and every post hoc analysis, each dated. |
| `src/` | Analysis code. `v2_*.py`, `plot_v2.py` and `plot_journals.py` are for this study; the other files belong to the earlier exploratory analysis (first 3–5 tests, one step ahead). |
| `tests/` | Unit tests on synthetic data |
| `env/` | Exact package versions of the three Python environments |

Outputs are written to `results/`, `figures/`, and `data/processed/` when the code is run; they are not tracked. Scripts not used for the study: `src/v2_rolling_origin.py` and `src/v2_progression_detection.py` (protocol sketches for future work) and `src/v2_moirai_ft.py` (unimplemented stub).

## Verifying the analysis plan

The plan was fixed on 2026-10-02, before the analyses, by recording its SHA-256 in a version-control commit of the author's working repository. This public repository is a later snapshot of that work. Later changes to the plan only append dated records after the fixed text, so the fixed version is the first 91 lines of `analysis_plan_v2.md`:

```bash
head -n 91 analysis_plan_v2.md | tr -d '\r' | sha256sum
# a4451d7b9d66f2b9616db718f1204e2cd6c1de269dbb536a1ca06a10837469b6
```

The same text with Windows (CRLF) line endings has SHA-256 `6e8fcc623c55f8394994c54fade5586dcdd9e6e9e4a0026d6b9e496ab9cb0bc0`, the value recorded at the time.

## Data

The UWHVF dataset (Montesano et al., *Transl Vis Sci Technol* 2022;11(1):2) is not redistributed here. Obtain it from https://github.com/uw-biomedical-ml/uwhvf (BSD 3-Clause License).

Version used (downloaded 2026-10-01):

| Item | Value |
|---|---|
| Repository commit | `0c07384b1345aca702f503a959d8815ff0bfa17a` (2022-01-03) |
| SHA-256 of `CSV/VF_Data.csv` (the file the analysis reads) | `813963c1393423c510239de9854111cca1709024ca807a5d3039dce7b2acb424` |
| SHA-256 of `alldata.json` | `0ac2e6059daa9158912092b8ebd0852be719950b3e87b8be827524bb12271d74` |

## Setup

The scripts use paths of the form `plan1/...` and are run from the parent directory of this repository, so clone it into a folder named `plan1`:

```bash
git clone https://github.com/saruko/uwhvf-tsfm-forecasting plan1
git clone https://github.com/uw-biomedical-ml/uwhvf plan1/data/uwhvf_repo
git -C plan1/data/uwhvf_repo checkout 0c07384b1345aca702f503a959d8815ff0bfa17a
```

Three virtual environments were used (Python 3.12.10, Windows 11). Exact versions are in `env/`.

| Environment | Used for | Requirements |
|---|---|---|
| `plan1/.venv` | Data preparation, classical methods, statistics, figures | `env/requirements-cpu.txt` |
| `plan1/.venv_gpu` | Chronos, TimesFM, GRU, fine-tuning (PyTorch with CUDA 12.8, 2.11 for the reported results; one NVIDIA GeForce RTX 5080) | `env/requirements-gpu.txt` |
| `plan1/.venv_moirai` | Moirai 2.0 (uni2ts 2.0.0, which pins older NumPy and SciPy) | `env/requirements-moirai.txt` |

The CUDA build of PyTorch must be installed from the PyTorch index (for example `--extra-index-url https://download.pytorch.org/whl/cu128`).

The exact versions that produced the reported results are recorded at git tag `paper-results`. The files in `env/` were later updated to fix known security vulnerabilities (certifi, Pillow, PyTorch in the GPU environment, and others). The analyses have not been re-run with the updated versions.

`env/requirements-moirai.txt` installs uni2ts from the fork [saruko/uni2ts](https://github.com/saruko/uni2ts) (commit `84f1315`). uni2ts 2.0.0 pins torch<2.5, datasets~=2.17.1, python-dotenv==1.0.0 and hydra-core==1.3, which have known vulnerabilities; the fork relaxes these pins and fixes one incompatibility with datasets 5 in `SimpleDatasetBuilder` (not used here). With the same weights and inputs, `Moirai2Forecast.predict` gave identical outputs with the old (torch 2.4.1) and new (torch 2.14.1) versions on CPU.

Pretrained checkpoints (Hugging Face): `amazon/chronos-bolt-tiny`, `amazon/chronos-bolt-base`, `amazon/chronos-2`, `google/timesfm-2.5-200m-pytorch`, `google/timesfm-3.0-pytorch`, `Salesforce/moirai-2.0-R-small`. Fine-tuned weights are not included (about 0.46 GB per fold, five folds); the fine-tuning scripts regenerate them with fixed seeds.

## Reproducing the results

Run from the parent directory of `plan1`. Commands are shown for Windows virtual environments (`Scripts/python.exe`); on Linux or macOS use `bin/python`.

```bash
# unit tests (synthetic data)
PYTHONPATH=plan1/src python plan1/tests/test_baselines.py
PYTHONPATH=plan1/src python plan1/tests/test_v2.py
PYTHONPATH=plan1/src python plan1/tests/test_longhorizon.py
PYTHONPATH=plan1/src plan1/.venv_gpu/Scripts/python.exe plan1/tests/test_additional.py   # needs the output of v2_data.py

# prespecified analyses
plan1/.venv/Scripts/python.exe plan1/src/v2_data.py
PYTHONPATH=plan1/src plan1/.venv/Scripts/python.exe plan1/src/v2_classical.py
plan1/.venv/Scripts/python.exe plan1/src/v2_tsfm.py --model chronos-bolt-tiny
plan1/.venv_moirai/Scripts/python.exe plan1/src/v2_tsfm.py --model moirai2-small-uni
for m in chronos-bolt-base chronos2-uni chronos2-multi chronos2-multi-time timesfm25-uni timesfm3-uni timesfm3-multi; do
  plan1/.venv_gpu/Scripts/python.exe plan1/src/v2_tsfm.py --model $m
done
PYTHONPATH=plan1/src plan1/.venv_gpu/Scripts/python.exe plan1/src/v2_gru.py
PYTHONPATH=plan1/src plan1/.venv_gpu/Scripts/python.exe plan1/src/v2_finetune.py
PYTHONPATH=plan1/src plan1/.venv/Scripts/python.exe plan1/src/v2_stats.py

# post hoc analyses (see the dated records at the end of analysis_plan_v2.md)
PYTHONPATH=plan1/src plan1/.venv/Scripts/python.exe plan1/src/v2_supplementary.py
PYTHONPATH=plan1/src plan1/.venv/Scripts/python.exe plan1/src/v2_posthoc.py
PYTHONPATH=plan1/src plan1/.venv/Scripts/python.exe plan1/src/v2_alpha_sensitivity.py
PYTHONPATH=plan1/src plan1/.venv/Scripts/python.exe plan1/src/v2_md_progression.py
plan1/.venv/Scripts/python.exe plan1/src/v2_step2_cohort_counts.py
PYTHONPATH=plan1/src plan1/.venv/Scripts/python.exe plan1/src/v2_longhorizon.py
for m in chronos-bolt-tiny chronos-bolt-base chronos2-uni chronos2-multi timesfm25-uni timesfm3-uni timesfm3-multi; do
  PYTHONPATH=plan1/src plan1/.venv_gpu/Scripts/python.exe plan1/src/v2_longhorizon_tsfm.py --model $m
done
PYTHONPATH=plan1/src plan1/.venv_moirai/Scripts/python.exe plan1/src/v2_longhorizon_tsfm.py --model moirai2-small-uni
PYTHONPATH=plan1/src plan1/.venv/Scripts/python.exe plan1/src/v2_longhorizon_stats.py
plan1/.venv_gpu/Scripts/python.exe plan1/src/v2_timesfm_ft.py
plan1/.venv_gpu/Scripts/python.exe plan1/src/v2_timesfm_ft.py --lora
PYTHONPATH=plan1/src plan1/.venv/Scripts/python.exe plan1/src/v2_timesfm_ft_stats.py
PYTHONPATH=plan1/src plan1/.venv/Scripts/python.exe plan1/src/v2_timesfm_ft_stats.py --lora
PYTHONPATH=plan1/src plan1/.venv_gpu/Scripts/python.exe plan1/src/v2_additional_gru.py   # run before v2_additional.py
PYTHONPATH=plan1/src plan1/.venv_gpu/Scripts/python.exe plan1/src/v2_additional.py
PYTHONPATH=plan1/src plan1/.venv_gpu/Scripts/python.exe plan1/src/v2_rolling_eval.py

# figures
plan1/.venv/Scripts/python.exe plan1/src/plot_v2.py
plan1/.venv/Scripts/python.exe plan1/src/plot_journals.py   # journal-formatted versions (vector + 1200 dpi TIFF)
```

Fine-tuning used fixed seeds; GPU computation may still differ slightly between runs and hardware.

## Use of generative AI

The analysis code was written with the help of Claude (Anthropic) through Claude Code.

## License

Code: MIT License (see `LICENSE`). The UWHVF data are distributed by their authors under the BSD 3-Clause License and are not included here.
