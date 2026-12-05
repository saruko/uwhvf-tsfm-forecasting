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

## Terminology

The manuscript uses the terms below. The code, the result files and the analysis plan keep their original names, which were fixed before the manuscript terms were chosen.

| Manuscript term | Name in code, result files and analysis plan |
|---|---|
| benchmark (primary benchmark) | reference (`reference_selection.json`, `*_vs_reference.csv`) |
| mean with drift | `MeanDrift`; drift-corrected mean; mean + population drift |
| historical mean | `Mean`; mean of past tests |
| naïve forecast | `LOCF`; last observation |
| simple exponential smoothing (SES) | `SES_a0.5`; exponential smoothing |
| smoothing parameter α | weight α |
| test–retest variability | measurement noise (`noise_floor.csv`) |
| forecast horizon (one to three tests ahead) | `h`; tests ahead |
| number of input tests | `k` |
| test time / test order | `PLR` / `PLR_index`; test times / test order |
| fast progressors | progression strata (`posthoc_strata_progression.csv`) |

## Verifying the analysis plan

The plan was fixed on 2026-10-02, before the analyses, by recording its SHA-256 in a version-control commit of the author's working repository. This public repository is a later snapshot of that work. Later changes to the plan only append dated records after the fixed text, so the fixed version is the first 91 lines of `analysis_plan_v2.md`:

```bash
head -n 91 analysis_plan_v2.md | tr -d '\r' | sha256sum
# a4451d7b9d66f2b9616db718f1204e2cd6c1de269dbb536a1ca06a10837469b6
```

The same text with Windows (CRLF) line endings has SHA-256 `6e8fcc623c55f8394994c54fade5586dcdd9e6e9e4a0026d6b9e496ab9cb0bc0`, the value recorded at the time.

This public repository is published as snapshots without the history of the working repository, so its commit dates show when each snapshot was published, not when the plan entries were recorded or the analyses were run. The dated records in `analysis_plan_v2.md` state the order of recording and execution. The working repository's history can be made available to the journal editor on request.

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

Three virtual environments were used (Python 3.12.10, Windows 11). The exact versions that produced the reported results are in `env/reported-results/`. The files directly in `env/` were later updated to fix known security vulnerabilities (certifi, Pillow, PyTorch in the GPU environment, and others), and the analyses have not been re-run with the updated versions.

Later, the GPU environment (from 2026-10-23) and the CPU environment (from 2026-11-14) were recreated under Python 3.14 with the same package versions (onnxruntime, which the code does not use, was left out of the CPU environment). After the CPU environment was recreated, the unit tests, the six primary comparisons and a subset of saved forecasts were reproduced. The post hoc analyses dated 2026-11-14 or later in the deviation log of `analysis_plan_v2.md`, which names the script for each analysis, therefore ran under Python 3.14. The Moirai environment stayed on Python 3.12.

| Environment | Used for | Requirements |
|---|---|---|
| `plan1/.venv` | Data preparation, classical methods, statistics, figures | `env/reported-results/requirements-cpu.txt` |
| `plan1/.venv_gpu` | Chronos, TimesFM, GRU, fine-tuning (PyTorch 2.11 with CUDA 12.8; one NVIDIA GeForce RTX 5080) | `env/reported-results/requirements-gpu.txt` |
| `plan1/.venv_moirai` | Moirai 2.0 (uni2ts 2.0.0, which needs an older PyTorch) | `env/reported-results/requirements-moirai.txt` |

The CUDA build of PyTorch must be installed from the PyTorch index (for example `--extra-index-url https://download.pytorch.org/whl/cu128`).

`env/requirements-moirai.txt` still pins torch 2.4.1, datasets 2.17.1, fsspec 2023.10.0, python-dotenv 1.0.0 and hydra-core 1.3.0, because uni2ts 2.0.0 requires exactly these versions. These versions have known vulnerabilities, for example arbitrary code execution when `torch.load` reads a crafted checkpoint (CVE-2025-32434). Use this environment only with trusted data and checkpoints (the official `Salesforce/moirai-2.0-R-small` weights).

Pretrained checkpoints (Hugging Face): `amazon/chronos-bolt-tiny`, `amazon/chronos-bolt-base`, `amazon/chronos-2`, `google/timesfm-2.5-200m-pytorch`, `google/timesfm-3.0-pytorch`, `Salesforce/moirai-2.0-R-small` (revisions below). Fine-tuned weights are not included (about 0.46 GB per fold, five folds); the fine-tuning scripts regenerate them with fixed seeds.

Checkpoint revisions used (all downloaded on 2026-10-01):

| Checkpoint | Revision |
|---|---|
| `amazon/chronos-bolt-tiny` | `a0e552de83495b5c28c14c71c374f3e33280b340` |
| `amazon/chronos-bolt-base` | `5d9f166d69f47aef3401367a7b842e78fe97b121` |
| `amazon/chronos-2` | `29ec3766d36d6f73f0696f85560a422f50e8498c` |
| `google/timesfm-2.5-200m-pytorch` | `1d952420fba87f3c6dee4f240de0f1a0fbc790e3` |
| `google/timesfm-3.0-pytorch` | `43046b85ec22d584a13f8098c2ed39c889e129c2` |
| `Salesforce/moirai-2.0-R-small` | `30f43ff08c8494f4943ae1521e9d4e94a0fbb389` |


## Reproducing the results

Run from the parent directory of `plan1`. Commands are shown for Windows virtual environments (`Scripts/python.exe`); on Linux or macOS use `bin/python`.

```bash
# unit tests (synthetic data)
PYTHONPATH=plan1/src python plan1/tests/test_baselines.py
PYTHONPATH=plan1/src python plan1/tests/test_v2.py
PYTHONPATH=plan1/src python plan1/tests/test_longhorizon.py
PYTHONPATH=plan1/src python plan1/tests/test_ar1.py
PYTHONPATH=plan1/src python plan1/tests/test_intervals.py
PYTHONPATH=plan1/src python plan1/tests/test_posthoc_1114.py
PYTHONPATH=plan1/src plan1/.venv_gpu/Scripts/python.exe plan1/tests/test_wen.py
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
plan1/.venv_gpu/Scripts/python.exe plan1/src/v2_timesfm_ft.py --eyes 5
PYTHONPATH=plan1/src plan1/.venv/Scripts/python.exe plan1/src/v2_timesfm_ft_stats.py
PYTHONPATH=plan1/src plan1/.venv/Scripts/python.exe plan1/src/v2_timesfm_ft_stats.py --lora
PYTHONPATH=plan1/src plan1/.venv/Scripts/python.exe plan1/src/v2_timesfm_ft_stats.py --eyes5
PYTHONPATH=plan1/src plan1/.venv_gpu/Scripts/python.exe plan1/src/v2_additional_gru.py   # run before v2_additional.py
PYTHONPATH=plan1/src plan1/.venv_gpu/Scripts/python.exe plan1/src/v2_additional.py
PYTHONPATH=plan1/src plan1/.venv_gpu/Scripts/python.exe plan1/src/v2_rolling_eval.py
# post hoc analyses recorded on 2026-11-14: seeds (e), first-start training windows (f), AUC within k (g)
for s in 1 2 3 4; do PYTHONPATH=plan1/src plan1/.venv_gpu/Scripts/python.exe plan1/src/v2_finetune.py --seed-index $s; done
for s in 1 2 3 4; do plan1/.venv_gpu/Scripts/python.exe plan1/src/v2_timesfm_ft.py --eyes 5 --seed-index $s; done
for s in 1 2 3 4; do PYTHONPATH=plan1/src plan1/.venv_gpu/Scripts/python.exe plan1/src/v2_gru.py --seed-index $s; done
PYTHONPATH=plan1/src plan1/.venv_gpu/Scripts/python.exe plan1/src/v2_gru.py --first-window
PYTHONPATH=plan1/src plan1/.venv/Scripts/python.exe plan1/src/v2_posthoc_1114.py --firstwindow-fit
PYTHONPATH=plan1/src plan1/.venv/Scripts/python.exe plan1/src/v2_posthoc_1114.py --firstwindow
PYTHONPATH=plan1/src plan1/.venv/Scripts/python.exe plan1/src/v2_posthoc_1114.py --seeds
PYTHONPATH=plan1/src plan1/.venv/Scripts/python.exe plan1/src/v2_posthoc_1114.py --auc
PYTHONPATH=plan1/src plan1/.venv/Scripts/python.exe plan1/src/v2_intervals.py   # (h) prediction-interval calibration and audit

# post hoc analyses recorded on 2026-11-14 to 2026-11-20: (i)-(v)
PYTHONPATH=plan1/src plan1/.venv/Scripts/python.exe plan1/src/v2_ar1.py                         # (i) pointwise AR(1)
PYTHONPATH=plan1/src plan1/.venv_gpu/Scripts/python.exe plan1/src/v2_timesfm_ft_curve.py --eyes 5    # (j) TimesFM 2.5 training curve
PYTHONPATH=plan1/src plan1/.venv_gpu/Scripts/python.exe plan1/src/v2_timesfm_ft_curve.py --eyes 256
PYTHONPATH=plan1/src plan1/.venv/Scripts/python.exe plan1/src/v2_timesfm_curve_summary.py
PYTHONPATH=plan1/src plan1/.venv_gpu/Scripts/python.exe plan1/src/v2_wen.py                     # (k) CascadeNet-5
PYTHONPATH=plan1/src plan1/.venv_gpu/Scripts/python.exe plan1/src/v2_gru.py --tune              # (l) tuned GRU
PYTHONPATH=plan1/src plan1/.venv/Scripts/python.exe plan1/src/v2_posthoc_models.py              # (k)-(l) summary
PYTHONPATH=plan1/src plan1/.venv/Scripts/python.exe plan1/src/v2_strata.py                      # (m), (t) sensitivity and progression strata
PYTHONPATH=plan1/src plan1/.venv/Scripts/python.exe plan1/src/v2_zeroshot_vs_ses.py             # (n) zero-shot vs SES
PYTHONPATH=plan1/src plan1/.venv_gpu/Scripts/python.exe plan1/src/v2_finetune_time.py           # (o) fine-tuned Chronos-2 with time covariates
PYTHONPATH=plan1/src plan1/.venv/Scripts/python.exe plan1/src/v2_finetune_time_stats.py
PYTHONPATH=plan1/src plan1/.venv/Scripts/python.exe plan1/src/v2_clip40.py                      # (p) targets clipped at 40 dB
plan1/.venv/Scripts/python.exe plan1/src/v2_count_eyes.py                                       # (q) cohort eye count check
PYTHONPATH=plan1/src plan1/.venv/Scripts/python.exe plan1/src/v2_rmse_bias.py                   # (r)-(s) RMSE, bias, and zero-shot by k
PYTHONPATH=plan1/src plan1/.venv_gpu/Scripts/python.exe plan1/src/v2_intervals_nested.py --fit  # (u) nested cross-conformal calibration
PYTHONPATH=plan1/src plan1/.venv_gpu/Scripts/python.exe plan1/src/v2_intervals_nested.py --calibrate
PYTHONPATH=plan1/src plan1/.venv_gpu/Scripts/python.exe plan1/src/v2_finetune_uni.py            # (v) univariate Chronos-2 fine-tuning (exploratory)
PYTHONPATH=plan1/src plan1/.venv_gpu/Scripts/python.exe plan1/src/v2_finetune_uni_stats.py
PYTHONPATH=plan1/src plan1/.venv/Scripts/python.exe plan1/src/v2_weighting.py                   # (w) equal weighting by eye or patient
PYTHONPATH=plan1/src plan1/.venv/Scripts/python.exe plan1/src/v2_posthoc_reanalysis.py          # post hoc re-aggregations of saved forecasts (2026-11-27)
PYTHONPATH=plan1/src plan1/.venv/Scripts/python.exe plan1/src/v2_posthoc_k6to10.py              # k=6-10 one-test-ahead comparison (2026-11-28)

# figures
plan1/.venv/Scripts/python.exe plan1/src/plot_v2.py
plan1/.venv/Scripts/python.exe plan1/src/plot_journals.py   # journal-formatted versions (vector + 1200 dpi TIFF)
plan1/.venv/Scripts/python.exe plan1/src/plot_journals.py tvst_v18   # TVST manuscript figures
plan1/.venv/Scripts/python.exe plan1/src/plot_journals.py io_v18     # International Ophthalmology manuscript figures
```

Fine-tuning used fixed seeds; GPU computation may still differ slightly between runs and hardware.

## Use of generative AI

The analysis code was written with the help of Claude (Anthropic) and Gemini (Google).

## License

Code: MIT License (see `LICENSE`). The UWHVF data are distributed by their authors under the BSD 3-Clause License and are not included here.
