# AI4T Digital Twin — Calibrated 5G QoE Forecasting

A digital-twin pipeline that forecasts Quality of Experience (QoE) degradation
on a 5G radio access network, produces calibrated confidence scores, and
explains each prediction with a tool-grounded LLM. This is the final project
for the AIvancity PGE5 2025-26 program (supervised by Pr. Abdelhamid Mellouk).

## Overview

The project uses the [5G-QoERA](https://github.com/telematics-lab/5G-QoERA)
driving-test dataset (per-base-station TSV traces of throughput, allocated
PRBs, distance to the base station, packet loss, and video MOS) to build a
digital twin that:

1. **Predicts** upcoming QoE degradation (MOS < 3) ahead of time from a
   sliding window of recent radio/network measurements.
2. **Calibrates** the predicted probabilities (Platt scaling, isotonic
   regression, Mondrian conformalized quantile regression) so that a reported
   confidence can be trusted.
3. **Quantifies uncertainty** on the forecast MOS itself, via quantile
   regression and MC-dropout epistemic estimates.
4. **Explains** each alert in natural language through an LLM that only
   verbalises evidence computed deterministically in code ("tools"), so
   explanations stay grounded and auditable.
5. **Stress-tests** generalization with out-of-distribution splits: unseen
   base stations (leave-one-BS-out) and temporal shift.

## Repository layout

```
.
├── ai4-iot-1.ipynb        # Exploratory notebook: full study, data exploration,
│                           # feature engineering, model iteration (raw research log)
├── ai4-iot-exp.ipynb      # Clean, sectioned rewrite of the pipeline (see below)
├── paper/
│   └── ai4iot.pdf         # Write-up of the study
├── instruction/
│   └── FinalProject_aivancity_PGE5_25-26.PrAbdelhamid MELLOUK.pdf
│                           # Project brief from the supervisor
├── figures/               # Generated figures (vector PDF + 300-dpi PNG)
│   ├── fig1_degradation_vs_prb.pdf
│   ├── fig2_reliability_tabular.pdf
│   ├── fig3_tradeoff_horizon.pdf
│   ├── fig4_lead_time.pdf
│   ├── fig5_cqr_width.pdf
│   ├── fig6_ood_loco.pdf
│   ├── fig7_attribution.pdf
│   ├── attribution_heatmap.png
│   ├── bootstrap_ece_diff.png
│   ├── gru_reliability.png
│   ├── lead_time_corrected.png
│   ├── lead_time_distribution.png
│   └── reliability_diagram.png
└── results/                # Metrics exported as CSV (used to build the figures/paper)
    ├── archirtecture.csv           # Per-architecture comparison (F1, PR-AUC, ECE, Brier)
    ├── gru_sweep_classification.csv# Window x horizon sweep, classification metrics
    ├── gru_sweep_regression.csv    # Window x horizon sweep, regression metrics
    ├── sweep.csv                   # Condensed window x horizon trade-off table
    ├── loco.csv                    # Leave-one-BS-out generalization results
    ├── llm_evaluation_cases.csv    # Raw LLM explanation cases (evidence + text)
    ├── llm_evaluation_v2.csv / v3.csv / qwen.csv / final.csv
    │                                # Successive iterations of the grounded LLM evaluation
```

## Pipeline (`ai4-iot-exp.ipynb`)

The clean notebook is organized as one section per code cell, meant to be run
top to bottom on Kaggle (GPU T4):

| Section | Content |
|---|---|
| 0 | Setup, seeding, plotting style |
| 1 | Data loading and preprocessing (per-BS TSV loading, distance to serving BS, session segmentation) |
| 2 | Tabular baselines with a three-way temporal split; Platt scaling vs. isotonic calibration |
| 3 | Sequence models — GRU, LSTM, BiLSTM, Transformer — on sliding windows |
| 4 | Window × horizon sweep (W ∈ {5,10,20}, H ∈ {1,3,5}) and the accuracy/calibration/lead-time trade-off |
| 5 | Lead-time analysis at the reference configuration |
| 6 | Uncertainty quantification: quantile regression, Mondrian CQR, MC-dropout |
| 7 | Out-of-distribution robustness: leave-one-BS-out and temporal shift |
| 8 | Attribution: GRU gradient saliency and Transformer attention weights |
| 9 | Grounded LLM explanation (deterministic "tools" + Qwen2.5-7B verbalisation) |
| 10 | Save model weights, scalers, and calibrators |
| 11 | Figure and results inventory |

**Before running:**
1. Set the accelerator to GPU T4 (Kaggle notebook settings).
2. Clone the dataset repo and point `DATA_DIR` to it:
   ```bash
   git clone https://github.com/telematics-lab/5G-QoERA.git /kaggle/working/5G-QoERA
   ```
3. Run the sections in order. Figures are written to `/kaggle/working/figures`
   (vector PDF + 300-dpi PNG) and weights to `/kaggle/working/saved_models`.
4. Save the notebook version (commit) so Kaggle outputs persist, then export
   the figures/results into this repo's `figures/` and `results/` folders.

`ai4-iot-1.ipynb` is the original exploratory notebook kept for reference —
it contains the full research log (data exploration, feature engineering,
model iteration, the CQR and attribution experiments) in the order they were
actually developed, including intermediate/abandoned attempts.

## Results at a glance

- `results/archirtecture.csv` — GRU vs. other architectures (F1, PR-AUC, ECE
  before/after isotonic calibration, Brier score).
- `results/gru_sweep_classification.csv` / `gru_sweep_regression.csv` — full
  window × horizon sweep, including lead-time statistics (`pct_early`,
  `pct_missed`, `mean_lead_if_early`).
- `results/loco.csv` — F1 and calibration error when holding out each base
  station in turn.
- `results/llm_evaluation_*.csv` — case-by-case LLM explanations with
  human-annotated correctness, completeness, and groundedness flags.

## Requirements

The notebooks are designed to run on Kaggle with a GPU T4 accelerator.
Key dependencies: `torch`, `scikit-learn`, `lightgbm` (optional, for the
tabular baseline), `transformers`, `accelerate`, `bitsandbytes`, `lazypredict`,
`pandas`, `numpy`, `matplotlib`.

## Data

This project consumes the [5G-QoERA](https://github.com/telematics-lab/5G-QoERA)
dataset (per-base-station driving-test traces). It is not vendored in this
repository — clone it separately as shown above.
