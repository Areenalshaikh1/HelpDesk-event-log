# Digital Transformation Score (DTS)

Code and data outputs for the research article
**"Digital Transformation Score (DTS): An Event-Log-Driven Framework for Measuring Process Maturity, Automation Readiness, and Business Value"**
(Areen Alshaikh, Salma Elhag).

DTS measures process-level digitalization maturity, the operational layer of digital transformation, directly from an event log. It computes 13 indicators in five
dimensions, weights them with data-driven methods (Entropy, CRITIC), validates the score with eight tests, and adds a
predictive layer (ridge, random forest, gradient boosting) explained with exact Shapley values.

## Dataset

Help desk event log of an Italian software company: M. Polato, 4TU.ResearchData, 2017,
doi:[10.4121/uuid:0c60edf1-6f83-4e75-9367-4c63b3e9d5bb](https://doi.org/10.4121/uuid:0c60edf1-6f83-4e75-9367-4c63b3e9d5bb).

| File | Content |
| --- | --- |
| `data/helpdesk_raw.csv` | Original log with case attributes (21,348 events) |
| `data/helpdesk_prepared.xes` | Prepared log after duplicate removal (4,580 cases, 21,221 events) |
| `data/events.csv` | Prepared log as CSV (created by `xes_to_csv.py`) |

## How to run

```bash
pip install -r requirements.txt
python scripts/xes_to_csv.py data/helpdesk_prepared.xes data/events.csv
python scripts/tobe_replay.py data/events.csv outputs/replay      # re-simulates Scenarios A, B, C
python scripts/dts_analysis.py                                    # indicators, weights, DTS, validation, ML, Shapley (~2 min)
python scripts/dts_figures.py                                     # figures
```

Random seed: 42. Results are deterministic.

## Scripts

| Script | Purpose |
| --- | --- |
| `scripts/xes_to_csv.py` | Converts the prepared XES log to CSV |
| `scripts/tobe_replay.py` | Replays every real trace through the rules of Scenarios A, B and C |
| `scripts/replay_core.py` | The Scenario A/B replay rules as an importable module (per-case savings) |
| `scripts/dts_analysis.py` | Full DTS pipeline: segments, 13 indicators, normalisation, Entropy/CRITIC weights, scores, maturity levels, validation V1–V8, predictive layer, exact Shapley values |
| `scripts/dts_figures.py` | Figures 2–6 of the article |
| `scripts/earlier_work/` | Diagnosis (discovery, conformance, performance) and the earlier redesign/business-case scripts |

## Outputs

| File | Content |
| --- | --- |
| `outputs/segment_indicators.csv` | 13 raw indicators for the 38 quarter × product-line segments |
| `outputs/segment_indicators_normalised.csv` | Normalised indicators (0–100) |
| `outputs/weights_indicator.csv`, `weights_dimension.csv` | Entropy, CRITIC, equal and guideline weights |
| `outputs/segment_scores.csv` | DTS, dimension scores, maturity level, subsampling intervals, rank intervals, Scenario B targets |
| `outputs/scenario_indicators.csv`, `scenario_scores.csv` | AS-IS and Scenarios A, B, C on the same scale |
| `outputs/predictive_validity_pairs.csv` | Quarter t → t+1 pairs used in validation test V2 |
| `outputs/subsampling_dts.csv` | 300 subsample DTS values per segment (test V7) |
| `outputs/ml_loocv_predictions.csv` | Leave-one-out predictions of all models |
| `outputs/shap_per_segment.json` | Shapley values by dimension for every segment and target |
| `outputs/dts_results.json` | All summary results (weights, validation statistics, ML metrics, Shapley summaries) |
| `outputs/replay/` | Replayed logs of Scenarios A, B, C and replay statistics |
| `outputs/figures/` | Figures |

## Key results

- CRITIC dimension weights: OE 0.31, PQC 0.21, AR 0.13, RP 0.21, BV 0.14 (guideline 0.25/0.20/0.20/0.15/0.20).
- 38 segments: DTS 39.5–72.3 (mean 53.9); 1 Emerging, 29 Developing, 8 Advanced.
- Scenarios: AS-IS 61.7 < A 66.9 < C 89.9 < B 90.0.
- Predictive layer (LOOCV R²): delay reduction 0.96, compliance improvement 0.97, ROI 0.69.
