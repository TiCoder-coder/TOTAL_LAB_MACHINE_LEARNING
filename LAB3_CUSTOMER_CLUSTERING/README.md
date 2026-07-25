# Customer Clustering with K-Means

End-to-end unsupervised customer segmentation lab using train-fitted feature engineering, validation-led model-space selection, K-Means K search, stability analysis, customer profiling, final test evaluation, artifact export, and inference.

## Scope

- Operational model: K-Means only.
- Phase 8 selects feature subset, preprocessing, and optional PCA with one fixed reference `K=8`; it does not select `FINAL_K`.
- Phase 12 searches `K=2..12` and K-Means hyperparameters on train; Phase 13 selects `FINAL_K`.
- Phase 18 fits the final model on train and reports validation metrics.
- Phase 23 provides the detailed test-only report for internal, external, and augmented test sources without refitting.
- Phase 24 finalizes K-Means readiness. The script keeps the legacy filename `phase_24_model_comparison.py`, but no second clustering algorithm is active.
- Phase 27 provides reusable inference for new raw customer rows.

## Repository Layout

```text
CUSTOMER_CLUSTERING_LATEST/
├── clustering/
│   └── Customer_clustering.ipynb
├── data/
│   └── marketing_campaign.xls
├── data_adition_for_testing/
│   └── OnlineRetail_MARKETING_CAMPAIGN_SCHEMA.csv
├── processing_own_phase/
│   ├── phase_01_import_library.py
│   ├── ...
│   ├── phase_27_inference.py
│   └── _archived_removed_phases/
├── output/
│   ├── artifacts/
│   ├── logs/
│   └── plots/
└── README.md
```

The active notebook calls each script with `exec(..., globals())`, so phases must be run in order in the same kernel.

## Data Protocol

The original `marketing_campaign.xls` dataset contains 2,240 customers and is split before model fitting:

| Dataset | Construction | Role |
|---|---|---|
| Train | 80% of original data | EDA, train-fitted feature engineering/preprocessing, model-space search, K search, and final fit |
| Validation | 10% of original data | Phase 8 model-space selection and Phase 18 final validation |
| Internal test | 10% of original data | Original-domain holdout diagnostic |
| External test | Schema-matched external file | Distribution-shift/generalization diagnostic only |
| Augmented test | Internal test + external test | Final combined test evaluation |
| Full | Original data + external rows | Reporting, profiling, and inference demonstrations after model freeze |

`Response` is not a supervised target. The project has no true segment labels, so final quality is assessed with internal clustering metrics and stability/business checks rather than classification accuracy.

The external file is schema harmonized but may represent a different population. Its metrics must be interpreted as a stress/distribution-shift test, not as a like-for-like benchmark with the original dataset.

## Active Pipeline

| Phase | Responsibility |
|---:|---|
| 1 | Imports, paths, seeds, display helpers, and `K_RANGE=2..12` |
| 2 | Load original data, split 80/10/10, validate external schema, and create augmented test |
| 3 | Schema, row-count, missing-value, and split-integrity audit |
| 4 | Train-only EDA and candidate-feature evidence |
| 5 | Train-fitted cleaning and marketing feature engineering |
| 5.4 | Distribution-shift diagnostics; no fitting or tuning |
| 6 | Elastic Net proxy diagnostic using `log1p(TotalSpent)`; auxiliary evidence only |
| 7 | Build candidate clustering feature set |
| 8 | Validation-only feature/preprocessing/PCA search with fixed reference K |
| 9 | Explicit K-Means baseline (`K=8`, `k-means++`, `n_init=10`) |
| 10 | Three-way processed-feature subset fairness check |
| 11 | Random, single-cluster, weak-initialization, and reference K-Means baselines |
| 12 | Train-only K search and non-K hyperparameter grid |
| 13 | Weighted `FINAL_K` selection and business constraints |
| 14 | Under/over-segmentation heuristic diagnostics |
| 15 | Subsample resampling stability with pairwise ARI |
| 16 | Bootstrap uncertainty and paired permutation tests |
| 17 | K-evolution visualization |
| 18 | Final train fit and validation evaluation |
| 19 | Iterative K-Means convergence tracking with PyTorch or NumPy fallback |
| 20 | No-refit metric/distribution stability across splits |
| 21 | Cluster profiles, personas, and marketing recommendations |
| 22 | Random Forest proxy explanation with optional SHAP |
| 23 | No-refit internal/external/augmented test evaluation |
| 24 | K-Means-only readiness decision |
| 25 | Final artifact/model package export |
| 26 | Markdown/HTML final report |
| 27 | No-refit inference/scoring helper |

Archived Phase 11 PCA diagnostics and Phase 13 geometry evaluation are retained under `processing_own_phase/_archived_removed_phases/` for reference and are not part of the active execution order.

## Evaluation

The pipeline combines complementary signals:

- Inertia/WCSS and WCSS per sample: compactness; lower is better only when comparing models on the same data and feature space.
- Silhouette and negative-silhouette percentage: cohesion versus separation; higher Silhouette and fewer negative samples are better.
- Davies-Bouldin: cluster overlap/dispersion; lower is better.
- Calinski-Harabasz: between-cluster separation relative to within-cluster dispersion; higher is better on the same dataset.
- Dunn index: minimum separation relative to maximum within-cluster diameter; higher is better.
- Cluster balance, smallest-cluster percentage, missing clusters, and cluster-size CV.
- ARI across seeds/subsamples, NMI for tracker-to-sklearn agreement, metric drift, centroid-distance drift, and cluster-distribution drift.
- Bootstrap confidence intervals and paired permutation tests for uncertainty/significance.

These are internal metrics, not proof of a true customer taxonomy. Persona quality still requires domain review and downstream business experiments.

## Leakage and Evaluation Boundaries

- Split occurs before feature engineering, imputation, scaling, winsorization, transformation, PCA, or K-Means fitting.
- Train-fitted objects transform validation and test; they are not refit on those splits.
- Phase 8 uses validation only to select feature/preprocessing/PCA and holds K fixed.
- Phase 12/13 own K search/selection and use training outputs.
- Phase 18 fits on train and reports validation quality.
- Phase 5.4 and Phase 20 inspect test distributions/metrics as diagnostics, and Phase 21 includes assigned test rows in descriptive profiling. They do not refit or retune the model. Therefore, this notebook uses a **diagnostic holdout protocol**, not a perfectly blind test protocol.
- Phase 23 is the dedicated detailed test report after the model configuration is frozen.
- Phase 27 reuses trained objects and never refits during inference.

For a strict blind benchmark, remove test from Phase 5.4, Phase 20, and Phase 21 during development, run Phase 23 once at the end, and keep a separate unseen deployment dataset.

## Environment

The notebook metadata targets Python 3.10. Core packages are:

```bash
python -m pip install numpy pandas scipy matplotlib seaborn scikit-learn joblib xlrd ipython jupyter
```

Optional packages:

```bash
python -m pip install torch shap
```

- PyTorch is optional because Phase 19 has a NumPy fallback.
- SHAP is optional because Phase 22 falls back to Random Forest feature importance.

`PROJECT_ROOT` is currently configured as an absolute path in `processing_own_phase/phase_01_import_library.py`. Update it before running the project from another location.

## Running the Notebook

1. Open `clustering/Customer_clustering.ipynb`.
2. Select the Python 3.10 environment containing the required packages.
3. Restart the kernel to clear stale phase variables.
4. Run all cells from top to bottom without skipping phases.
5. Review quality-check tables and warnings before using exported artifacts.

Generated output from an older run may be stale after code changes. Rerun the notebook end to end before presenting metrics or reports.

## Key Outputs

- Plots: `output/plots/`
- Logs and CSV diagnostics: `output/logs/`
- Per-phase logs: `output/logs/phase_logs/`
- Phase 25 model package: `output/artifacts/phase18_final_export/`
- Phase 25 zip package: `output/artifacts/phase18_customer_clustering_final_export.zip`
- Phase 26 final Markdown/HTML report: `output/artifacts/phase19_final_report/`
- Phase 27 inference usage note: `output/artifacts/phase29_inference_usage.md`

These paths retain legacy internal phase names for backward compatibility; their active owners are Phase 25, Phase 26, and Phase 27.

## Reproducibility

- Global random seed: `42`.
- K search range: `2..12`.
- Original split: 80/10/10.
- Feature engineering, preprocessing, optional PCA, and final K-Means are fitted on train.
- Phase-level assertions verify row counts, schemas, finite matrices, cluster counts, and required upstream outputs.
- Saved metadata, quality checks, manifests, model card, and final reports record the executed configuration.

## Main Limitations

- K-Means favors roughly spherical clusters under Euclidean distance and is sensitive to scaling and outliers.
- The external test is schema-mapped and may not share the original data-generating process.
- There are no true segment labels; ARI/NMI compare clustering runs with each other, not against external ground truth.
- The Phase 6 Elastic Net target is a spending proxy and must not be interpreted as the clustering objective.
- SHAP in Phase 22 explains a Random Forest proxy, not K-Means directly, and feature importance is not causal.
- Distance-based confidence in Phase 27 is a heuristic, not a calibrated probability.
- Persona names and recommendations require business validation and A/B testing.

## Author

- Võ Anh Nhật
- Phone: 0335052899
- Email: voanhnhat1612@gmail.com
- Ho Chi Minh City University of Transport
- Major: Frontend Developer and Data Science
