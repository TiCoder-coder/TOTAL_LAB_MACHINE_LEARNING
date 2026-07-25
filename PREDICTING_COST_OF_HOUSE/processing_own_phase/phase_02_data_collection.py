required = ["PHASE_1_COMPLETE", "DATA_PATH", "display_metric_cards", "display_styled_table"]
missing = [name for name in required if name not in globals()]
assert not missing, f"Phase 2 requires Phase 1 objects first. Missing: {missing}"
assert DATA_PATH.exists(), f"Data file not found: {DATA_PATH}"

df = pd.read_csv(DATA_PATH)
TARGET = "median_house_value"
assert TARGET in df.columns, f"Target column {TARGET!r} not found."

numeric_raw_cols = df.select_dtypes(include=[np.number]).columns.tolist()
categorical_raw_cols = df.select_dtypes(exclude=[np.number]).columns.tolist()
missing_cells = int(df.isna().sum().sum())

display_metric_cards([
    {"label": "Raw rows", "value": f"{len(df):,}"},
    {"label": "Raw columns", "value": f"{df.shape[1]:,}"},
    {"label": "Target", "value": TARGET},
    {"label": "Missing cells", "value": f"{missing_cells:,}"},
    {"label": "Categorical columns", "value": f"{len(categorical_raw_cols):,}"},
])

display_styled_table(df.head(10), caption="Phase 2 — Raw Housing Data Preview", max_rows=10)

schema_rows = []
for col in df.columns:
    sample_values = ", ".join(map(str, df[col].dropna().astype(str).unique()[:3]))
    schema_rows.append({
        "column": col,
        "dtype": str(df[col].dtype),
        "missing_count": int(df[col].isna().sum()),
        "missing_pct": f"{df[col].isna().mean() * 100:.2f}%",
        "unique_values": int(df[col].nunique(dropna=True)),
        "sample_values": sample_values,
    })
schema_df = pd.DataFrame(schema_rows)
display_styled_table(schema_df, caption="Phase 2 — Raw Schema Check", max_rows=None)

target_summary_df = pd.DataFrame({
    "metric": ["count", "mean", "median", "std", "min", "p25", "p75", "max"],
    "value": [
        df[TARGET].count(),
        df[TARGET].mean(),
        df[TARGET].median(),
        df[TARGET].std(),
        df[TARGET].min(),
        df[TARGET].quantile(0.25),
        df[TARGET].quantile(0.75),
        df[TARGET].max(),
    ],
})
display_styled_table(target_summary_df, caption="Phase 2 — Target Overview")

PHASE_2_COMPLETE = True
