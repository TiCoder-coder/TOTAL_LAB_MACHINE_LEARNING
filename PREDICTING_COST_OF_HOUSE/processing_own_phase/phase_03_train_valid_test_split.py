required = ["PHASE_2_COMPLETE", "df", "TARGET", "train_test_split"]
missing = [name for name in required if name not in globals()]
assert not missing, f"Phase 3 requires previous objects first. Missing: {missing}"

X = df.drop(columns=[TARGET])
y = df[TARGET].copy()
price_bin = pd.qcut(y, q=10, duplicates="drop", labels=False)

X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=price_bin
)
temp_bin = pd.qcut(y_temp, q=5, duplicates="drop", labels=False)
X_valid, X_test, y_valid, y_test = train_test_split(
    X_temp, y_temp, test_size=0.50, random_state=RANDOM_STATE, stratify=temp_bin
)

train_df = X_train.copy()
train_df[TARGET] = y_train
valid_df = X_valid.copy()
valid_df[TARGET] = y_valid
test_df = X_test.copy()
test_df[TARGET] = y_test

split_summary_df = pd.DataFrame([
    {"split": "Train", "rows": len(train_df), "percent": len(train_df) / len(df) * 100, "target_mean": y_train.mean(), "target_median": y_train.median()},
    {"split": "Validation", "rows": len(valid_df), "percent": len(valid_df) / len(df) * 100, "target_mean": y_valid.mean(), "target_median": y_valid.median()},
    {"split": "Test", "rows": len(test_df), "percent": len(test_df) / len(df) * 100, "target_mean": y_test.mean(), "target_median": y_test.median()},
])
display_styled_table(split_summary_df, caption="Phase 3 — Split Summary")

display_metric_cards([
    {"label": "Train rows", "value": f"{len(train_df):,}"},
    {"label": "Validation rows", "value": f"{len(valid_df):,}"},
    {"label": "Test rows", "value": f"{len(test_df):,}"},
    {"label": "Feature columns", "value": f"{X_train.shape[1]:,}"},
])

PHASE_3_COMPLETE = True
