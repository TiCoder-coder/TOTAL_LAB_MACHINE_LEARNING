required = ["PHASE_6_COMPLETE", "X_train_fe", "ColumnTransformer", "Pipeline", "SimpleImputer", "StandardScaler", "OneHotEncoder", "HousingFeatureEngineer", "HousingOutlierClipper", "clone"]
missing = [name for name in required if name not in globals()]
assert not missing, f"Phase 7 requires previous objects first. Missing: {missing}"

numeric_features = X_train_fe.select_dtypes(include=[np.number]).columns.tolist()
categorical_features = X_train_fe.select_dtypes(exclude=[np.number]).columns.tolist()

numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
])

transformers = [("numeric", numeric_pipeline, numeric_features)]
if categorical_features:
    transformers.append(("categorical", categorical_pipeline, categorical_features))

preprocessor = ColumnTransformer(transformers=transformers, remainder="drop")


def build_model_pipeline(regressor):
    return Pipeline([
        ("feature_engineering", HousingFeatureEngineer()),
        ("outlier_clipper", HousingOutlierClipper()),
        ("preprocessor", clone(preprocessor)),
        ("model", regressor),
    ])

preprocessing_summary_df = pd.DataFrame([
    {"group": "Numeric", "columns": len(numeric_features), "processing": "Median imputation + StandardScaler"},
    {"group": "Categorical", "columns": len(categorical_features), "processing": "Most-frequent imputation + OneHotEncoder"},
    {"group": "Feature engineering", "columns": len(engineered_features), "processing": "Reusable HousingFeatureEngineer: tao 5 ratio features moi (KHONG clip)"},
    {"group": "Outlier clipping", "columns": "3 ratio features", "processing": "HousingOutlierClipper: clip rooms/bedrooms/population_per_household"},
])
display_styled_table(preprocessing_summary_df, caption="Phase 7 — Preprocessing Pipeline Summary", max_rows=None)

PHASE_7_COMPLETE = True
