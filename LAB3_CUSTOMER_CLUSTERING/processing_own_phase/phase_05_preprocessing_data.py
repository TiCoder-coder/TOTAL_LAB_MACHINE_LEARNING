required_phase4_objects = [
    "PHASE_4_COMPLETE",
    "train_raw",
    "val_raw",
    "test_raw",
    "display_metric_cards",
    "display_styled_table",
    "save_current_figure",
    "STYLE",
]

missing_phase4_objects = [
    name for name in required_phase4_objects
    if name not in globals()
]

assert len(missing_phase4_objects) == 0, (
    "Phase 5 requires Phase 1, Phase 2, Phase 3, and Phase 4 to be loaded first. "
    f"Missing objects: {missing_phase4_objects}. "
    "Run Phase 1 to Phase 4 first using exec(..., globals()) or use %run -i."
)

assert PHASE_4_COMPLETE, "Phase 4 is not complete. Run Phase 4 before Phase 5."

phase5_start = time.time()


class MarketingFeatureEngineer:

    def __init__(self):
        self.spending_columns = [
            "MntWines",
            "MntFruits",
            "MntMeatProducts",
            "MntFishProducts",
            "MntSweetProducts",
            "MntGoldProds",
        ]

        self.purchase_columns = [
            "NumDealsPurchases",
            "NumWebPurchases",
            "NumCatalogPurchases",
            "NumStorePurchases",
        ]

        self.purchase_activity_columns = [
            "NumDealsPurchases",
            "NumWebPurchases",
            "NumCatalogPurchases",
            "NumStorePurchases",
            "NumWebVisitsMonth",
        ]

        self.campaign_columns = [
            "AcceptedCmp1",
            "AcceptedCmp2",
            "AcceptedCmp3",
            "AcceptedCmp4",
            "AcceptedCmp5",
        ]

        self.required_columns = [
            "ID",
            "Year_Birth",
            "Education",
            "Marital_Status",
            "Income",
            "Kidhome",
            "Teenhome",
            "Dt_Customer",
            "Recency",
            "Response",
        ] + self.spending_columns + self.purchase_activity_columns + self.campaign_columns

        self.reference_date_ = None
        self.reference_year_ = None
        self.age_min_ = 18
        self.age_max_ = 100
        self.income_lower_ = None
        self.income_upper_ = None
        self.outlier_strategy_ = "preserve_flag_and_transform"
        self.fitted_ = False

    def _parse_customer_date(self, series):
        return pd.to_datetime(
            series,
            errors="coerce",
            dayfirst=True,
        )

    def _safe_numeric(self, series):
        return pd.to_numeric(series, errors="coerce")

    def _signed_log1p(self, series):
        values = self._safe_numeric(series)
        return np.sign(values) * np.log1p(np.abs(values))

    def fit(self, df):
        missing_columns = [
            col for col in self.required_columns
            if col not in df.columns
        ]

        assert len(missing_columns) == 0, f"Missing required columns for Phase 5: {missing_columns}"

        train_dates = self._parse_customer_date(df["Dt_Customer"])
        assert train_dates.notna().sum() > 0, "Dt_Customer could not be parsed on training set."

        self.reference_date_ = train_dates.max()
        self.reference_year_ = int(self.reference_date_.year)

        train_income = self._safe_numeric(df["Income"]).dropna()

        assert len(train_income) > 0, "Income has no valid numeric values on training set."

        q1 = train_income.quantile(0.25)
        q3 = train_income.quantile(0.75)
        iqr = q3 - q1

        lower_bound = q1 - 1.5 * iqr
        upper_bound = q3 + 1.5 * iqr

        self.income_lower_ = max(0.0, float(lower_bound))
        self.income_upper_ = float(upper_bound)

        if self.income_upper_ <= self.income_lower_:
            self.income_lower_ = max(0.0, float(train_income.quantile(0.01)))
            self.income_upper_ = float(train_income.quantile(0.99))

        self.fitted_ = True

        return self

    def transform(self, df, split_name):
        assert self.fitted_, "MarketingFeatureEngineer must be fitted on train before transform."

        transformed_df = df.copy()

        transformed_df["Split"] = split_name

        transformed_df["Dt_Customer_Parsed"] = self._parse_customer_date(transformed_df["Dt_Customer"])

        transformed_df["Income_Original"] = self._safe_numeric(transformed_df["Income"])
        transformed_df["Income_Outlier"] = (
            (transformed_df["Income_Original"] < self.income_lower_)
            | (transformed_df["Income_Original"] > self.income_upper_)
        ).fillna(False).astype(int)

        transformed_df["Income"] = transformed_df["Income_Original"]
        transformed_df["Income_Log1p"] = self._signed_log1p(transformed_df["Income_Original"])
        transformed_df["Income_Capped"] = transformed_df["Income"]

        transformed_df["Age_Raw"] = self.reference_year_ - self._safe_numeric(transformed_df["Year_Birth"])

        transformed_df["Age_Outlier"] = (
            (transformed_df["Age_Raw"] < self.age_min_)
            | (transformed_df["Age_Raw"] > self.age_max_)
        ).fillna(False).astype(int)

        transformed_df["Age"] = transformed_df["Age_Raw"]
        transformed_df["Age_Log1p"] = self._signed_log1p(transformed_df["Age_Raw"])
        transformed_df["Age_Capped"] = transformed_df["Age"]

        transformed_df["Customer_Tenure_Days_Raw"] = (
            self.reference_date_ - transformed_df["Dt_Customer_Parsed"]
        ).dt.days

        transformed_df["Customer_Tenure_Negative"] = (
            transformed_df["Customer_Tenure_Days_Raw"] < 0
        ).fillna(False).astype(int)

        transformed_df["Customer_Tenure_Days"] = transformed_df["Customer_Tenure_Days_Raw"]
        transformed_df["Customer_Tenure_Days_Log1p"] = self._signed_log1p(
            transformed_df["Customer_Tenure_Days_Raw"]
        )

        transformed_df["Children"] = (
            self._safe_numeric(transformed_df["Kidhome"]).fillna(0)
            + self._safe_numeric(transformed_df["Teenhome"]).fillna(0)
        )

        transformed_df["Is_Parent"] = (transformed_df["Children"] > 0).astype(int)

        marital_lower = transformed_df["Marital_Status"].fillna("Unknown").astype(str).str.lower()

        transformed_df["Has_Partner"] = marital_lower.isin(
            [
                "married",
                "together",
            ]
        ).astype(int)

        transformed_df["Family_Size"] = 1 + transformed_df["Has_Partner"] + transformed_df["Children"]

        for col in self.spending_columns + self.purchase_activity_columns + self.campaign_columns + ["Response", "Recency"]:
            transformed_df[col] = self._safe_numeric(transformed_df[col])

        transformed_df["TotalSpent"] = transformed_df[self.spending_columns].sum(axis=1)

        transformed_df["TotalPurchases"] = transformed_df[self.purchase_columns].sum(axis=1)

        transformed_df["AvgSpendPerPurchase"] = np.where(
            transformed_df["TotalPurchases"] > 0,
            transformed_df["TotalSpent"] / transformed_df["TotalPurchases"],
            0.0,
        )

        transformed_df["WebPurchaseRatio"] = np.where(
            transformed_df["TotalPurchases"] > 0,
            transformed_df["NumWebPurchases"] / transformed_df["TotalPurchases"],
            0.0,
        )

        transformed_df["StorePurchaseRatio"] = np.where(
            transformed_df["TotalPurchases"] > 0,
            transformed_df["NumStorePurchases"] / transformed_df["TotalPurchases"],
            0.0,
        )

        transformed_df["CatalogPurchaseRatio"] = np.where(
            transformed_df["TotalPurchases"] > 0,
            transformed_df["NumCatalogPurchases"] / transformed_df["TotalPurchases"],
            0.0,
        )

        transformed_df["DealsPurchaseRatio"] = np.where(
            transformed_df["TotalPurchases"] > 0,
            transformed_df["NumDealsPurchases"] / transformed_df["TotalPurchases"],
            0.0,
        )

        transformed_df["TotalAcceptedCmp"] = transformed_df[self.campaign_columns].sum(axis=1)

        transformed_df["AnyAcceptedCmp"] = (transformed_df["TotalAcceptedCmp"] > 0).astype(int)

        transformed_df["Education_Group"] = transformed_df["Education"].map(
            {
                "Basic": "Basic",
                "2n Cycle": "Undergraduate",
                "Graduation": "Undergraduate",
                "Master": "Postgraduate",
                "PhD": "Postgraduate",
            }
        ).fillna("Other")

        transformed_df["Marital_Group"] = transformed_df["Marital_Status"].map(
            {
                "Single": "Single",
                "Alone": "Single",
                "YOLO": "Single",
                "Absurd": "Single",
                "Married": "Partner",
                "Together": "Partner",
                "Divorced": "Previously_Married",
                "Widow": "Previously_Married",
            }
        ).fillna("Other")

        transformed_df["Spending_Per_Child"] = np.where(
            transformed_df["Children"] > 0,
            transformed_df["TotalSpent"] / transformed_df["Children"],
            transformed_df["TotalSpent"],
        )

        transformed_df["Purchases_Per_Child"] = np.where(
            transformed_df["Children"] > 0,
            transformed_df["TotalPurchases"] / transformed_df["Children"],
            transformed_df["TotalPurchases"],
        )

        transformed_df["Web_Visits_Per_Web_Purchase"] = np.where(
            transformed_df["NumWebPurchases"] > 0,
            transformed_df["NumWebVisitsMonth"] / transformed_df["NumWebPurchases"],
            transformed_df["NumWebVisitsMonth"],
        )

        transformed_df["Feature_Engineering_Split"] = split_name

        return transformed_df

    def fit_transform(self, df, split_name):
        return self.fit(df).transform(df, split_name)

    def build_cleaning_rules_table(self):
        rows = [
            {
                "rule_name": "Reference date",
                "rule_value": str(self.reference_date_.date()),
                "fitted_on": "Train only",
                "applied_to": "Train / Validation / Test",
            },
            {
                "rule_name": "Reference year for Age",
                "rule_value": int(self.reference_year_),
                "fitted_on": "Train only",
                "applied_to": "Train / Validation / Test",
            },
            {
                "rule_name": "Age outlier flag range",
                "rule_value": f"{self.age_min_} to {self.age_max_}",
                "fitted_on": "Fixed business rule for flagging only",
                "applied_to": "Train / Validation / Test; Age is preserved, not removed",
            },
            {
                "rule_name": "Income lower outlier threshold",
                "rule_value": round(float(self.income_lower_), 4),
                "fitted_on": "Train only, IQR rule for flagging only",
                "applied_to": "Train / Validation / Test; Income is preserved, not capped",
            },
            {
                "rule_name": "Income upper outlier threshold",
                "rule_value": round(float(self.income_upper_), 4),
                "fitted_on": "Train only, IQR rule for flagging only",
                "applied_to": "Train / Validation / Test; Income is preserved, not capped",
            },
            {
                "rule_name": "Tenure negative handling",
                "rule_value": "Preserve signed tenure and add Customer_Tenure_Negative flag",
                "fitted_on": "Fixed business rule for flagging only",
                "applied_to": "Train / Validation / Test",
            },
            {
                "rule_name": "Outlier learning strategy",
                "rule_value": "Preserve raw numeric values + add outlier flags + add signed log1p features",
                "fitted_on": "Train thresholds only for flags",
                "applied_to": "Train / Validation / Test",
            },
        ]

        return pd.DataFrame(rows)


phase5_feature_engineer = MarketingFeatureEngineer()

train_fe = phase5_feature_engineer.fit_transform(train_raw, "train")
val_fe = phase5_feature_engineer.transform(val_raw, "validation")
test_fe = phase5_feature_engineer.transform(test_raw, "test")

train_fe["Test_Source"] = "train"
val_fe["Test_Source"] = "validation"

phase5_internal_test_rows = int(
    len(internal_test_raw)
    if "internal_test_raw" in globals()
    else len(test_fe)
)
phase5_external_test_rows = int(
    len(external_test_raw)
    if "external_test_raw" in globals()
    else max(0, len(test_fe) - phase5_internal_test_rows)
)

test_source_values = np.array(["augmented_test"] * len(test_fe), dtype=object)
test_source_values[:phase5_internal_test_rows] = "internal_test"

if phase5_external_test_rows > 0:
    test_source_values[phase5_internal_test_rows:] = "external_test"

test_fe["Test_Source"] = test_source_values

internal_test_fe = test_fe[test_fe["Test_Source"] == "internal_test"].copy()
external_test_fe = test_fe[test_fe["Test_Source"] == "external_test"].copy()
augmented_test_fe = test_fe.copy()

assert len(internal_test_fe) == phase5_internal_test_rows, (
    "Internal test feature-engineered row count does not match internal_test_raw."
)
assert len(internal_test_fe) + len(external_test_fe) == len(test_fe), (
    "Internal + external test rows must equal final augmented test rows."
)

full_fe = pd.concat(
    [
        train_fe,
        val_fe,
        test_fe,
    ],
    axis=0,
    ignore_index=True,
)

phase5_cleaning_rules_df = phase5_feature_engineer.build_cleaning_rules_table()

phase5_engineered_features = [
    "Split",
    "Dt_Customer_Parsed",
    "Income_Original",
    "Income_Outlier",
    "Income_Log1p",
    "Income_Capped",
    "Age_Raw",
    "Age_Outlier",
    "Age_Log1p",
    "Age",
    "Age_Capped",
    "Customer_Tenure_Days_Raw",
    "Customer_Tenure_Negative",
    "Customer_Tenure_Days",
    "Customer_Tenure_Days_Log1p",
    "Children",
    "Is_Parent",
    "Has_Partner",
    "Family_Size",
    "TotalSpent",
    "TotalPurchases",
    "AvgSpendPerPurchase",
    "WebPurchaseRatio",
    "StorePurchaseRatio",
    "CatalogPurchaseRatio",
    "DealsPurchaseRatio",
    "TotalAcceptedCmp",
    "AnyAcceptedCmp",
    "Education_Group",
    "Marital_Group",
    "Spending_Per_Child",
    "Purchases_Per_Child",
    "Web_Visits_Per_Web_Purchase",
    "Feature_Engineering_Split",
    "Test_Source",
]

phase5_feature_description_df = pd.DataFrame(
    [
        {
            "feature": "Age",
            "type": "numeric",
            "description": "Customer age calculated from Year_Birth using train-based reference year. Outlier ages are preserved and flagged.",
        },
        {
            "feature": "Age_Log1p",
            "type": "numeric",
            "description": "Signed log1p transform of Age, useful when using outlier-aware compressed numeric signals.",
        },
        {
            "feature": "Customer_Tenure_Days",
            "type": "numeric",
            "description": "Number of days from customer enrollment date to train-based reference date. Negative/extreme values are preserved and flagged.",
        },
        {
            "feature": "Customer_Tenure_Days_Log1p",
            "type": "numeric",
            "description": "Signed log1p transform of Customer_Tenure_Days.",
        },
        {
            "feature": "Income_Capped",
            "type": "numeric",
            "description": "Backward-compatible alias for Income. Values are preserved; no capping is applied in Phase 5.",
        },
        {
            "feature": "Income_Log1p",
            "type": "numeric",
            "description": "Signed log1p transform of preserved Income so outliers remain learnable but less numerically dominant.",
        },
        {
            "feature": "TotalSpent",
            "type": "numeric",
            "description": "Total amount spent across all product categories.",
        },
        {
            "feature": "TotalPurchases",
            "type": "numeric",
            "description": "Total purchases across deal, web, catalog, and store channels.",
        },
        {
            "feature": "Children",
            "type": "numeric",
            "description": "Kidhome plus Teenhome.",
        },
        {
            "feature": "Family_Size",
            "type": "numeric",
            "description": "Customer plus partner indicator plus children.",
        },
        {
            "feature": "AvgSpendPerPurchase",
            "type": "numeric",
            "description": "TotalSpent divided by TotalPurchases.",
        },
        {
            "feature": "WebPurchaseRatio",
            "type": "numeric",
            "description": "NumWebPurchases divided by TotalPurchases.",
        },
        {
            "feature": "TotalAcceptedCmp",
            "type": "numeric",
            "description": "Total number of accepted historical campaigns.",
        },
        {
            "feature": "Education_Group",
            "type": "categorical",
            "description": "Grouped education level.",
        },
        {
            "feature": "Marital_Group",
            "type": "categorical",
            "description": "Grouped marital status.",
        },
    ]
)

phase5_split_feature_summary_rows = []

for split_name, split_df in [
    ("Train", train_fe),
    ("Validation", val_fe),
    ("Test", test_fe),
]:
    phase5_split_feature_summary_rows.append(
        {
            "split": split_name,
            "rows": len(split_df),
            "age_missing": int(split_df["Age"].isna().sum()),
            "income_missing": int(split_df["Income"].isna().sum()),
            "income_outliers": int(split_df["Income_Outlier"].sum()),
            "age_outliers": int(split_df["Age_Outlier"].sum()),
            "negative_tenure_count": int(split_df["Customer_Tenure_Negative"].sum()),
            "mean_age": round(float(split_df["Age"].mean()), 4),
            "mean_income": round(float(split_df["Income"].mean()), 4),
            "mean_total_spent": round(float(split_df["TotalSpent"].mean()), 4),
            "mean_total_purchases": round(float(split_df["TotalPurchases"].mean()), 4),
            "parent_rate_percent": round(float(split_df["Is_Parent"].mean() * 100), 2),
            "campaign_response_rate_percent": round(float(split_df["Response"].mean() * 100), 2),
        }
    )

phase5_split_feature_summary_df = pd.DataFrame(phase5_split_feature_summary_rows)

phase5_key_missing_rows = []

phase5_key_features_for_missing = [
    "Age",
    "Age_Log1p",
    "Income",
    "Income_Log1p",
    "Income_Capped",
    "Customer_Tenure_Days",
    "Customer_Tenure_Days_Log1p",
    "TotalSpent",
    "TotalPurchases",
    "AvgSpendPerPurchase",
    "WebPurchaseRatio",
    "Children",
    "Family_Size",
    "TotalAcceptedCmp",
    "Education_Group",
    "Marital_Group",
]

for split_name, split_df in [
    ("Train", train_fe),
    ("Validation", val_fe),
    ("Test", test_fe),
]:
    for col in phase5_key_features_for_missing:
        phase5_key_missing_rows.append(
            {
                "split": split_name,
                "feature": col,
                "missing_count": int(split_df[col].isna().sum()),
                "missing_percent": round(float(split_df[col].isna().mean() * 100), 2),
            }
        )

phase5_missing_after_fe_df = pd.DataFrame(phase5_key_missing_rows)

phase5_train_sample_df = train_fe[
    [
        "ID",
        "Split",
        "Year_Birth",
        "Age",
        "Age_Log1p",
        "Income",
        "Income_Log1p",
        "Income_Outlier",
        "Dt_Customer",
        "Customer_Tenure_Days",
        "Customer_Tenure_Days_Log1p",
        "Children",
        "Family_Size",
        "TotalSpent",
        "TotalPurchases",
        "AvgSpendPerPurchase",
        "WebPurchaseRatio",
        "TotalAcceptedCmp",
        "Education_Group",
        "Marital_Group",
        "Response",
    ]
].head(10).copy()

phase5_quality_check_df = pd.DataFrame(
    [
        {
            "check": "Phase 4 completed before Phase 5",
            "value": bool(PHASE_4_COMPLETE),
            "critical": True,
        },
        {
            "check": "Feature engineer fitted on train only",
            "value": bool(phase5_feature_engineer.fitted_),
            "critical": True,
        },
        {
            "check": "Train row count preserved",
            "value": bool(len(train_fe) == len(train_raw)),
            "critical": True,
        },
        {
            "check": "Validation row count preserved",
            "value": bool(len(val_fe) == len(val_raw)),
            "critical": True,
        },
        {
            "check": "Test row count preserved",
            "value": bool(len(test_fe) == len(test_raw)),
            "critical": True,
        },
        {
            "check": "Full engineered data covers all splits",
            "value": bool(len(full_fe) == len(train_raw) + len(val_raw) + len(test_raw)),
            "critical": True,
        },
        {
            "check": "All engineered features exist in train",
            "value": bool(all(col in train_fe.columns for col in phase5_engineered_features)),
            "critical": True,
        },
        {
            "check": "All engineered features exist in validation",
            "value": bool(all(col in val_fe.columns for col in phase5_engineered_features)),
            "critical": True,
        },
        {
            "check": "All engineered features exist in test",
            "value": bool(all(col in test_fe.columns for col in phase5_engineered_features)),
            "critical": True,
        },
        {
            "check": "Tenure is preserved and negative values are flagged",
            "value": bool(
                "Customer_Tenure_Negative" in train_fe.columns
                and "Customer_Tenure_Negative" in val_fe.columns
                and "Customer_Tenure_Negative" in test_fe.columns
                and "Customer_Tenure_Days_Log1p" in train_fe.columns
            ),
            "critical": True,
        },
        {
            "check": "TotalSpent is non-negative in all splits",
            "value": bool(
                train_fe["TotalSpent"].dropna().ge(0).all()
                and val_fe["TotalSpent"].dropna().ge(0).all()
                and test_fe["TotalSpent"].dropna().ge(0).all()
            ),
            "critical": True,
        },
        {
            "check": "TotalPurchases is non-negative in all splits",
            "value": bool(
                train_fe["TotalPurchases"].dropna().ge(0).all()
                and val_fe["TotalPurchases"].dropna().ge(0).all()
                and test_fe["TotalPurchases"].dropna().ge(0).all()
            ),
            "critical": True,
        },
        {
            "check": "Income outlier flag thresholds are train-derived and reused",
            "value": bool(
                phase5_feature_engineer.income_lower_ is not None
                and phase5_feature_engineer.income_upper_ is not None
            ),
            "critical": True,
        },
    ]
)

phase5_critical_ok = bool(
    phase5_quality_check_df.loc[
        phase5_quality_check_df["critical"],
        "value",
    ].all()
)

phase5_failed_quality_check_df = phase5_quality_check_df[
    phase5_quality_check_df["value"] == False
].copy()

assert phase5_critical_ok, "Phase 5 critical quality checks failed. Inspect phase5_failed_quality_check_df."


if len(phase5_failed_quality_check_df) > 0:
    display_styled_table(phase5_failed_quality_check_df, caption="Phase 5 — Failed Quality Checks")

class Phase5OutputVisualizer:
    """Render Phase 5 outputs in processing-first, feature-engineering-second order."""

    def __init__(self, raw_df, engineered_df, feature_engineer, style, figure_saver):
        self.raw_df = raw_df
        self.engineered_df = engineered_df
        self.feature_engineer = feature_engineer
        self.style = style
        self.figure_saver = figure_saver

    @staticmethod
    def _safe_numeric(series):
        return pd.to_numeric(series, errors="coerce")

    @staticmethod
    def _parse_customer_date(series):
        return pd.to_datetime(series, errors="coerce", dayfirst=True)

    @staticmethod
    def _clean_label(label):
        return str(label).replace("_", " ")

    def _plot_hist(self, ax, values, title, xlabel, color, bins=35, vlines=None):
        clean_values = pd.Series(values).dropna()

        ax.hist(
            clean_values,
            bins=bins,
            color=color,
            alpha=0.82,
            edgecolor="white",
        )

        if vlines:
            for value, label, line_color in vlines:
                if pd.notna(value):
                    ax.axvline(
                        value,
                        color=line_color,
                        linestyle="--",
                        linewidth=2,
                        label=label,
                    )

        ax.set_title(title, fontweight="bold")
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Customers")
        ax.grid(axis="y", alpha=0.25)

        missing_count = int(pd.Series(values).isna().sum())
        ax.text(
            0.98,
            0.92,
            f"valid={len(clean_values):,}\nmissing={missing_count:,}",
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=9,
            bbox={
                "boxstyle": "round,pad=0.35",
                "facecolor": "white",
                "edgecolor": self.style["border"],
                "alpha": 0.9,
            },
        )

        if vlines:
            ax.legend(loc="upper left")

    def _plot_bar(self, ax, counts, title, color):
        counts = counts.sort_values(ascending=False)

        ax.bar(
            counts.index.astype(str),
            counts.values,
            color=color,
            alpha=0.86,
        )

        ax.set_title(title, fontweight="bold")
        ax.set_xlabel("")
        ax.set_ylabel("Customers")
        ax.grid(axis="y", alpha=0.25)

        for idx, value in enumerate(counts.values):
            ax.text(
                idx,
                value,
                f"{int(value):,}",
                ha="center",
                va="bottom",
                fontsize=9,
            )

        plt.setp(ax.get_xticklabels(), rotation=25, ha="right")

    def plot_numeric_before_after_cleaning(self):
        raw_age = (
            self.feature_engineer.reference_year_
            - self._safe_numeric(self.raw_df["Year_Birth"])
        )
        processed_age = self._safe_numeric(self.engineered_df["Age"])

        raw_income = self._safe_numeric(self.raw_df["Income"])
        processed_income = self._safe_numeric(self.engineered_df["Income"])

        raw_tenure = (
            self.feature_engineer.reference_date_
            - self._parse_customer_date(self.raw_df["Dt_Customer"])
        ).dt.days
        processed_tenure = self._safe_numeric(self.engineered_df["Customer_Tenure_Days"])

        fig, axes = plt.subplots(3, 2, figsize=(16, 15))

        self._plot_hist(
            axes[0, 0],
            raw_age,
            "Before Clean — Raw Age From Year_Birth",
            "Raw age",
            self.style["blue"],
            bins=35,
            vlines=[
                (self.feature_engineer.age_min_, "min flag age", self.style["red"]),
                (self.feature_engineer.age_max_, "max flag age", self.style["red"]),
            ],
        )
        self._plot_hist(
            axes[0, 1],
            processed_age,
            "After Processing — Age Preserved + Flagged",
            "Age preserved, no filtering",
            self.style["green"],
            bins=35,
            vlines=[
                (self.feature_engineer.age_min_, "flag threshold", self.style["red"]),
                (self.feature_engineer.age_max_, "flag threshold", self.style["red"]),
            ],
        )

        self._plot_hist(
            axes[1, 0],
            raw_income,
            "Before Clean — Raw Income",
            "Raw income",
            self.style["purple"],
            bins=45,
            vlines=[
                (self.feature_engineer.income_upper_, "train upper outlier flag", self.style["red"]),
            ],
        )
        self._plot_hist(
            axes[1, 1],
            processed_income,
            "After Processing — Income Preserved + Flagged",
            "Income preserved, no capping",
            self.style["green"],
            bins=45,
            vlines=[
                (self.feature_engineer.income_upper_, "train upper outlier flag", self.style["red"]),
            ],
        )

        self._plot_hist(
            axes[2, 0],
            raw_tenure,
            "Before Clean — Raw Customer Tenure",
            "Raw tenure days",
            self.style["yellow"],
            bins=35,
            vlines=[
                (0, "negative tenure flag boundary", self.style["red"]),
            ],
        )
        self._plot_hist(
            axes[2, 1],
            processed_tenure,
            "After Processing — Tenure Preserved + Flagged",
            "Tenure days preserved, no clipping",
            self.style["blue"],
            bins=35,
            vlines=[
                (0, "negative tenure flag boundary", self.style["red"]),
            ],
        )

        plt.suptitle(
            "Phase 5 Data Processing — Preserve Outliers + Add Learnable Signals",
            fontsize=15,
            fontweight="bold",
            y=1.01,
        )
        plt.tight_layout()
        self.figure_saver("phase5_before_after_cleaning_numeric_distributions.png")
        plt.show()

    def plot_categorical_before_after_engineering(self):
        fig, axes = plt.subplots(2, 2, figsize=(16, 11))

        education_before = self.raw_df["Education"].fillna("Missing").astype(str).value_counts()
        education_after = self.engineered_df["Education_Group"].fillna("Missing").astype(str).value_counts()
        marital_before = self.raw_df["Marital_Status"].fillna("Missing").astype(str).value_counts()
        marital_after = self.engineered_df["Marital_Group"].fillna("Missing").astype(str).value_counts()

        self._plot_bar(
            axes[0, 0],
            education_before,
            "Before Feature Engineering — Raw Education",
            self.style["blue"],
        )
        self._plot_bar(
            axes[0, 1],
            education_after,
            "After Feature Engineering — Education_Group",
            self.style["green"],
        )
        self._plot_bar(
            axes[1, 0],
            marital_before,
            "Before Feature Engineering — Raw Marital_Status",
            self.style["purple"],
        )
        self._plot_bar(
            axes[1, 1],
            marital_after,
            "After Feature Engineering — Marital_Group",
            self.style["yellow"],
        )

        plt.suptitle(
            "Phase 5 Feature Engineering — Raw Categories vs Grouped Features",
            fontsize=15,
            fontweight="bold",
            y=1.01,
        )
        plt.tight_layout()
        self.figure_saver("phase5_before_after_categorical_grouping.png")
        plt.show()


phase5_output_visualizer = Phase5OutputVisualizer(
    raw_df=train_raw,
    engineered_df=train_fe,
    feature_engineer=phase5_feature_engineer,
    style=STYLE,
    figure_saver=save_current_figure,
)

phase5_output_visualizer.plot_numeric_before_after_cleaning()
# The raw-vs-grouped category comparison is not used for feature selection,
# so we hide it to keep Phase 5 output focused on selection-relevant diagnostics.
# phase5_output_visualizer.plot_categorical_before_after_engineering()

# The engineered feature dictionary is intentionally hidden here so Phase 5 does
# not surface the full 12-feature list as the main model selection artifact.
# display_styled_table(phase5_feature_description_df, caption="Phase 5 — Engineered Feature Dictionary")
display_styled_table(phase5_cleaning_rules_df, caption="Phase 5 — Cleaning Rules Applied To All Splits")
display_styled_table(phase5_missing_after_fe_df, caption="Phase 5 — Missing Value Statistics")
display_styled_table(phase5_train_sample_df, caption="Phase 5 — Training Sample After Using log1p")

import phase_log
phase5_log_md, phase5_log_json = phase_log.write_phase_log(
    phase_id="phase_05",
    hypothesis=(
        "MarketingFeatureEngineer sẽ làm sạch + tạo 30+ feature mới theo hướng outlier-aware. "
        "Income/Age/Tenure outliers được giữ nguyên để model có thể học, đồng thời được "
        "đánh dấu bằng cờ outlier và bổ sung biến signed log1p để giảm ảnh hưởng numeric cực trị. "
        "Education/Marital sẽ "
        "được gom nhóm (5 → 3 nhãn cho Education, 8 → 4 nhãn cho Marital). Sau khi "
        "engineering, 3 split phải có row count không đổi (chỉ transform)."
    ),
    configuration={
        "engineer_class": "MarketingFeatureEngineer",
        "fit_scope": "Train only (transformation rules fitted on train, applied to all)",
        "outlier_strategy": "Preserve + flag + signed log1p transform; không drop, không cap, không filter outlier tại Phase 5",
        "cleaning_rules": {
            "income_outlier_flag": "Income_Outlier (boolean) — chỉ đánh dấu, không cap",
            "income_log_transform": "Income_Log1p = sign(x) * log1p(abs(x))",
            "age_outlier_flag": "Age_Outlier (boolean) — ngoài 18–100 chỉ bị flag, không thành NaN",
            "age_log_transform": "Age_Log1p = sign(x) * log1p(abs(x))",
            "tenure_negative_handling": "Preserve signed tenure + Customer_Tenure_Negative flag",
            "tenure_log_transform": "Customer_Tenure_Days_Log1p = sign(x) * log1p(abs(x))",
            "dt_customer_format": "%d/%m/%Y (dayfirst=True)",
        },
        "engineered_features_count": len(phase5_engineered_features),
        "engineered_feature_examples": [
            "Age, Age_Log1p, Customer_Tenure_Days, Customer_Tenure_Days_Log1p, TotalSpent, Family_Size, Children, Is_Parent",
            "Income, Income_Outlier, Income_Log1p",
            "WebPurchaseRatio, StorePurchaseRatio, CatalogPurchaseRatio, DealsPurchaseRatio",
            "TotalAcceptedCmp, AnyAcceptedCmp, Education_Group, Marital_Group",
        ],
    },
    data_setup={
        "input_rows": {
            "train": len(train_fe),
            "validation": len(val_fe),
            "test": len(test_fe),
            "full": len(full_fe),
        },
        "row_count_preserved": {
            "train": len(train_fe) == len(train_raw),
            "validation": len(val_fe) == len(val_raw),
            "test": len(test_fe) == len(test_raw),
        },
        "all_engineered_features_in_train": bool(all(col in train_fe.columns for col in phase5_engineered_features)),
    },
    result={
        "cleaning_rules": [
            f"reference_date = {phase5_feature_engineer.reference_date_.date()}",
            f"reference_year = {phase5_feature_engineer.reference_year_}",
            f"age_flag_range = [{phase5_feature_engineer.age_min_}, {phase5_feature_engineer.age_max_}]",
            f"income_lower_outlier_threshold = {round(float(phase5_feature_engineer.income_lower_), 4)}",
            f"income_upper_outlier_threshold = {round(float(phase5_feature_engineer.income_upper_), 4)}",
            "outliers_preserved = True",
            "log1p_features_added = Income_Log1p, Age_Log1p, Customer_Tenure_Days_Log1p",
        ],
        "missing_stats_after_fe": {
            "train_age_missing": int(train_fe["Age"].isna().sum()),
            "val_age_missing": int(val_fe["Age"].isna().sum()),
            "test_age_missing": int(test_fe["Age"].isna().sum()),
            "train_income_missing_after_preserve": int(train_fe["Income"].isna().sum()),
            "val_income_missing_after_preserve": int(val_fe["Income"].isna().sum()),
            "test_income_missing_after_preserve": int(test_fe["Income"].isna().sum()),
        },
        "mean_by_split": {
            "train_mean_age": round(float(train_fe["Age"].mean()), 4),
            "train_mean_income": round(float(train_fe["Income"].mean()), 4),
            "train_mean_total_spent": round(float(train_fe["TotalSpent"].mean()), 4),
        },
        "critical_quality_ok": bool(phase5_critical_ok),
    },
    conclusion=(
        "Tất cả cleaning rules đã fit trên TRAIN, sau đó apply đồng nhất cho train/val/test. "
        f"IQR cận trên Income = {round(float(phase5_feature_engineer.income_upper_), 4)} chỉ dùng để flag outlier, không clip. "
        f"Age ngoài 18–100 cũng được giữ lại và gắn cờ Age_Outlier, không chuyển thành NaN. "
        "Engineered features (TotalSpent, TotalPurchases, Family_Size, ratios, log1p signals…) tạo sẵn "
        "để Phase 11 chọn bộ feature cho clustering."
    ),
    insights=[
        f"Income outlier threshold = {round(float(phase5_feature_engineer.income_upper_), 0):,.0f} (computed từ train Q3 + 1.5×IQR, dùng để flag-only).",
        f"Age được tính dựa trên reference_year = {phase5_feature_engineer.reference_year_} (năm max(Dt_Customer_Parsed) trong train).",
        "Outlier không bị xóa/cap: model vẫn nhìn thấy giá trị cực trị qua feature gốc và có thêm cờ outlier.",
        "Signed log1p giúp nén thang đo của giá trị rất lớn nhưng vẫn giữ thứ tự và hướng của outlier.",
        "Marital_Status gom từ 8 → 4 nhóm: Single / Partner / Previously_Married / Other.",
        "Education gom từ 5 → 4 nhóm: Basic / Undergraduate / Postgraduate / Other.",
        "Những ratio (Web/Store/Catalog/Deals purchase ratio) giúp relative comparison giữa các nhóm khách hàng.",
    ],
)


PHASE_5_COMPLETE = True
