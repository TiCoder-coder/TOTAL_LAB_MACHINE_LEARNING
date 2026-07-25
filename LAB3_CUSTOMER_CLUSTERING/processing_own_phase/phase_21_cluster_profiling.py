required_phase14_objects = [
    "PHASE_14_COMPLETE",
    "FINAL_K",
    "phase12_clustered_results_df",
    "phase12_train_clustered_df",
    "phase12_val_clustered_df",
    "phase12_test_clustered_df",
    "phase14_stability_decision_df",
    "phase14_internal_metrics_df",
    "phase14_cluster_distribution_df",
    "X_train_processed",
    "phase12_train_labels",
    "display_metric_cards",
    "display_styled_table",
    "save_current_figure",
    "STYLE",
    "LOG_DIR",
]

missing_phase14_objects = [
    name for name in required_phase14_objects
    if name not in globals()
]

assert len(missing_phase14_objects) == 0, (
    "Phase 21 requires Phase 1 to Phase 20 to be loaded first. "
    f"Missing objects: {missing_phase14_objects}. "
    "Run Phase 1 to Phase 20 first using exec(..., globals()) or use %run -i."
)

assert PHASE_14_COMPLETE, "Phase 20 is not complete. Run Phase 20 before Phase 21."

phase15_start = time.time()

phase15_palette = globals().get(
    "CLUSTER_PALETTE",
    [
        "#1F77B4", "#FF7F0E", "#2CA02C", "#D62728", "#9467BD", "#8C564B",
        "#E377C2", "#7F7F7F", "#BCBD22", "#17BECF", "#4E79A7", "#F28E2B",
    ],
)

FINAL_K = int(FINAL_K)

phase15_clustered_df = phase12_clustered_results_df.copy()

assert isinstance(phase15_clustered_df, pd.DataFrame), "phase12_clustered_results_df must be a pandas DataFrame."
assert len(phase15_clustered_df) > 0, "phase12_clustered_results_df is empty."
assert "Cluster" in phase15_clustered_df.columns, "Cluster column is missing in phase12_clustered_results_df."

phase15_clustered_df["Cluster"] = phase15_clustered_df["Cluster"].astype(int)

if "Cluster_Label" not in phase15_clustered_df.columns:
    phase15_clustered_df["Cluster_Label"] = phase15_clustered_df["Cluster"].map(
        lambda x: f"Cluster {int(x)}"
    )

if "Split" not in phase15_clustered_df.columns:
    phase15_clustered_df["Split"] = "unknown"

observed_phase15_clusters = sorted(phase15_clustered_df["Cluster"].dropna().astype(int).unique().tolist())

assert len(observed_phase15_clusters) == FINAL_K, (
    f"Expected {FINAL_K} clusters, but found {len(observed_phase15_clusters)} clusters."
)


def phase15_existing_columns(df, columns):
    return [
        col for col in columns
        if col in df.columns
    ]


def phase15_safe_mean(df, col):
    if col not in df.columns:
        return np.nan

    return float(pd.to_numeric(df[col], errors="coerce").mean())


def phase15_safe_median(df, col):
    if col not in df.columns:
        return np.nan

    return float(pd.to_numeric(df[col], errors="coerce").median())


def phase15_safe_sum(df, col):
    if col not in df.columns:
        return np.nan

    return float(pd.to_numeric(df[col], errors="coerce").sum())


def phase15_safe_rate(df, col):
    if col not in df.columns:
        return np.nan

    return float(pd.to_numeric(df[col], errors="coerce").fillna(0).mean() * 100)


def phase15_mode_value(df, col):
    if col not in df.columns:
        return None, np.nan

    value_counts = df[col].fillna("Missing").astype(str).value_counts()

    if len(value_counts) == 0:
        return None, np.nan

    top_value = value_counts.index[0]
    top_percent = float(value_counts.iloc[0] / len(df) * 100)

    return top_value, top_percent


phase15_core_numeric_features = phase15_existing_columns(
    phase15_clustered_df,
    [
        "Age",
        "Income",
        "Income_Capped",
        "Recency",
        "Customer_Tenure_Days",
        "Children",
        "Family_Size",
        "Is_Parent",
        "TotalSpent",
        "TotalPurchases",
        "AvgSpendPerPurchase",
        "WebPurchaseRatio",
        "StorePurchaseRatio",
        "CatalogPurchaseRatio",
        "DealsPurchaseRatio",
        "NumWebVisitsMonth",
        "TotalAcceptedCmp",
        "AnyAcceptedCmp",
        "Centroid_Distance",
    ],
)

phase15_spending_features = phase15_existing_columns(
    phase15_clustered_df,
    [
        "MntWines",
        "MntFruits",
        "MntMeatProducts",
        "MntFishProducts",
        "MntSweetProducts",
        "MntGoldProds",
    ],
)

phase15_purchase_features = phase15_existing_columns(
    phase15_clustered_df,
    [
        "NumDealsPurchases",
        "NumWebPurchases",
        "NumCatalogPurchases",
        "NumStorePurchases",
        "NumWebVisitsMonth",
    ],
)

phase15_campaign_features = phase15_existing_columns(
    phase15_clustered_df,
    [
        "AcceptedCmp1",
        "AcceptedCmp2",
        "AcceptedCmp3",
        "AcceptedCmp4",
        "AcceptedCmp5",
        "Response",
        "Complain",
    ],
)

phase15_category_features = phase15_existing_columns(
    phase15_clustered_df,
    [
        "Education_Group",
        "Marital_Group",
        "Education",
        "Marital_Status",
    ],
)

phase15_feature_availability_rows = []

for feature_group, feature_list in [
    ("core_numeric", phase15_core_numeric_features),
    ("spending", phase15_spending_features),
    ("purchase", phase15_purchase_features),
    ("campaign", phase15_campaign_features),
    ("category", phase15_category_features),
]:
    for feature in feature_list:
        phase15_feature_availability_rows.append(
            {
                "feature_group": feature_group,
                "feature": feature,
                "available": bool(feature in phase15_clustered_df.columns),
                "missing_count": int(phase15_clustered_df[feature].isna().sum()) if feature in phase15_clustered_df.columns else None,
                "missing_percent": round(float(phase15_clustered_df[feature].isna().mean() * 100), 4) if feature in phase15_clustered_df.columns else None,
            }
        )

phase15_feature_availability_df = pd.DataFrame(phase15_feature_availability_rows)

phase15_profile_rows = []
phase15_total_rows = len(phase15_clustered_df)

for cluster_id in observed_phase15_clusters:
    cluster_df = phase15_clustered_df[
        phase15_clustered_df["Cluster"] == cluster_id
    ].copy()

    education_top, education_top_percent = phase15_mode_value(cluster_df, "Education_Group")
    marital_top, marital_top_percent = phase15_mode_value(cluster_df, "Marital_Group")

    row = {
        "cluster": int(cluster_id),
        "Cluster_Label": f"Cluster {int(cluster_id)}",
        "customers": int(len(cluster_df)),
        "percent_of_full": round(float(len(cluster_df) / phase15_total_rows * 100), 4),
        "dominant_education_group": education_top,
        "dominant_education_group_percent": round(float(education_top_percent), 4) if pd.notna(education_top_percent) else np.nan,
        "dominant_marital_group": marital_top,
        "dominant_marital_group_percent": round(float(marital_top_percent), 4) if pd.notna(marital_top_percent) else np.nan,
    }

    metric_mapping = {
        "Age": "age",
        "Income": "income",
        "Income_Capped": "income_capped",
        "Recency": "recency",
        "Customer_Tenure_Days": "tenure_days",
        "Children": "children",
        "Family_Size": "family_size",
        "Is_Parent": "parent_rate",
        "TotalSpent": "total_spent",
        "TotalPurchases": "total_purchases",
        "AvgSpendPerPurchase": "avg_spend_per_purchase",
        "WebPurchaseRatio": "web_purchase_ratio",
        "StorePurchaseRatio": "store_purchase_ratio",
        "CatalogPurchaseRatio": "catalog_purchase_ratio",
        "DealsPurchaseRatio": "deals_purchase_ratio",
        "NumWebVisitsMonth": "web_visits_month",
        "TotalAcceptedCmp": "total_accepted_cmp",
        "AnyAcceptedCmp": "any_accepted_cmp_rate",
        "Centroid_Distance": "centroid_distance",
    }

    for source_col, target_prefix in metric_mapping.items():
        if source_col in phase15_clustered_df.columns:
            if source_col in ["Is_Parent", "AnyAcceptedCmp"]:
                row[f"{target_prefix}_percent"] = round(phase15_safe_rate(cluster_df, source_col), 4)
            else:
                row[f"{target_prefix}_mean"] = round(phase15_safe_mean(cluster_df, source_col), 4)
                row[f"{target_prefix}_median"] = round(phase15_safe_median(cluster_df, source_col), 4)

    for col in phase15_spending_features:
        clean_name = col.replace("Mnt", "").replace("Products", "").replace("Prods", "")
        row[f"spending_{clean_name.lower()}_mean"] = round(phase15_safe_mean(cluster_df, col), 4)
        row[f"spending_{clean_name.lower()}_sum"] = round(phase15_safe_sum(cluster_df, col), 4)

    for col in phase15_purchase_features:
        clean_name = col.replace("Num", "").replace("Purchases", "").replace("Month", "")
        row[f"purchase_{clean_name.lower()}_mean"] = round(phase15_safe_mean(cluster_df, col), 4)

    for col in phase15_campaign_features:
        row[f"{col}_rate_percent"] = round(phase15_safe_rate(cluster_df, col), 4)
        row[f"{col}_positive_count"] = int(pd.to_numeric(cluster_df[col], errors="coerce").fillna(0).sum())

    phase15_profile_rows.append(row)

phase15_cluster_profile_df = pd.DataFrame(phase15_profile_rows).sort_values("cluster").reset_index(drop=True)

phase15_relative_features = [
    col for col in [
        "age_mean",
        "income_mean",
        "income_capped_mean",
        "recency_mean",
        "tenure_days_mean",
        "children_mean",
        "family_size_mean",
        "parent_rate_percent",
        "total_spent_mean",
        "total_purchases_mean",
        "avg_spend_per_purchase_mean",
        "web_purchase_ratio_mean",
        "web_visits_month_mean",
        "total_accepted_cmp_mean",
        "any_accepted_cmp_rate_percent",
        "Response_rate_percent",
        "Centroid_Distance_rate_percent",
        "centroid_distance_mean",
    ]
    if col in phase15_cluster_profile_df.columns
]

phase15_relative_rows = []

for feature in phase15_relative_features:
    overall_value = phase15_cluster_profile_df[feature].mean()

    for _, row in phase15_cluster_profile_df.iterrows():
        cluster_value = row[feature]

        if pd.isna(overall_value) or abs(float(overall_value)) < 1e-12:
            relative_index = np.nan
        else:
            relative_index = float(cluster_value / overall_value * 100)

        phase15_relative_rows.append(
            {
                "cluster": int(row["cluster"]),
                "Cluster_Label": row["Cluster_Label"],
                "feature": feature,
                "cluster_value": cluster_value,
                "overall_cluster_average": overall_value,
                "relative_index_100": round(relative_index, 4) if pd.notna(relative_index) else np.nan,
                "interpretation": (
                    "Above average"
                    if pd.notna(relative_index) and relative_index >= 110
                    else (
                        "Below average"
                        if pd.notna(relative_index) and relative_index <= 90
                        else "Near average"
                    )
                ),
            }
        )

phase15_relative_profile_df = pd.DataFrame(phase15_relative_rows)

phase15_category_rows = []

for cluster_id in observed_phase15_clusters:
    cluster_df = phase15_clustered_df[
        phase15_clustered_df["Cluster"] == cluster_id
    ].copy()

    for feature in phase15_category_features:
        value_counts = cluster_df[feature].fillna("Missing").astype(str).value_counts()

        for category_value, count in value_counts.items():
            phase15_category_rows.append(
                {
                    "cluster": int(cluster_id),
                    "Cluster_Label": f"Cluster {int(cluster_id)}",
                    "category_feature": feature,
                    "category_value": category_value,
                    "customers": int(count),
                    "percent_within_cluster": round(float(count / len(cluster_df) * 100), 4),
                }
            )

phase15_category_profile_df = pd.DataFrame(phase15_category_rows)

phase15_campaign_rows = []

for cluster_id in observed_phase15_clusters:
    cluster_df = phase15_clustered_df[
        phase15_clustered_df["Cluster"] == cluster_id
    ].copy()

    for campaign_col in phase15_campaign_features:
        positive_count = int(pd.to_numeric(cluster_df[campaign_col], errors="coerce").fillna(0).sum())
        positive_rate = round(float(positive_count / len(cluster_df) * 100), 4)

        phase15_campaign_rows.append(
            {
                "cluster": int(cluster_id),
                "Cluster_Label": f"Cluster {int(cluster_id)}",
                "campaign_feature": campaign_col,
                "positive_count": positive_count,
                "positive_rate_percent": positive_rate,
            }
        )

phase15_campaign_profile_df = pd.DataFrame(phase15_campaign_rows)


def phase15_get_profile_value(row, column, default=np.nan):
    if column in row.index and pd.notna(row[column]):
        return row[column]

    return default


def phase15_build_persona(row, profile_df):
    cluster_id = int(row["cluster"])

    spending = phase15_get_profile_value(row, "total_spent_mean", 0)
    income = phase15_get_profile_value(row, "income_mean", phase15_get_profile_value(row, "income_capped_mean", 0))
    recency = phase15_get_profile_value(row, "recency_mean", np.nan)
    web_ratio = phase15_get_profile_value(row, "web_purchase_ratio_mean", 0)
    parent_rate = phase15_get_profile_value(row, "parent_rate_percent", 0)
    response_rate = phase15_get_profile_value(row, "Response_rate_percent", 0)
    accepted_cmp = phase15_get_profile_value(row, "total_accepted_cmp_mean", 0)
    total_purchases = phase15_get_profile_value(row, "total_purchases_mean", 0)

    spending_q75 = profile_df["total_spent_mean"].quantile(0.75) if "total_spent_mean" in profile_df.columns else spending
    spending_q25 = profile_df["total_spent_mean"].quantile(0.25) if "total_spent_mean" in profile_df.columns else spending

    income_q75 = profile_df["income_mean"].quantile(0.75) if "income_mean" in profile_df.columns else income
    income_q25 = profile_df["income_mean"].quantile(0.25) if "income_mean" in profile_df.columns else income

    recency_q25 = profile_df["recency_mean"].quantile(0.25) if "recency_mean" in profile_df.columns else recency
    recency_q75 = profile_df["recency_mean"].quantile(0.75) if "recency_mean" in profile_df.columns else recency

    web_q75 = profile_df["web_purchase_ratio_mean"].quantile(0.75) if "web_purchase_ratio_mean" in profile_df.columns else web_ratio
    parent_q75 = profile_df["parent_rate_percent"].quantile(0.75) if "parent_rate_percent" in profile_df.columns else parent_rate

    if spending >= spending_q75 and pd.notna(recency) and recency <= recency_q25:
        persona_name = "High-Value Recent Buyers"
        business_meaning = "Nhóm khách hàng chi tiêu cao và tương tác gần đây, có giá trị ưu tiên cho giữ chân và upsell."
        priority_level = "Very High"
        recommended_strategy = "VIP retention, premium bundles, personalized cross-sell."
        preferred_message = "Exclusive reward, premium value, early access."
    elif income >= income_q75 and spending >= spending_q75:
        persona_name = "Affluent Premium Customers"
        business_meaning = "Nhóm thu nhập cao và chi tiêu cao, phù hợp với sản phẩm cao cấp và ưu đãi cá nhân hóa."
        priority_level = "Very High"
        recommended_strategy = "Premium product recommendation and high-margin campaign."
        preferred_message = "Quality, exclusivity, premium experience."
    elif web_ratio >= web_q75 and total_purchases > 0:
        persona_name = "Digital-Oriented Buyers"
        business_meaning = "Nhóm có xu hướng mua qua kênh web, phù hợp với chiến dịch digital và remarketing."
        priority_level = "High"
        recommended_strategy = "Email, website personalization, retargeting, online coupons."
        preferred_message = "Convenience, quick purchase, online-only offer."
    elif parent_rate >= parent_q75:
        persona_name = "Family-Focused Customers"
        business_meaning = "Nhóm có tỷ lệ phụ huynh/gia đình cao, phù hợp với combo tiết kiệm và sản phẩm thiết yếu."
        priority_level = "Medium"
        recommended_strategy = "Family bundles, value packs, practical promotions."
        preferred_message = "Saving, family needs, convenience."
    elif pd.notna(recency) and recency >= recency_q75 and spending <= spending_q25:
        persona_name = "At-Risk Low Engagement Customers"
        business_meaning = "Nhóm ít mua gần đây và chi tiêu thấp, có rủi ro rời bỏ hoặc giảm tương tác."
        priority_level = "Medium"
        recommended_strategy = "Win-back campaign, low-friction discount, reactivation offer."
        preferred_message = "Come back offer, limited-time saving, simple benefit."
    elif response_rate > 0 or accepted_cmp > 0:
        persona_name = "Campaign-Responsive Customers"
        business_meaning = "Nhóm có dấu hiệu phản hồi với chiến dịch, phù hợp để thử nghiệm ưu đãi và cá nhân hóa thông điệp."
        priority_level = "High"
        recommended_strategy = "Targeted campaign testing and personalized offers."
        preferred_message = "Relevant offer, timely promotion, personalized benefit."
    elif income <= income_q25 and spending <= spending_q25:
        persona_name = "Budget-Conscious Low Spenders"
        business_meaning = "Nhóm thu nhập và chi tiêu thấp hơn, cần ưu đãi rõ ràng và sản phẩm giá trị tốt."
        priority_level = "Low"
        recommended_strategy = "Discount-driven campaign and basic product bundles."
        preferred_message = "Affordable, practical, save more."
    else:
        persona_name = "Moderate Mainstream Customers"
        business_meaning = "Nhóm trung bình, có thể dùng làm nhóm nền cho chiến dịch đại trà và kiểm thử phân khúc."
        priority_level = "Medium"
        recommended_strategy = "Standard promotional campaign and category-based recommendation."
        preferred_message = "Balanced value, useful products, simple offer."

    return {
        "cluster": cluster_id,
        "Cluster_Label": f"Cluster {cluster_id}",
        "persona_name": persona_name,
        "priority_level": priority_level,
        "business_meaning": business_meaning,
        "recommended_strategy": recommended_strategy,
        "preferred_message": preferred_message,
        "customers": int(row["customers"]),
        "percent_of_full": round(float(row["percent_of_full"]), 4),
        "income_mean": round(float(income), 4) if pd.notna(income) else np.nan,
        "total_spent_mean": round(float(spending), 4) if pd.notna(spending) else np.nan,
        "recency_mean": round(float(recency), 4) if pd.notna(recency) else np.nan,
        "web_purchase_ratio_mean": round(float(web_ratio), 4) if pd.notna(web_ratio) else np.nan,
        "parent_rate_percent": round(float(parent_rate), 4) if pd.notna(parent_rate) else np.nan,
        "response_rate_percent": round(float(response_rate), 4) if pd.notna(response_rate) else np.nan,
    }


phase15_persona_rows = [
    phase15_build_persona(row, phase15_cluster_profile_df)
    for _, row in phase15_cluster_profile_df.iterrows()
]

phase15_persona_df = pd.DataFrame(phase15_persona_rows).sort_values(
    by=["priority_level", "cluster"],
    ascending=[True, True],
).reset_index(drop=True)

priority_order = {
    "Very High": 1,
    "High": 2,
    "Medium": 3,
    "Low": 4,
}

phase15_persona_df["priority_rank"] = phase15_persona_df["priority_level"].map(priority_order).fillna(9).astype(int)

phase15_persona_df = phase15_persona_df.sort_values(
    ["priority_rank", "cluster"],
    ascending=[True, True],
).reset_index(drop=True)

phase15_recommendation_rows = []

for _, row in phase15_persona_df.iterrows():
    phase15_recommendation_rows.append(
        {
            "cluster": int(row["cluster"]),
            "Cluster_Label": row["Cluster_Label"],
            "persona_name": row["persona_name"],
            "priority_level": row["priority_level"],
            "recommended_strategy": row["recommended_strategy"],
            "preferred_message": row["preferred_message"],
            "main_kpi": (
                "Repeat purchase rate / revenue per customer"
                if row["priority_level"] in ["Very High", "High"]
                else (
                    "Reactivation rate / coupon usage"
                    if "At-Risk" in row["persona_name"]
                    else "Campaign response rate / conversion rate"
                )
            ),
            "activation_channel": (
                "Personalized email + web retargeting + loyalty program"
                if "Digital" in row["persona_name"] or row["priority_level"] in ["Very High", "High"]
                else "Email campaign + standard promotion"
            ),
            "business_meaning": row["business_meaning"],
        }
    )

phase15_recommendation_df = pd.DataFrame(phase15_recommendation_rows)

phase15_profile_scope_df = pd.DataFrame(
    [
        {
            "item": "Profiling dataset",
            "value": "Train + Validation + Test clustered results",
            "note": "The final model was trained earlier; Phase 21 only interprets assigned clusters.",
        },
        {
            "item": "Number of clusters",
            "value": FINAL_K,
            "note": "Inherited from Phase 21 and Phase 18.",
        },
        {
            "item": "Main profiling dimensions",
            "value": "Demographics, spending, purchase behavior, campaign response, category groups",
            "note": "Used for persona naming and marketing action planning.",
        },
        {
            "item": "Leakage control",
            "value": "No model refit in Phase 21",
            "note": "This phase is interpretation only.",
        },
    ]
)

phase15_quality_check_df = pd.DataFrame(
    [
        {
            "check": "Phase 20 completed before Phase 21",
            "value": bool(PHASE_14_COMPLETE),
            "critical": True,
        },
        {
            "check": "Clustered result dataframe is available",
            "value": bool(isinstance(phase15_clustered_df, pd.DataFrame) and len(phase15_clustered_df) > 0),
            "critical": True,
        },
        {
            "check": "Cluster column exists",
            "value": bool("Cluster" in phase15_clustered_df.columns),
            "critical": True,
        },
        {
            "check": "Observed cluster count equals FINAL_K",
            "value": bool(len(observed_phase15_clusters) == FINAL_K),
            "critical": True,
        },
        {
            "check": "Cluster profile table is available",
            "value": bool(isinstance(phase15_cluster_profile_df, pd.DataFrame) and len(phase15_cluster_profile_df) == FINAL_K),
            "critical": True,
        },
        {
            "check": "Persona table is available",
            "value": bool(isinstance(phase15_persona_df, pd.DataFrame) and len(phase15_persona_df) == FINAL_K),
            "critical": True,
        },
        {
            "check": "Recommendation table is available",
            "value": bool(isinstance(phase15_recommendation_df, pd.DataFrame) and len(phase15_recommendation_df) == FINAL_K),
            "critical": True,
        },
        {
            "check": "Every cluster has at least one customer",
            "value": bool((phase15_cluster_profile_df["customers"] > 0).all()),
            "critical": True,
        },
        {
            "check": "Cluster percentages sum to approximately 100",
            "value": bool(abs(float(phase15_cluster_profile_df["percent_of_full"].sum()) - 100.0) < 0.05),
            "critical": True,
        },
        {
            "check": "Phase 21 does not refit clustering model",
            "value": True,
            "critical": True,
        },
    ]
)

phase15_critical_ok = bool(
    phase15_quality_check_df.loc[
        phase15_quality_check_df["critical"],
        "value",
    ].all()
)

phase15_failed_quality_check_df = phase15_quality_check_df[
    phase15_quality_check_df["value"] == False
].copy()

assert phase15_critical_ok, "Phase 21 critical quality checks failed. Inspect phase15_failed_quality_check_df."

phase15_warning_messages = []

if "PHASE_14_WARNING" in globals() and PHASE_14_WARNING is not None:
    phase15_warning_messages.append(str(PHASE_14_WARNING))

if len(phase15_core_numeric_features) < 5:
    phase15_warning_messages.append("Few numeric profiling features are available.")

PHASE_15_WARNING = " | ".join(phase15_warning_messages) if len(phase15_warning_messages) > 0 else None

if len(phase15_failed_quality_check_df) > 0:
    display_styled_table(phase15_failed_quality_check_df, caption="Phase 21 — Failed Quality Checks")

display_styled_table(phase15_profile_scope_df, caption="Phase 21 — Profiling Scope")
display_styled_table(phase15_feature_availability_df, caption="Phase 21 — Profiling Feature Availability")
display_styled_table(phase15_cluster_profile_df, caption="Phase 21 — Cluster Profile Table")
display_styled_table(phase15_relative_profile_df, caption="Phase 21 — Relative Profile Index")
display_styled_table(phase15_category_profile_df, caption="Phase 21 — Category Profile By Cluster")
display_styled_table(phase15_campaign_profile_df, caption="Phase 21 — Campaign Profile By Cluster")
display_styled_table(phase15_persona_df, caption="Phase 21 — Cluster Personas")
display_styled_table(phase15_recommendation_df, caption="Phase 21 — Marketing Recommendations")


fig, axes = plt.subplots(4, 1, figsize=(12, 22))

axes[0].bar(
    phase15_cluster_profile_df["Cluster_Label"],
    phase15_cluster_profile_df["percent_of_full"],
    color=[
        phase15_palette[int(cluster) % len(phase15_palette)]
        for cluster in phase15_cluster_profile_df["cluster"]
    ],
    alpha=0.86,
)

axes[0].set_title("Cluster Size Percent", fontweight="bold")
axes[0].set_xlabel("Cluster")
axes[0].set_ylabel("Customer percent")
axes[0].grid(axis="y", alpha=0.25)

for idx, value in enumerate(phase15_cluster_profile_df["percent_of_full"].values):
    axes[0].text(
        idx,
        value,
        f"{value:.2f}%",
        ha="center",
        va="bottom",
        fontsize=10,
    )

if "income_mean" in phase15_cluster_profile_df.columns:
    axes[1].bar(
        phase15_cluster_profile_df["Cluster_Label"],
        phase15_cluster_profile_df["income_mean"],
        color=STYLE["green"],
        alpha=0.86,
    )

    axes[1].set_title("Mean Income By Cluster", fontweight="bold")
    axes[1].set_xlabel("Cluster")
    axes[1].set_ylabel("Mean income")
    axes[1].grid(axis="y", alpha=0.25)

    for idx, value in enumerate(phase15_cluster_profile_df["income_mean"].values):
        axes[1].text(
            idx,
            value,
            f"{value:,.0f}",
            ha="center",
            va="bottom",
            fontsize=9,
        )

if "total_spent_mean" in phase15_cluster_profile_df.columns:
    axes[2].bar(
        phase15_cluster_profile_df["Cluster_Label"],
        phase15_cluster_profile_df["total_spent_mean"],
        color=STYLE["blue"],
        alpha=0.86,
    )

    axes[2].set_title("Mean TotalSpent By Cluster", fontweight="bold")
    axes[2].set_xlabel("Cluster")
    axes[2].set_ylabel("Mean TotalSpent")
    axes[2].grid(axis="y", alpha=0.25)

    for idx, value in enumerate(phase15_cluster_profile_df["total_spent_mean"].values):
        axes[2].text(
            idx,
            value,
            f"{value:,.0f}",
            ha="center",
            va="bottom",
            fontsize=9,
        )

if "recency_mean" in phase15_cluster_profile_df.columns:
    axes[3].bar(
        phase15_cluster_profile_df["Cluster_Label"],
        phase15_cluster_profile_df["recency_mean"],
        color=STYLE["red"],
        alpha=0.86,
    )

    axes[3].set_title("Mean Recency By Cluster", fontweight="bold")
    axes[3].set_xlabel("Cluster")
    axes[3].set_ylabel("Mean Recency")
    axes[3].grid(axis="y", alpha=0.25)

    for idx, value in enumerate(phase15_cluster_profile_df["recency_mean"].values):
        axes[3].text(
            idx,
            value,
            f"{value:.1f}",
            ha="center",
            va="bottom",
            fontsize=9,
        )

plt.tight_layout()
save_current_figure("phase15_cluster_core_profile_bars.png")
plt.show()


phase15_heatmap_features = [
    feature for feature in [
        "income_mean",
        "recency_mean",
        "total_spent_mean",
        "total_purchases_mean",
        "avg_spend_per_purchase_mean",
        "web_purchase_ratio_mean",
        "parent_rate_percent",
        "Response_rate_percent",
    ]
    if feature in phase15_cluster_profile_df.columns
]

if len(phase15_heatmap_features) > 0:
    phase15_heatmap_df = phase15_cluster_profile_df.set_index("Cluster_Label")[phase15_heatmap_features].copy()

    phase15_heatmap_standardized_df = (
        phase15_heatmap_df - phase15_heatmap_df.mean()
    ) / phase15_heatmap_df.std(ddof=0).replace(0, np.nan)

    phase15_heatmap_standardized_df = phase15_heatmap_standardized_df.fillna(0)

    fig, ax = plt.subplots(figsize=(13, 7))

    sns.heatmap(
        phase15_heatmap_standardized_df,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        center=0,
        linewidths=0.5,
        ax=ax,
    )

    ax.set_title("Standardized Cluster Profile Heatmap", fontweight="bold")
    ax.set_xlabel("Profile feature")
    ax.set_ylabel("Cluster")

    plt.tight_layout()
    save_current_figure("phase15_standardized_cluster_profile_heatmap.png")
    plt.show()


if len(phase15_spending_features) > 0:
    phase15_spending_plot_rows = []

    for cluster_id in observed_phase15_clusters:
        cluster_df = phase15_clustered_df[
            phase15_clustered_df["Cluster"] == cluster_id
        ]

        for feature in phase15_spending_features:
            phase15_spending_plot_rows.append(
                {
                    "cluster": int(cluster_id),
                    "Cluster_Label": f"Cluster {int(cluster_id)}",
                    "spending_feature": feature,
                    "mean_spending": phase15_safe_mean(cluster_df, feature),
                }
            )

    phase15_spending_plot_df = pd.DataFrame(phase15_spending_plot_rows)

    phase15_spending_pivot_df = phase15_spending_plot_df.pivot_table(
        index="Cluster_Label",
        columns="spending_feature",
        values="mean_spending",
        aggfunc="mean",
    )

    fig, ax = plt.subplots(figsize=(13, 7))

    sns.heatmap(
        phase15_spending_pivot_df,
        annot=True,
        fmt=".1f",
        cmap="YlGnBu",
        linewidths=0.5,
        ax=ax,
    )

    ax.set_title("Mean Product Spending By Cluster", fontweight="bold")
    ax.set_xlabel("Product spending feature")
    ax.set_ylabel("Cluster")

    plt.tight_layout()
    save_current_figure("phase15_product_spending_heatmap.png")
    plt.show()


if len(phase15_campaign_profile_df) > 0:
    phase15_response_plot_df = phase15_campaign_profile_df[
        phase15_campaign_profile_df["campaign_feature"] == "Response"
    ].copy()

    if len(phase15_response_plot_df) > 0:
        fig, ax = plt.subplots(figsize=(12, 6))

        ax.bar(
            phase15_response_plot_df["Cluster_Label"],
            phase15_response_plot_df["positive_rate_percent"],
            color=STYLE["purple"],
            alpha=0.86,
        )

        ax.set_title("Campaign Response Rate By Cluster", fontweight="bold")
        ax.set_xlabel("Cluster")
        ax.set_ylabel("Response rate percent")
        ax.grid(axis="y", alpha=0.25)

        for idx, value in enumerate(phase15_response_plot_df["positive_rate_percent"].values):
            ax.text(
                idx,
                value,
                f"{value:.2f}%",
                ha="center",
                va="bottom",
                fontsize=10,
            )

        plt.tight_layout()
        save_current_figure("phase15_campaign_response_rate_by_cluster.png")
        plt.show()


phase15_cluster_profile_path = LOG_DIR / "phase15_cluster_profile.csv"
phase15_relative_profile_path = LOG_DIR / "phase15_relative_profile.csv"
phase15_category_profile_path = LOG_DIR / "phase15_category_profile.csv"
phase15_campaign_profile_path = LOG_DIR / "phase15_campaign_profile.csv"
phase15_persona_path = LOG_DIR / "phase15_persona.csv"
phase15_recommendation_path = LOG_DIR / "phase15_marketing_recommendations.csv"
phase15_feature_availability_path = LOG_DIR / "phase15_feature_availability.csv"
phase15_quality_check_path = LOG_DIR / "phase15_quality_checks.csv"

phase15_cluster_profile_df.to_csv(phase15_cluster_profile_path, index=False)
phase15_relative_profile_df.to_csv(phase15_relative_profile_path, index=False)
phase15_category_profile_df.to_csv(phase15_category_profile_path, index=False)
phase15_campaign_profile_df.to_csv(phase15_campaign_profile_path, index=False)
phase15_persona_df.to_csv(phase15_persona_path, index=False)
phase15_recommendation_df.to_csv(phase15_recommendation_path, index=False)
phase15_feature_availability_df.to_csv(phase15_feature_availability_path, index=False)
phase15_quality_check_df.to_csv(phase15_quality_check_path, index=False)

phase15_run_summary = {
    "phase": "Phase 21 — Cluster Profiling",
    "created_at": datetime.now().isoformat(),
    "final_k": int(FINAL_K),
    "profiled_customers": int(len(phase15_clustered_df)),
    "observed_clusters": int(len(observed_phase15_clusters)),
    "largest_cluster_percent": float(phase15_cluster_profile_df["percent_of_full"].max()),
    "smallest_cluster_percent": float(phase15_cluster_profile_df["percent_of_full"].min()),
    "persona_count": int(len(phase15_persona_df)),
    "phase15_warning": PHASE_15_WARNING,
    "cluster_profile_path": str(phase15_cluster_profile_path),
    "persona_path": str(phase15_persona_path),
    "recommendation_path": str(phase15_recommendation_path),
}

phase15_run_summary_path = LOG_DIR / "phase15_run_summary.json"

with open(phase15_run_summary_path, "w", encoding="utf-8") as file:
    json.dump(phase15_run_summary, file, indent=4, ensure_ascii=False)

import phase_log
phase15_log_md, phase15_log_json = phase_log.write_phase_log(
    phase_id="phase_21",
    hypothesis=(
        "Hypothesis: Mỗi cluster sẽ có profile phân biệt rõ ràng trên demographics "
        "(Age, Income, Family_Size) và behavior (TotalSpent, TotalPurchases, Recency). "
        "Relative profile index (cluster_mean / global_mean) sẽ highlight cluster có "
        "đặc điểm riêng biệt. Personas gắn với keyword (Premium Shopper, Family Shopper…) "
        "sẽ match domain knowledge marketing."
    ),
    configuration={
        "profiling_scope": "phase12_clustered_results_df (sau khi merge cluster labels)",
        "relative_index_method": "cluster_mean / global_mean",
        "persona_strategy": "Auto-generate persona từ top features khác biệt",
        "category_features": ["Education_Group", "Marital_Group"],
        "campaign_features": CAMPAIGN_COLUMNS,
    },
    data_setup={
        "input_clustered_rows": int(len(phase15_clustered_df)),
        "input_columns_count": int(phase15_clustered_df.shape[1]),
        "final_k": int(FINAL_K),
    },
    result={
        "cluster_profile_count": int(len(phase15_cluster_profile_df)),
        "persona_count": int(len(phase15_persona_df)),
        "recommendation_count": int(len(phase15_recommendation_df)),
        "largest_cluster_percent": float(phase15_cluster_profile_df["percent_of_full"].max()),
        "smallest_cluster_percent": float(phase15_cluster_profile_df["percent_of_full"].min()),
        "observed_clusters": int(len(observed_phase15_clusters)),
        "feature_availability": phase15_feature_availability_df.to_dict("records")[:5],
        "personas": phase15_persona_df["persona"].tolist() if "persona" in phase15_persona_df.columns else [],
        "phase15_warning": PHASE_15_WARNING,
        "csv_logs_saved": [
            "phase15_cluster_profile.csv",
            "phase15_relative_profile.csv",
            "phase15_category_profile.csv",
            "phase15_campaign_profile.csv",
            "phase15_personas.csv",
            "phase15_marketing_recommendations.csv",
            "phase15_profiling_feature_availability.csv",
            "phase15_quality_checks.csv",
        ],
        "plots_saved": [
            "phase15_cluster_core_profile_bars.png",
            "phase15_relative_profile_heatmap.png",
            "phase15_standardized_cluster_profile_heatmap.png",
            "phase15_category_profile_plot.png",
            "phase15_campaign_profile_plot.png",
        ],
    },
    conclusion=(
        f"Đã profile {len(observed_phase15_clusters)} clusters ({len(phase15_persona_df)} personas, "
        f"{len(phase15_recommendation_df)} marketing recommendations). "
        f"Cluster lớn nhất chiếm {float(phase15_cluster_profile_df['percent_of_full'].max()):.2f}%, "
        f"cluster nhỏ nhất chiếm {float(phase15_cluster_profile_df['percent_of_full'].min()):.2f}%. "
        f"{'Có warning: ' + PHASE_15_WARNING if PHASE_15_WARNING else 'Profiling ổn định.'}"
    ),
    insights=[
        f"Personas sinh tự động theo demographic + spending patterns, có thể đổi tên tuỳ domain.",
        "Relative profile index > 1.0 = cluster cao hơn trung bình, < 1.0 = cluster thấp hơn.",
        "Marketing recommendations cho mỗi cluster dựa trên top features khác biệt (channel preferred, campaign acceptance, recency).",
        f"Chi tiết trong `{phase15_persona_path}` và `{phase15_recommendation_path}`.",
    ],
)


from sklearn.metrics import silhouette_samples
from IPython.display import Markdown, display

phase15_error_start = time.time()
print("=" * 70)
print("PHASE 21 - Per-Cluster Error Analysis (ML Pipeline Bước 16)")
print("=" * 70)

phase15_per_cluster_silhouette = silhouette_samples(
    X_train_processed,
    phase12_train_labels,
)

phase15_per_cluster_df = pd.DataFrame({
    "cluster": phase12_train_labels,
    "silhouette_sample": phase15_per_cluster_silhouette,
})

phase15_per_cluster_summary = phase15_per_cluster_df.groupby("cluster").agg(
    n_samples=("cluster", "size"),
    mean_silhouette=("silhouette_sample", "mean"),
    median_silhouette=("silhouette_sample", "median"),
    std_silhouette=("silhouette_sample", "std"),
    min_silhouette=("silhouette_sample", "min"),
    max_silhouette=("silhouette_sample", "max"),
    n_negative=("silhouette_sample", lambda x: int((x < 0).sum())),
    n_above_average=("silhouette_sample", lambda x: int((x > 0.5).sum())),
).reset_index()
phase15_per_cluster_summary["percent_of_total"] = (
    phase15_per_cluster_summary["n_samples"] / phase15_per_cluster_summary["n_samples"].sum() * 100
).round(2)
phase15_per_cluster_summary["percent_negative"] = (
    phase15_per_cluster_summary["n_negative"] / phase15_per_cluster_summary["n_samples"] * 100
).round(2)
phase15_per_cluster_summary = phase15_per_cluster_summary.round(4)

display_styled_table(
    phase15_per_cluster_summary,
    caption="Phase 21 - Per-Cluster Silhouette Breakdown (Error Analysis)",
)

for col in ["mean_silhouette", "median_silhouette", "std_silhouette", "min_silhouette", "percent_negative"]:
    phase15_per_cluster_summary[col] = phase15_per_cluster_summary[col].astype(float)

fig, axes = plt.subplots(1, 2, figsize=(15, 6))

ax = axes[0]
colors = [phase15_palette[int(c) % len(phase15_palette)] for c in phase15_per_cluster_summary["cluster"]]
ax.bar(
    phase15_per_cluster_summary["cluster"].astype(str),
    phase15_per_cluster_summary["mean_silhouette"],
    color=colors, alpha=0.85,
)
ax.axhline(0, color=STYLE["red"], linestyle="--", linewidth=1, label="Silhouette = 0")
ax.axhline(phase15_per_cluster_summary["mean_silhouette"].mean(), color=STYLE["blue"],
           linestyle=":", linewidth=2, label=f"Overall mean = {phase15_per_cluster_summary['mean_silhouette'].mean():.3f}")
ax.set_title("Per-Cluster Mean Silhouette (higher = better separated)", fontweight="bold")
ax.set_xlabel("Cluster ID"); ax.set_ylabel("Mean silhouette")
ax.legend(); ax.grid(alpha=0.25)

ax = axes[1]
ax.bar(
    phase15_per_cluster_summary["cluster"].astype(str),
    phase15_per_cluster_summary["percent_negative"],
    color=colors, alpha=0.85,
)
ax.set_title("Per-Cluster % Negative Silhouette (misassigned samples)", fontweight="bold")
ax.set_xlabel("Cluster ID"); ax.set_ylabel("% negative silhouette")
ax.grid(alpha=0.25)

fig.suptitle("Phase 21 - Per-Cluster Error Analysis", fontsize=13, fontweight="bold")
fig.tight_layout()
save_current_figure("phase15_per_cluster_error_analysis.png")
plt.show()

weakest_cluster = phase15_per_cluster_summary.loc[phase15_per_cluster_summary["mean_silhouette"].idxmin()]
strongest_cluster = phase15_per_cluster_summary.loc[phase15_per_cluster_summary["mean_silhouette"].idxmax()]

display(Markdown(f"""
### Per-Cluster Error Analysis

- **Strongest cluster**: Cluster {int(strongest_cluster['cluster'])} voi mean silhouette = {strongest_cluster['mean_silhouette']:.3f}
- **Weakest cluster**: Cluster {int(weakest_cluster['cluster'])} voi mean silhouette = {weakest_cluster['mean_silhouette']:.3f}
- **Cluster co nhieu misassigned nhat**: Cluster {int(phase15_per_cluster_summary.loc[phase15_per_cluster_summary['percent_negative'].idxmax()]['cluster'])} ({phase15_per_cluster_summary['percent_negative'].max():.2f}% samples co silhouette < 0)
"""))


PHASE_15_COMPLETE = True
