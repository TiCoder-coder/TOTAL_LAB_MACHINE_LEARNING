required = ["PHASE_11_COMPLETE", "X_test", "y_test", "y_test_pred"]
missing = [name for name in required if name not in globals()]
assert not missing, f"Phase 12 requires previous objects first. Missing: {missing}"

error_df = X_test.copy()
error_df["actual_value"] = y_test.values
error_df["predicted_value"] = y_test_pred
error_df["residual"] = error_df["actual_value"] - error_df["predicted_value"]
error_df["absolute_error"] = error_df["residual"].abs()
error_df["absolute_percentage_error"] = np.where(
    error_df["actual_value"].abs() < 1e-9,
    np.nan,
    error_df["absolute_error"] / error_df["actual_value"].abs() * 100,
)

error_summary_df = pd.DataFrame([
    {"metric": "Mean absolute error", "value": error_df["absolute_error"].mean()},
    {"metric": "Median absolute error", "value": error_df["absolute_error"].median()},
    {"metric": "P90 absolute error", "value": error_df["absolute_error"].quantile(0.90)},
    {"metric": "P95 absolute error", "value": error_df["absolute_error"].quantile(0.95)},
    {"metric": "Worst absolute error", "value": error_df["absolute_error"].max()},
])
display_styled_table(error_summary_df, caption="Phase 12 — Error Summary")

display_styled_table(
    error_df.sort_values("absolute_error", ascending=False).head(12),
    caption="Phase 12 — Top 12 Largest Test Errors",
    max_rows=12,
)

if "ocean_proximity" in error_df.columns:
    ocean_error_df = (
        error_df.groupby("ocean_proximity")
        .agg(
            rows=("absolute_error", "size"),
            mean_actual=("actual_value", "mean"),
            mean_predicted=("predicted_value", "mean"),
            mean_absolute_error=("absolute_error", "mean"),
            median_absolute_error=("absolute_error", "median"),
            mean_absolute_percentage_error=("absolute_percentage_error", "mean"),
        )
        .sort_values("mean_absolute_error", ascending=False)
        .reset_index()
    )
    display_styled_table(ocean_error_df, caption="Phase 12 — Error By Ocean Proximity", max_rows=None)

fig, ax = plt.subplots(figsize=(9, 5))
ax.hist(error_df["absolute_error"], bins=40, color="#b56576", alpha=0.78, edgecolor="white")
ax.set_title("Phase 12 — Absolute Error Distribution", fontweight="bold")
ax.set_xlabel("Absolute error")
ax.set_ylabel("Count")
ax.grid(alpha=0.25)
save_current_figure("phase12_absolute_error_distribution.png", FIGURE_DIR)
plt.show()

PHASE_12_COMPLETE = True
