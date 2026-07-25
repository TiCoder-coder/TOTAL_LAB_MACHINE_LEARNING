required = ["PHASE_14_COMPLETE", "test_metrics", "best_stacking_row"]
missing = [name for name in required if name not in globals()]
assert not missing, f"Phase 15 requires previous objects first. Missing: {missing}"

final_model_label = globals().get("selected_final_model_name", "Final model")
final_model_type_label = globals().get("selected_final_model_type", "Selected model")

conclusion_rows = [
    {"topic": "Final model", "summary": f"{final_model_label} ({final_model_type_label})."},
    {"topic": "Selection rule", "summary": "Lowest validation RMSE selected before touching the test set."},
    {"topic": "Final RMSE", "summary": f"{test_metrics['RMSE']:,.2f}"},
    {"topic": "Final MAE", "summary": f"{test_metrics['MAE']:,.2f}"},
    {"topic": "Final R2", "summary": f"{test_metrics['R2']:.4f}"},
    {"topic": "Final MAPE", "summary": f"{test_metrics['MAPE_percent']:.2f}%"},
]

if "linear_test_metrics" in globals():
    conclusion_rows.extend([
        {"topic": "Linear Regression RMSE", "summary": f"{linear_test_metrics['RMSE']:,.2f}"},
        {"topic": "Linear Regression MAE", "summary": f"{linear_test_metrics['MAE']:,.2f}"},
        {"topic": "Linear Regression R2", "summary": f"{linear_test_metrics['R2']:.4f}"},
        {"topic": "Linear Regression MAPE", "summary": f"{linear_test_metrics['MAPE_percent']:.2f}%"},
    ])

if "comparison_winner_model" in globals():
    conclusion_rows.append({
        "topic": "Stacking vs Linear winner",
        "summary": f"{comparison_winner_model} has the lowest test RMSE in Phase 13.",
    })

conclusion_df = pd.DataFrame(conclusion_rows)
display_styled_table(conclusion_df, caption="Phase 15 — Report-Ready Conclusion", max_rows=None)

display_info_box(
    "Kết luận: pipeline đã đọc dữ liệu, chia train/validation/test, phân tích EDA trên train, tạo feature, tiền xử lý bằng pipeline, so sánh base models, tuning stacking ensemble, tuning linear regression và đánh giá cuối cùng trên test set."
)

PHASE_15_COMPLETE = True
