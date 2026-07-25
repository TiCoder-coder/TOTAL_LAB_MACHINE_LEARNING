Phiên bản v6. Final evaluation audit và báo cáo kết quả
Bước 1. Xác định mục tiêu final audit
Kiểm tra toàn bộ evaluation có đầy đủ object, metric và biểu đồ.
Đảm bảo mọi kết quả test được tạo sau khi model đã cố định.
Bước 2. Audit required objects
Kiểm tra test_metrics_summary.
Kiểm tra svm_test_metrics_summary.
Kiểm tra model_comparison_df.
Kiểm tra winner_summary.
Kiểm tra final_selected_model.
Kiểm tra final_selected_threshold.
Bước 3. Audit metric completeness
Kiểm tra model_comparison_df có accuracy.
Kiểm tra precision_spam.
Kiểm tra recall_spam và tpr_spam.
Kiểm tra specificity_ham.
Kiểm tra f1_spam và f2_spam.
Kiểm tra balanced_accuracy.
Kiểm tra mcc và cohen_kappa.
Kiểm tra roc_auc, pr_auc và average_precision.
Kiểm tra false_positive_rate và false_negative_rate.
Bước 4. Audit metric validity
Kiểm tra metric không NaN.
Kiểm tra metric không Inf.
Kiểm tra các metric tỷ lệ nằm trong khoảng hợp lý.
Kiểm tra FPR và FNR được chọn theo hướng lower is better.
Bước 5. Audit no leakage
Kiểm tra final model source ghi rõ validation-selected.
Kiểm tra threshold source là validation.
Kiểm tra test threshold sweep chỉ dùng diagnostic.
Không cập nhật model hoặc threshold sau khi xem test.
Bước 6. Audit visual outputs
Kiểm tra confusion matrix.
Kiểm tra ROC curve.
Kiểm tra PR curve.
Kiểm tra model comparison chart.
Kiểm tra error analysis table.
Bước 7. Kết luận evaluation v6
Evaluation v6 là bản cuối để trình bày báo cáo.
Nó đảm bảo kết quả test đầy đủ, minh bạch và không bị chọn lại bằng test set.
