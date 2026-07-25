Phiên bản v3. Đánh giá Linear SVM và so sánh với Naive Bayes
Bước 1. Xác định mục tiêu nâng cấp so với evaluation v2
Bổ sung đánh giá Linear SVM.
So sánh SVM với Complement Naive Bayes trên cùng test set.
Bước 2. Chuẩn bị SVM test scores
Sử dụng best_svm_model.
Gọi decision_function trên X_test.
Không gọi predict_proba vì SVM from scratch dùng decision score.
So sánh score với best_svm_threshold.
Bước 3. Tính SVM metrics
Tính confusion matrix.
Tính accuracy.
Tính precision.
Tính recall.
Tính F1 và F2.
Tính FPR và FNR.
Bước 4. Tính SVM curve metrics
Tính ROC curve bằng decision score.
Tính ROC AUC.
Tính PR curve.
Tính PR AUC.
Tính average precision.
Bước 5. Tạo bảng so sánh NB và SVM
Gộp metric của NB và SVM vào model_comparison_df.
So sánh accuracy.
So sánh precision.
So sánh recall.
So sánh F1, F2, ROC AUC và PR AUC.
So sánh FPR và FNR theo hướng lower is better.
Bước 6. Diễn giải kết quả so sánh
Nếu NB accuracy và F1 cao hơn, NB phù hợp hơn cho mục tiêu cân bằng.
Nếu SVM recall cao hơn, SVM có thể phù hợp nếu ưu tiên bắt spam.
Nếu FPR của model quá cao, cần cân nhắc trải nghiệm người dùng.
Bước 7. Kết luận evaluation v3
Hai model phải được so sánh bằng test metrics, không phải bằng vài email sample.
Sample inference chỉ để demo pipeline, không quyết định model nào tốt hơn.
