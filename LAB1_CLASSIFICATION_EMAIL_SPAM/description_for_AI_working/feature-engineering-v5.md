Phiên bản v5. SHAP-guided TOP_K feature selection và verification
Bước 1. Xác định mục tiêu nâng cấp so với feature-engineering v4
Manual selection có thể quá gắt nếu chỉ còn rất ít feature.
Bổ sung SHAP-guided ranking để chọn feature quan trọng hơn.
Không chọn TOP_K cảm tính mà sweep nhiều candidate trên validation set.
Bước 2. Kiểm tra feature name trước SHAP
Kiểm tra X_train feature count.
Kiểm tra generated feature name count.
Đảm bảo feature name count matches X_train.
Ghi nhận feature name source.
Tạo bảng preselected feature name check.
Bước 3. Preselect feature cho SHAP
Tính feature activity từ X_train.
Chọn SHAP_PRESELECT_TARGET bằng 3000 hoặc nhỏ hơn nếu feature ít hơn.
Lấy các feature hoạt động mạnh để SHAP chạy ổn định hơn.
Tạo bảng preselected feature summary by group.
Bước 4. Chạy SHAP KernelExplainer
Train temporary ComplementNaiveBayes.
Chọn background samples từ train.
Chọn explain samples từ train.
Tính SHAP values với số sample nhỏ để kiểm soát resource.
Xử lý shape output của SHAP cho đúng hai lớp.
Bước 5. Tính combined importance
Tính shap_importance.
Tính nb_logprob_importance từ Complement Naive Bayes.
Tính feature_activity.
Kết hợp các score thành combined_importance.
Rank feature theo combined_importance.
Bước 6. TOP_K validation sweep
Thử nhiều giá trị TOP_K như 500, 1000, 1500, 2000, 2500, 3000 và các mốc lớn hơn.
Với mỗi TOP_K, train model trên X_train đã chọn feature.
Chọn threshold trên validation theo recall target.
Tính accuracy, precision, recall, TPR, FPR, F1, F2.
Tính train metric để kiểm tra overfitting.
Bước 7. Chọn TOP_K cân bằng
So sánh performance với full baseline.
Ưu tiên candidate đạt recall target.
Ưu tiên resource saving tốt.
Không chọn quá ít feature nếu F1 giảm mạnh.
Chọn TOP_K cân bằng, ví dụ 2500 feature.
Bước 8. Apply selected feature set
Tạo shap_selected_feature_indices.
Lọc X_train, X_val và X_test theo selected indices.
Cập nhật all_feature_names.
Lưu best_feature_metadata.
Đảm bảo feature count hiện tại khớp expected model feature count.
Bước 9. Kết luận thay đổi của feature-engineering v5
SHAP TOP_K selection giúp giảm feature nhưng vẫn giữ hiệu năng gần full baseline.
Ví dụ TOP_K 2500 có thể tiết kiệm hơn 70% feature so với 9016.
Feature selection giờ minh bạch hơn vì có bảng verification, biểu đồ resource saving và top verified features.
