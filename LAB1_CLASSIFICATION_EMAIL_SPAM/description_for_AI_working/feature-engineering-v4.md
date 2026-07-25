Phiên bản v4. Ghép TF-IDF với keyword, numeric và manual feature selection
Bước 1. Xác định mục tiêu nâng cấp so với feature-engineering v3
Sau khi có 9000 TF-IDF text features, bổ sung keyword và numeric signals.
Sau khi ghép feature, dùng manual feature selection để giảm chiều.
Bước 2. Tạo keyword v2
Định nghĩa KEYWORD_PATTERNS_V2.
Các keyword gồm free, win, prize, claim, urgent, cash, offer, call, click và account.
Dùng regex ignore case.
Tạo sparse binary matrix cho train, validation và test.
Bước 3. Tạo numeric v2
Tạo has_url.
Tạo has_number.
Tạo digit_count với log1p.
Tạo special_char_count với log1p.
Tạo exclamation_count với log1p.
Tạo uppercase_ratio.
Fit MaxAbsScalerScratch trên train.
Transform validation và test bằng scaler train.
Bước 4. Ghép enhanced feature matrix
Ghép X_train_text_tfidf, X_train_kw_v2 và X_train_num_v2.
Tạo X_train_v2, X_val_v2 và X_test_v2.
Tạo feature_names_v2 theo đúng thứ tự cột.
Tổng feature enhanced trước selection là 9016.
Bước 5. Manual variance threshold
Tính variance của từng feature trên X_train_v2.
Giữ feature có variance lớn hơn threshold.
Tạo vt_mask.
Áp dụng mask cho train, validation và test.
Tạo feature_names_after_vt.
Bước 6. Manual chi-square top-k
Tính chi-square score từ scratch.
Chọn top k feature theo score.
Tạo chi2_mask.
Áp dụng mask cho train, validation và test.
Cập nhật X_train, X_val, X_test và all_feature_names.
Bước 7. Quick validation check
Train nhanh ComplementNaiveBayes trên feature sau manual selection.
Tính validation accuracy.
Tính validation F1.
Ghi nhận nếu số feature còn quá ít làm performance thấp.
Bước 8. Kết luận thay đổi của feature-engineering v4
Enhanced feature matrix có 9016 feature trước selection.
Manual feature selection giúp kiểm tra công thức variance và chi-square from scratch.
Nếu threshold quá gắt, cần SHAP TOP_K sweep để chọn số feature cân bằng hơn.
