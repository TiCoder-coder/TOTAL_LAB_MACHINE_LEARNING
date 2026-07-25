Phiên bản v6. Final feature engineering audit và inference alignment
Bước 1. Xác định mục tiêu final audit
Kiểm tra toàn bộ feature engineering từ baseline đến SHAP.
Đảm bảo các matrix cuối cùng dùng đúng selected feature set.
Đảm bảo inference tạo ra cùng số feature với model đã train.
Bước 2. Audit baseline features
Kiểm tra baseline feature count là 5619.
Kiểm tra unigram, bigram, char n-gram, keyword và numeric groups.
Kiểm tra feature dictionary có global_index và local_index_in_group.
Đảm bảo baseline dùng log_count và feature không âm.
Bước 3. Audit TF-IDF features
Kiểm tra word TF-IDF vocabulary size là 6000.
Kiểm tra char TF-IDF vocabulary size là 3000.
Kiểm tra total text features là 9000.
Kiểm tra TF-IDF non-negative.
Kiểm tra vocabulary chỉ fit trên train.
Bước 4. Audit enhanced feature matrix
Kiểm tra keyword v2 có 10 features.
Kiểm tra numeric v2 có 6 features.
Kiểm tra full enhanced shape trước selection là 9016.
Kiểm tra feature_names_v2 count khớp matrix.
Bước 5. Audit SHAP selection
Kiểm tra best_top_k.
Kiểm tra X_train, X_val và X_test sau selection có cùng số cột.
Kiểm tra selected indices count khớp feature count.
Kiểm tra selected_feature_metadata tồn tại.
Kiểm tra top features có selected_in_best_top_k bằng True.
Bước 6. Audit model compatibility
Kiểm tra Complement Naive Bayes expected feature count.
Kiểm tra Linear SVM expected feature count.
Kiểm tra final_selected_model expected feature count.
Đảm bảo tất cả đều khớp current X_train.
Bước 7. Audit deployment feature transform
Với sample emails, transform ra full feature matrix.
Áp dụng selected feature indices.
Kiểm tra selected feature shape bằng expected model count.
Không fit lại vocabulary, IDF hoặc scaler trên sample emails.
Bước 8. Kết luận feature-engineering v6
Feature engineering v6 là bản hoàn chỉnh để đi vào model selection và deployment.
Nó đảm bảo feature có nguồn gốc rõ, selection minh bạch và inference không lệch shape.
