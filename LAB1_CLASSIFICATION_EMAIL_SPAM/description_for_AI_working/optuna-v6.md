Phiên bản v6. Final model selection audit
Bước 1. Xác định mục tiêu final audit
Kiểm tra toàn bộ nhánh Default vs Optuna chạy đúng.
Đảm bảo final model được chọn trước test evaluation.
Đảm bảo các biến final được truyền đúng sang training, evaluation và inference.
Bước 2. Audit candidate objects
Kiểm tra model_selection_candidates tồn tại.
Kiểm tra NB default candidate.
Kiểm tra NB Optuna candidate.
Kiểm tra SVM default candidate.
Kiểm tra SVM Optuna candidate.
Bước 3. Audit threshold selection
Kiểm tra RECALL_TARGET tồn tại.
Kiểm tra threshold_df của NB.
Kiểm tra threshold_df của SVM.
Kiểm tra target_met.
Kiểm tra selection_rule.
Bước 4. Audit final selected model
Kiểm tra final_selected_model tồn tại.
Kiểm tra final_selected_algorithm tồn tại.
Kiểm tra final_selected_branch tồn tại.
Kiểm tra final_selected_threshold tồn tại.
Kiểm tra final_selected_params tồn tại.
Bước 5. Audit feature alignment
Kiểm tra X_train shape sau SHAP selection.
Kiểm tra X_val shape giống X_train về số feature.
Kiểm tra best_nb_model expected feature count.
Kiểm tra best_svm_model expected feature count.
Bước 6. Audit no test leakage
Không dùng y_test trong objective function.
Không dùng X_test để chọn threshold.
Không dùng test metrics để chọn branch.
Chỉ dùng test sau khi final_selected_model đã cố định.
Bước 7. Kết luận optuna v6
Optuna v6 là bản final audit cho model selection.
Nó giúp chứng minh kết quả test cuối cùng là khách quan hơn vì mọi quyết định đã được chọn bằng validation.
