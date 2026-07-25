Phiên bản v10. Final Optuna and model-selection reproducibility audit
Bước 1. Xác định mục tiêu audit cuối
Đảm bảo quá trình tuning có thể tái lập.
Đảm bảo mọi candidate được lưu đủ thông tin.
Đảm bảo final branch không bị chọn lại bằng test set.
Bước 2. Audit random state
Kiểm tra RANDOM_STATE được set.
Kiểm tra Optuna sampler có seed nếu có.
Kiểm tra SVM random_state nếu thuật toán dùng cập nhật ngẫu nhiên.
Bước 3. Audit search budget
Kiểm tra NB_OPTUNA_TRIALS.
Kiểm tra SVM_OPTUNA_TRIALS.
Ghi nhận số trial là lựa chọn phù hợp với thời gian chạy lab.
Bước 4. Audit candidate ranking
Kiểm tra đủ bốn candidate: NB default, NB Optuna, SVM default, SVM Optuna.
Kiểm tra mỗi candidate có threshold và validation metrics.
Kiểm tra objective_score không NaN.
Bước 5. Audit final selected outputs
Kiểm tra final_selected_model.
Kiểm tra final_selected_algorithm.
Kiểm tra final_selected_branch.
Kiểm tra final_selected_threshold.
Kiểm tra final_selected_params.
Bước 6. Audit no test leakage
Không dùng test score trong objective function.
Không dùng test để chọn threshold.
Không dùng test để chọn branch.
Bước 7. Kết luận optuna v10
Version này là bản audit cuối cùng cho model selection.
Nó chứng minh Optuna và default comparison được thực hiện có kiểm soát, tái lập và không rò rỉ test set.
