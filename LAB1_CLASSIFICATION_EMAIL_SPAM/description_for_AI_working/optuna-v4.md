Phiên bản v4. Xếp hạng candidate và chọn final validation-selected model
Bước 1. Xác định mục tiêu nâng cấp so với optuna v3
Sau khi có default và Optuna branch, cần xếp hạng tất cả candidate.
Final model phải được chọn trước khi dùng test set.
Bước 2. Tạo candidate cho NB default
Train ComplementNaiveBayes với alpha bằng 1.0.
Tính validation spam probability.
Sweep threshold.
Chọn threshold theo recall target.
Lưu metrics và params.
Bước 3. Tạo candidate cho NB Optuna
Chạy Optuna để tìm alpha.
Train NB với alpha tốt nhất.
Tính validation spam probability.
Chọn threshold theo recall target.
Lưu metrics và params.
Bước 4. Tạo candidate cho SVM default
Train LinearSVMFromScratch với tham số default.
Tính validation decision score.
Sweep threshold theo score range.
Chọn threshold theo recall target.
Lưu metrics và params.
Bước 5. Tạo candidate cho SVM Optuna
Chạy Optuna để tìm C, class_weight, tol, learning_rate và max_iter.
Train SVM với bộ params tốt nhất.
Tính validation decision score.
Chọn threshold theo recall target.
Lưu metrics và params.
Bước 6. Xếp hạng candidate
Tạo model_selection_summary.
Sắp xếp theo target_met, objective_score, validation_f1, validation_precision và stability.
Hiển thị rank, algorithm, branch, threshold và validation metrics.
Tô màu rank 1 để người xem thấy lựa chọn cuối.
Bước 7. Chọn final selected model
Lấy candidate rank 1 làm final_selected_model.
Lưu final_selected_algorithm.
Lưu final_selected_branch.
Lưu final_selected_threshold.
Lưu final_selected_params.
Bước 8. Kết luận optuna v4
Final model được chọn bằng validation set, không dùng test set.
Nếu NB default đứng đầu, notebook chọn NB default dù Optuna đã chạy.
Nếu SVM hoặc Optuna branch tốt hơn, notebook có thể chọn branch đó một cách minh bạch.
