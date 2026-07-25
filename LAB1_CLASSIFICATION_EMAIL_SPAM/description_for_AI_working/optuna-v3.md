Phiên bản v3. Optuna search space cho Complement Naive Bayes và Linear SVM
Bước 1. Xác định mục tiêu nâng cấp so với optuna v2
Thiết kế search space riêng cho từng thuật toán.
Không dùng chung một bộ tham số cho NB và SVM.
Giữ search space đủ nhỏ để notebook chạy được trong lab.
Bước 2. Search space cho Complement Naive Bayes
Tối ưu alpha.
Cho alpha nằm trong khoảng 1e-3 đến 10.0.
Dùng log scale vì alpha có thể hiệu quả ở nhiều bậc độ lớn.
Queue trial alpha bằng 1.0 để so sánh với default.
Bước 3. Search space cho Linear SVM
Tối ưu C trong khoảng 1e-3 đến 10.0 theo log scale.
Tối ưu class_weight gồm None và balanced.
Tối ưu tol trong khoảng 1e-5 đến 1e-2.
Tối ưu learning_rate trong khoảng 0.005 đến 0.08.
Tối ưu max_iter trong các giá trị 60, 100, 120 và 140.
Bước 4. Thiết lập số trial
Đặt NB_OPTUNA_TRIALS bằng 15.
Đặt SVM_OPTUNA_TRIALS bằng 8.
Dùng số trial vừa phải để tiết kiệm thời gian chạy notebook.
Ghi nhận rằng đây là search budget trong môi trường lab, không phải tuning vô hạn.
Bước 5. Objective function
Train model trên train set.
Tính score trên validation set.
Sweep threshold trên validation set.
Chọn threshold theo recall target.
Trả objective score dựa trên validation accuracy khi recall target đạt.
Bước 6. Lưu thông tin trial
Lưu selected threshold vào user attributes.
Lưu recall target status.
Lưu validation metrics.
Lưu train metrics để kiểm tra gap.
Lưu params của trial.
Bước 7. Kết luận optuna v3
Optuna chỉ đề xuất tham số, còn training logic vẫn là from scratch.
Search space được tách riêng theo đặc thù NB và SVM.
Validation set là nơi duy nhất để chọn tham số và threshold.
