Phiên bản v5. Trực quan hóa model selection và threshold
Bước 1. Xác định mục tiêu nâng cấp so với optuna v4
Không chỉ tạo bảng ranking mà còn vẽ biểu đồ để giải thích quyết định.
Trực quan hóa threshold, recall target và metric trade-off.
Bước 2. Tạo validation threshold curve cho NB
Vẽ precision theo threshold.
Vẽ recall theo threshold.
Vẽ F1 theo threshold.
Vẽ F2 theo threshold.
Đánh dấu threshold được chọn.
Đánh dấu recall target bằng đường ngang.
Bước 3. Tạo validation threshold curve cho SVM
Vẽ precision, recall, F1 và F2 theo decision threshold.
Đánh dấu SVM threshold được chọn.
Đánh dấu recall target.
Giải thích SVM threshold là decision score, không phải probability.
Bước 4. Tạo bảng final model configuration
Hiển thị final selected algorithm.
Hiển thị selected branch.
Hiển thị selected threshold.
Hiển thị selected params.
Hiển thị validation metrics tại threshold được chọn.
Bước 5. Kiểm tra train-validation gap
So sánh train accuracy với validation accuracy.
So sánh train recall với validation recall.
So sánh train F1 với validation F1.
Ghi nhận nếu train quá cao nhưng validation thấp.
Bước 6. Kết luận optuna v5
Trực quan threshold giúp giải thích vì sao không dùng threshold 0.5 mặc định.
Biểu đồ giúp người nghe thấy rõ trade-off precision và recall.
Model selection trở thành một quy trình có bằng chứng thay vì chọn model bằng cảm tính.
