# Working with AI - Phase 18: Final K-Means Model Training

## Mục tiêu của phase

Huấn luyện mô hình K-Means cuối cùng với FINAL_K trên train set, sau đó dùng validation set để validate mô hình. Test set chỉ được predict nhãn để Phase 23 đánh giá riêng.

## Script tương ứng

Phase 18 được thực thi trong [processing_own_phase/phase_18_final_model.py](../processing_own_phase/phase_18_final_model.py). Tên phase trong notebook và tên file `.py` đã được đồng bộ theo cùng một số thứ tự `phase_18`.

## AI đã hỗ trợ gì

AI hỗ trợ chuẩn hóa final model training, tách rõ vai trò train/validation/test và lưu model summary phục vụ các bảng downstream.

## Script thực hiện gì

- Fit K-Means final trên train processed matrix.
- Predict labels cho validation/test/full để các phase sau dùng.
- Tính metric chính thức trên validation only.
- Không đánh giá train/test trong Phase 18; test-only metric được chuyển sang Phase 23.
- Lưu model summary phục vụ các phase sau.

## Input chính

- X_train_processed
- X_val_processed
- X_test_processed
- FINAL_K

## Output chính

- final_kmeans_model
- phase12_train_labels
- phase12_val_labels
- phase12_test_labels
- phase12_split_metrics_df: validation metrics only
- Final model summary

## Ghi chú trình bày

Đây là mô hình operational chính của pipeline.

## Contact

- Name: Võ Anh Nhật
- Phone number: 0335052899
- Email: voanhnhat1612@gmail.com
- University: Ho Chi Minh city University of Transport
- Major: Frontend Developer and Data Science
