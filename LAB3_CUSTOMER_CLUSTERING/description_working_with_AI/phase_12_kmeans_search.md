# Working with AI - Phase 12: K-Means K Search

## Mục tiêu của phase

Fit K-Means trên nhiều giá trị K để khảo sát inertia, silhouette, Davies-Bouldin, Calinski-Harabasz, balance và runtime.

## Script tương ứng

Phase 12 được thực thi trong [processing_own_phase/phase_12_kmeans_search.py](../processing_own_phase/phase_12_kmeans_search.py). Tên phase trong notebook và tên file `.py` đã được đồng bộ theo cùng một số thứ tự `phase_12`.

## AI đã hỗ trợ gì

AI hỗ trợ làm K search có log đầy đủ, bảng ranking và biểu đồ mỗi hàng 2 chart để notebook dễ đọc hơn.

## Script thực hiện gì

- Fit K-Means cho từng K trong K_RANGE.
- Tính metric chất lượng, cân bằng cụm và runtime.
- Lưu labels/models/centroids theo K.
- Vẽ dashboard so sánh K.

## Input chính

- X_train_processed
- K_RANGE

## Output chính

- phase9_k_search_results_df
- kmeans_search_models
- kmeans_search_labels
- K search plots

## Ghi chú trình bày

Phase này tạo bằng chứng định lượng chính để Phase 13 chọn FINAL_K.

## Contact

- Name: Võ Anh Nhật
- Phone number: 0335052899
- Email: voanhnhat1612@gmail.com
- University: Ho Chi Minh city University of Transport
- Major: Frontend Developer and Data Science

