# Working with AI - Phase 10: Feature Subset Fairness Evaluation

## Mục tiêu của phase

So sánh các subset trong feature/model space sau Phase 8 để xem cấu trúc cụm thay đổi thế nào khi dùng ít chiều hơn hoặc toàn bộ chiều đã chọn.

## Script tương ứng

Phase 10 được thực thi trong [processing_own_phase/phase_10_feature_subset_fairness.py](../processing_own_phase/phase_10_feature_subset_fairness.py). Tên phase trong notebook và tên file `.py` đã được đồng bộ theo cùng một số thứ tự `phase_10`.

## AI đã hỗ trợ gì

AI hỗ trợ biến phần kiểm tra subset thành một đánh giá minh bạch thay vì chọn thủ công theo cảm tính. Nếu Phase 8 chọn PCA, Phase 10 sẽ so sánh `PC1`, `PC1+PC2`, và toàn bộ PCA components thay vì cố map PC về raw feature.

## Script thực hiện gì

- Tự nhận biết model space đang là raw processed features hay PCA components.
- Tạo nhiều candidate subsets phù hợp với model space hiện tại.
- Fit K-Means baseline trên từng subset.
- Tính metric geometry và balance.
- Ghi nhận subset nào có metric tốt hơn để giải thích trade-off, nhưng không tự thay đổi feature cuối sau Phase 8.

## Input chính

- X_train_processed
- processed_feature_names
- phase7_use_pca_for_clustering nếu có

## Output chính

- Feature subset comparison table
- Feature-space mode: raw processed feature space hoặc PCA component space
- Subset diagnostic plots

## Ghi chú trình bày

Phase này giúp giải thích trade-off giữa dùng ít chiều hơn và dùng toàn bộ model space. Khi PCA đã được chọn ở Phase 8, PC là trục tổng hợp nên không nên map trực tiếp `PC1`, `PC2` về một raw column duy nhất.

## Contact

- Name: Võ Anh Nhật
- Phone number: 0335052899
- Email: voanhnhat1612@gmail.com
- University: Ho Chi Minh city University of Transport
- Major: Frontend Developer and Data Science
