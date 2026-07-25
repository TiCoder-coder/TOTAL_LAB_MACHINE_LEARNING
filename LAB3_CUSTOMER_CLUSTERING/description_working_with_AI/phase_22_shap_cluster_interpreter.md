# Working with AI - Phase 22: SHAP Cluster Interpreter

## Mục tiêu của phase

Dùng proxy model và SHAP để giải thích feature nào ảnh hưởng mạnh đến cluster assignment.

## Script tương ứng

Phase 22 được thực thi trong [processing_own_phase/phase_22_shap_cluster_interpreter.py](../processing_own_phase/phase_22_shap_cluster_interpreter.py). Tên phase trong notebook và tên file `.py` đã được đồng bộ theo cùng một số thứ tự `phase_22`.

## AI đã hỗ trợ gì

AI bổ sung phase giải thích cụm để tăng tính minh bạch cho mô hình unsupervised.

## Script thực hiện gì

- Train proxy classifier dự đoán cluster label.
- Tính feature importance/SHAP values.
- Tạo bảng top feature theo cluster.
- Vẽ interpretability dashboard.

## Input chính

- X_train_processed
- phase12_train_labels
- processed_feature_names

## Output chính

- SHAP/proxy importance tables
- Cluster explanation plots

## Ghi chú trình bày

Nên nói rõ đây là model giải thích phụ, không thay thế K-Means final.

## Contact

- Name: Võ Anh Nhật
- Phone number: 0335052899
- Email: voanhnhat1612@gmail.com
- University: Ho Chi Minh city University of Transport
- Major: Frontend Developer and Data Science

