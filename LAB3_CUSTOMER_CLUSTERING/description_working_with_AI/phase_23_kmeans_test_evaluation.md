# Phase 23 — K-Means Test-Only Evaluation

## Mục tiêu

Phase này đánh giá riêng final K-Means model trên test set, sau khi test set đã được append thêm external data. Điểm mới là phase tách rõ 3 nguồn:

- `internal_test`: phần test ban đầu tách từ dataset gốc.
- `external_test`: phần data thêm vào sau để stress-test mô hình.
- `augmented_test`: internal test + external test.

## Vai trò dữ liệu

- Train: chỉ dùng để fit model ở Phase 18, không được đánh giá trong Phase 23.
- Validation: đã dùng để validate model ở Phase 18.
- Test: là split duy nhất được đánh giá trong Phase 23, nhưng được tách internal/external để hiểu tác động distribution shift.

## Metric chính

- Inertia / WCSS và WCSS per sample.
- Silhouette score và silhouette per cluster.
- Davies-Bouldin score.
- Calinski-Harabasz score.
- Dunn index.
- Balance ratio, cluster size CV, missing cluster count.
- Negative silhouette percent.
- Cluster distribution drift từ train/validation sang augmented test.
- Internal-vs-external-vs-augmented metric breakdown.

## Ghi chú

Các metric cần ground-truth label như ARI, NMI, Purity, Homogeneity, Completeness và V-measure được ghi nhận là not applicable nếu không có nhãn cụm thật đáng tin cậy.
