# Working with AI - Phase 2: Data Collection and Immediate 80/10/10 Split

## Mục tiêu của phase

Đọc dữ liệu marketing_campaign.xls đúng định dạng tab-separated và chia dữ liệu thành train/validation/test ngay sau khi collect data.

## Script tương ứng

Phase 2 được thực thi trong [processing_own_phase/phase_02_collection_split.py](../processing_own_phase/phase_02_collection_split.py). Tên phase trong notebook và tên file `.py` đã được đồng bộ theo cùng một số thứ tự `phase_02`.

## AI đã hỗ trợ gì

AI phát hiện file có đuôi .xls nhưng thực tế cần đọc bằng sep="\t". AI cũng đề xuất split sớm để tránh data leakage trước EDA, cleaning và preprocessing.

## Script thực hiện gì

- Đọc raw dataset bằng pandas.
- Kiểm tra schema cơ bản và unique customer ID.
- Chia dữ liệu theo tỉ lệ 80/10/10 với random seed cố định.
- Tạo train_df, val_df, test_df cho toàn pipeline.

## Input chính

- marketing_campaign.xls

## Output chính

- df_raw
- train_df
- val_df
- test_df
- Split metadata

## Ghi chú trình bày

Điểm quan trọng nhất là validation/test không bị dùng để fit preprocessing hay ra quyết định trong EDA.

## Contact

- Name: Võ Anh Nhật
- Phone number: 0335052899
- Email: voanhnhat1612@gmail.com
- University: Ho Chi Minh city University of Transport
- Major: Frontend Developer and Data Science

