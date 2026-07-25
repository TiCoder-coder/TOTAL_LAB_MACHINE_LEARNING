# Working with AI - Phase 5: Data Cleaning and Marketing Feature Engineering

## Mục tiêu của phase

Làm sạch dữ liệu và tạo feature kinh doanh như Age, Customer_For, TotalSpent, TotalPurchases, Children, Family_Size, Education_Group và Marital_Group.

## Script tương ứng

Phase 5 được thực thi trong [processing_own_phase/phase_05_preprocessing_data.py](../processing_own_phase/phase_05_preprocessing_data.py). Tên phase trong notebook và tên file `.py` đã được đồng bộ theo cùng một số thứ tự `phase_05`.

## AI đã hỗ trợ gì

AI hỗ trợ sắp xếp output theo đúng quy trình DATA PROCESSING -> FEATURE ENGINEERING, đồng thời giữ lại bảng dictionary giải thích feature.

## Script thực hiện gì

- Parse ngày Dt_Customer.
- Impute/cap các giá trị bất thường theo train statistics.
- Tạo feature tổng hợp từ spending, purchase và household information.
- Chuẩn hóa nhóm Education/Marital_Status thành nhóm dễ hiểu hơn.
- Áp dụng cùng logic cho train/validation/test.

## Input chính

- train_df
- val_df
- test_df

## Output chính

- train_fe
- val_fe
- test_fe
- Feature dictionary
- Before/after cleaning visualizations

## Ghi chú trình bày

Đây là phase biến dữ liệu raw thành dữ liệu có ý nghĩa kinh doanh trước khi chọn feature clustering.

## Contact

- Name: Võ Anh Nhật
- Phone number: 0335052899
- Email: voanhnhat1612@gmail.com
- University: Ho Chi Minh city University of Transport
- Major: Frontend Developer and Data Science

