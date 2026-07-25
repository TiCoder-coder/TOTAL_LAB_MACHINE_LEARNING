# Working with AI - Phase 14: Bias-Variance Diagnostics for K Choice

## Mục tiêu của phase

Đánh giá K đã chọn theo góc nhìn underfitting/overfitting thông qua metric quality và cluster size imbalance.

## Script tương ứng

Phase 14 được thực thi trong [processing_own_phase/phase_14_bias_variance_diagnostics.py](../processing_own_phase/phase_14_bias_variance_diagnostics.py). Tên phase trong notebook và tên file `.py` đã được đồng bộ theo cùng một số thứ tự `phase_14`.

## AI đã hỗ trợ gì

AI bổ sung góc nhìn bias-variance để lựa chọn K không bị quá thô hoặc quá vụn.

## Script thực hiện gì

- So sánh K thấp/cao quanh FINAL_K.
- Tính proxy bias và proxy variance.
- Tạo bảng cảnh báo nếu cluster quá mất cân bằng.
- Vẽ diagnostic plots.

## Input chính

- K search results
- FINAL_K

## Output chính

- Bias-variance diagnostic table
- K risk summary

## Ghi chú trình bày

Khi trình bày, giải thích K quá nhỏ gây underfit, K quá lớn dễ chia cụm vụn và khó dùng kinh doanh.

## Contact

- Name: Võ Anh Nhật
- Phone number: 0335052899
- Email: voanhnhat1612@gmail.com
- University: Ho Chi Minh city University of Transport
- Major: Frontend Developer and Data Science

