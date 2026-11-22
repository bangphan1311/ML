# Ensemble GLM và CatBoost

Kết hợp 65% Global Residual GLM và 35% CatBoost bằng weighted logit blending.

OOF ROC-AUC: `0.9500839506`. OOF Average Precision: `0.5276812838`.
Đây là điểm OOF của phương án đã chọn; tỷ lệ 65:35 được chọn trên các OOF này.

## Chạy trên Kaggle

1. Import `final_glm_catboost_65_35.ipynb`.
2. Thêm dataset [ml-toan-data-v1](https://www.kaggle.com/datasets/bangphan1311/ml-toan-data-v1).
3. Upload `ensemble_65_35_models.zip` làm một Dataset và thêm vào Input.
4. Chọn CPU và chạy Run All.

Notebook gồm 17 cell code. Các cell nạp model đã chốt, tạo 36 digit keys, áp dụng 108 đặc trưng conditional residual, tính dự đoán GLM và CatBoost, rồi blend theo tỷ lệ 65:35. Các bảng mã hóa được lưu sẵn trong ZIP model.

Notebook tính lại OOF và xuất file nộp:

`/kaggle/working/final_glm_catboost_65_35/submission_glm_catboost_logit035.csv`

Phiên bản model: LightGBM `4.6.0`, CatBoost `1.2.10`.
