# VKU Healthy — Machine Learning Training & TFLite Export (`ml_training/`)

Thư mục này chứa toàn bộ pipeline huấn luyện mô hình Machine Learning, đánh giá thực nghiệm và xuất tệp trọng số On-Device (`.tflite` & `.json`) phục vụ suy luận ngoại tuyến (`< 5ms`, 100% Offline) trong ứng dụng **VKU Healthy**.

## Kiến trúc 3 Mô hình Học máy

1. **Health Readiness & Stress/Burnout Neural Network (`vku_health_readiness.tflite`)**
   - **Đầu vào (10 đặc trưng sinh học chuẩn hóa Z-score):** Giấc ngủ đêm qua, trung bình giấc ngủ 7 ngày, độ ổn định giấc ngủ, tỷ lệ bù nước, mức độ tuân thủ mục tiêu Calo, tỷ lệ bước chân, tỷ lệ phút vận động tích cực tuần (chuẩn WHO 150 phút), số giờ dùng màn hình, độ đều đặn bữa ăn, độ lệch BMI.
   - **Kiến trúc:** Multi-Layer Perceptron `10 -> 24 (ReLU) -> 12 (ReLU) -> 4 (Softmax)` kết hợp nhánh hồi quy điểm Sẵn sàng cơ thể `10 -> 16 (ReLU) -> 1` (`0 - 100` điểm).
   - **Đầu ra:** 4 phân lớp (`Optimal Readiness`, `Balanced`, `Mild Fatigue`, `High Burnout Risk`), xác suất từng lớp, điểm Readiness và giải thích mức đóng góp từng biến (Feature Attribution).

2. **On-Device Visual Food Classifier (`vku_food_classifier.tflite`)**
   - **Đầu vào (24 đặc trưng thị giác trích xuất trực tiếp từ ảnh món ăn):** 8-bin Hue Histogram + 4-bin Saturation Histogram + 4-bin Value Histogram + 6 đặc trưng không gian màu vùng trung tâm/viền đĩa ăn (Spatial Center-Border RGB) + 2 đặc trưng mật độ cạnh biên & độ tương phản kết cấu.
   - **Kiến trúc:** Multi-Layer Perceptron `24 -> 48 (ReLU) -> 24 (ReLU) -> 12 (Softmax)`.
   - **Đầu ra:** Top-K dự đoán trên 12 món ăn Việt Nam & Healthy phổ biến (*Phở bò, Cơm tấm sườn nướng, Bánh mì thịt, Bún bò Huế, Gỏi cuốn tôm thịt, Salad ức gà, Cá hồi áp chảo, Yến mạch trái cây, Trứng ốp la bánh mì, Cơm gà Hội An, Sinh tố bơ, Trái cây tổng hợp*) kèm thông tin dinh dưỡng chuẩn hóa USDA.

3. **7-Day Weight & Metabolic Trend Forecaster (`weight_trend_ridge`)**
   - **Kiến trúc:** Hồi quy Ridge (`L2-regularized Linear Regression`) trên 7 biến nhân trắc học & tiêu hao năng lượng động (Mifflin-St Jeor + Hall's energy balance).
   - **Đầu ra:** Dự báo biến thiên cân nặng 7 ngày tới ($\Delta \text{kg}$) và lượng Calo chênh lệch mỗi ngày.

## Cách chạy lại quá trình huấn luyện

```bash
pip install -r ml_training/requirements.txt
python ml_training/train_vku_ml_models.py
```

Kết quả xuất ra:
- `assets/ml/vku_ml_models.json`, `assets/ml/vku_health_readiness.tflite`, `assets/ml/vku_food_classifier.tflite`
- `ml_training/VKU_Healthy_ML_Training.ipynb` (Jupyter Notebook kèm biểu đồ đánh giá hiển thị trực tiếp trên GitHub)
- `ml_training/reports/` (`training_curves.png`, `confusion_matrix_health.png`, `confusion_matrix_food.png`, `metrics_summary.json`)
