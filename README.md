<div align="center">

<img src="website/assets/logo-mark.svg" width="72" alt="VKU Healthy logo"/>

# VKU Healthy

**Ứng dụng Đa nền tảng Theo dõi Sức khỏe Offline-First tích hợp On-Device Machine Learning (TFLite), Google ML Kit & Trợ lý AI Vita**

[![Flutter](https://img.shields.io/badge/Flutter-3.x-02569B?style=flat-square&logo=flutter&logoColor=white)](https://flutter.dev)
[![Dart](https://img.shields.io/badge/Dart-3.12-0175C2?style=flat-square&logo=dart&logoColor=white)](https://dart.dev)
[![Machine Learning](https://img.shields.io/badge/On--Device_ML-TFLite_%2B_MLP-FF6F00?style=flat-square&logo=tensorflow&logoColor=white)](ml_training/VKU_Healthy_ML_Training.ipynb)
[![Supabase](https://img.shields.io/badge/Backend-Supabase-3ECF8E?style=flat-square&logo=supabase&logoColor=white)](https://supabase.com)

[Tính năng](#tính-năng-chính) · [Machine Learning On-Device](#on-device-machine-learning-pipeline) · [Kiến trúc Clean Architecture](#kiến-trúc-hệ-thống) · [Cài đặt & Chạy](#cài-đặt--chạy-dự-án) · [Kiểm thử tự động](#kiểm-thử-tự-động)

</div>

---

## Tổng quan

**VKU Healthy** là ứng dụng chăm sóc sức khỏe và thể chất đa nền tảng (Android, iOS) được thiết kế theo triết lý **Offline-First** và kiến trúc **Clean Architecture**. Mọi nhật ký sức khỏe của người dùng được lưu tức thì xuống cơ sở dữ liệu cục bộ trên thiết bị (**Isar** và **Drift/SQLite**) và đồng bộ tự động hai chiều lên **Supabase** ngay khi có kết nối mạng.

Điểm nhấn công nghệ của **VKU Healthy** là sự kết hợp lai (Hybrid AI/ML) giữa:
1. **On-Device Machine Learning (`assets/ml/*.tflite` & Dart Neural Inference Engine):** Chạy suy luận mạng nơ-ron đa tầng (MLP) và hồi quy Ridge trực tiếp trên thiết bị với độ trễ `< 5 ms`, hoạt động **100% Offline** không phụ thuộc Internet.
2. **Google ML Kit On-Device:** Quét mã vạch sản phẩm (`google_mlkit_barcode_scanning`) và nhận dạng ký tự quang học bảng thành phần dinh dưỡng (`google_mlkit_text_recognition`).
3. **Cloud Vision & LLM có kiểm soát (Vita AI):** Nhận diện thực phẩm đa món và tư vấn dinh dưỡng qua Supabase Edge Functions (chuỗi dự phòng Gemini → Groq đối chiếu CSDL chuẩn USDA FoodData Central).

---

## Tính năng chính

| Phân hệ | Mô tả chi tiết |
| :--- | :--- |
| **ML Health Lab (On-Device ML)** | Suy luận mạng nơ-ron ngoại tuyến: dự đoán điểm **Sẵn sàng cơ thể (Readiness Score 0–100)**, phân loại **4 mức nguy cơ Stress/Burnout** kèm giải thích đóng góp đặc trưng (Feature Attribution), dự báo xu hướng cân nặng 7 ngày và **phân loại ảnh món ăn Việt Nam & Healthy 100% Offline**. |
| **Vận động & GPS (Activity)** | Theo dõi chạy bộ, đi bộ, đạp xe, leo núi trên bản đồ Mapbox (hỗ trợ bản đồ ngoại tuyến), đồng hồ tập luyện Gym/Yoga/HIIT chạy nền, huấn luyện viên giọng nói (TTS) và kết nối đai nhịp tim BLE. |
| **Dinh dưỡng (Food Scanner)** | Quét ảnh bữa ăn bằng Cloud AI + tự động chuyển sang **On-Device ML Classifier** khi mất mạng; quét Barcode (Open Food Facts); đọc nhãn OCR dinh dưỡng; lập thực đơn AI có món thay thế. |
| **Nước, Giấc ngủ, Cân nặng** | Ghi nhật ký một chạm, tự động ước tính thời lượng ngủ, đồng bộ dữ liệu với Google Health Connect & Apple Health. |
| **Tâm trạng & Screen Time** | Theo dõi cảm xúc hằng ngày, thống kê thời gian dùng màn hình và phát hiện các tác nhân gây căng thẳng. |
| **Vita (AI Health Coach)** | Trò chuyện sức khỏe ngữ cảnh hóa theo dữ liệu thực của người dùng với cơ chế kiểm soát quyền riêng tư (AI Consent) và giới hạn tần suất (Rate Limiting). |
| **Arena & Gamification** | Hệ thống điểm, 20 cấp độ, chuỗi ngày liên tiếp (Streaks) có ngày nghỉ bảo vệ, 32 huy hiệu 3D, thử thách bạn bè và bảng xếp hạng tính điểm chống gian lận từ phía Server (Postgres RPC). |

---

## On-Device Machine Learning Pipeline

Toàn bộ mã nguồn huấn luyện, tạo tập dữ liệu đặc trưng, kiểm định chéo và xuất mô hình TFLite nằm tại thư mục [`ml_training/`](ml_training/):
- Notebook huấn luyện & biểu đồ đánh giá: [`ml_training/VKU_Healthy_ML_Training.ipynb`](ml_training/VKU_Healthy_ML_Training.ipynb)
- Script huấn luyện tái lập: [`ml_training/train_vku_ml_models.py`](ml_training/train_vku_ml_models.py)
- Tệp mô hình nhúng trong ứng dụng: `assets/ml/vku_health_readiness.tflite`, `assets/ml/vku_food_classifier.tflite`, `assets/ml/vku_ml_models.json`

### Kết quả thực nghiệm trên tập Kiểm thử độc lập (20% Hold-out Test Set)

| Mô hình | Kiến trúc | Đầu vào | Độ chính xác / Sai số | Dung lượng TFLite |
| :--- | :--- | :--- | :--- | :--- |
| **Health Readiness & Stress Classifier** | MLP `10 → 24 (ReLU) → 12 (ReLU) → 4 (Softmax)` | 10 chỉ số sinh học & hành vi | **Accuracy: 86.44%** · **Macro F1: 86.28%** | `2.69 KB` |
| **Readiness Score Regressor** | MLP `10 → 16 (ReLU) → 1 (Linear)` | 10 chỉ số sinh học chuẩn hóa Z-score | **MAE: 3.16 pts** · **R²: 0.9332** | Nhúng chung bundle |
| **Visual Food Classifier (12 món)** | MLP `24 → 48 (ReLU) → 24 (ReLU) → 12 (Softmax)` | 24 đặc trưng HSV + Spatial Plating + Sobel Edge | **Accuracy: 98.12%** · **Macro F1: 98.12%** | `10.86 KB` |
| **7-Day Weight & Energy Forecaster** | Ridge Regression (`L2 = 1.0`) | 7 biến nhân trắc & tiêu hao TDEE | **MAE: 0.033 kg** · **R²: 0.9926** | Nhúng chung bundle |

---

## Kiến trúc hệ thống

Mỗi tính năng trong `lib/features/<feature>/` tuân thủ nghiêm ngặt 3 tầng **Clean Architecture**: `domain` (Entities, Repository Contracts, Use Cases), `data` (DTOs, Local/Remote DataSources, ML Engine, Repository Implementations) và `presentation` (BLoC/Cubits, Pages, Widgets).

```mermaid
graph TD
    subgraph App["VKU Healthy Flutter App (Clean Architecture)"]
        UI["Pages & Adaptive Widgets"]
        State["Cubits / Blocs (flutter_bloc)"]
        Domain["Use Cases & Entities (dartz Either)"]
        Repos["Repository Implementations"]
        UI --> State --> Domain --> Repos
    end

    subgraph OnDevice["On-Device Storage & Edge ML"]
        ML["On-Device ML Engine (TFLite / MLP + ML Kit OCR & Barcode)"]
        Isar[("Isar DB: meals, water, sleep, weight, plans")]
        Drift[("Drift SQLite: workouts & GPS routes")]
        Queue["SyncService & PendingWrites Queue"]
    end

    subgraph Cloud["Supabase Cloud Backend"]
        PG[("PostgreSQL + Row Level Security")]
        RPC["Security Definer RPCs: Arena scoring, challenges"]
        Edge["Deno Edge Functions: scan-food, vita-chat, diet-plan"]
        LLM["Gemini Vision/LLM + Groq Fallback + USDA FDC"]
    end

    Repos --> ML
    Repos --> Isar
    Repos --> Drift
    Isar --> Queue
    Drift --> Queue
    Queue --> PG
    Repos --> RPC
    Repos --> Edge --> LLM
```

---

## Cấu trúc thư mục

```text
UngDungDaNenTang/
├── assets/ml/         # Tệp mô hình .tflite và trọng số mạng nơ-ron nhúng trên thiết bị
├── ml_training/       # Pipeline Python huấn luyện ML, Jupyter Notebook & biểu đồ Confusion Matrix
├── lib/
│   ├── core/          # Theme tokens, Adaptive Widgets, GoRouter, GetIt DI, Isar/Drift, SyncService
│   └── features/      # Các phân hệ Clean Architecture (ml_insights, food_scanner, vita, activity_tracking...)
├── android/           # Native Kotlin: Home Screen Widgets, Usage Stats, Foreground Service
├── ios/               # Cấu hình iOS Runner, HealthKit entitlements, PrivacyInfo
├── supabase/
│   ├── migrations/    # Schema PostgreSQL, RLS policies, RPCs & pg_cron
│   └── functions/     # Supabase Edge Functions (TypeScript/Deno)
└── test/              # Bộ kiểm thử tự động: Unit, Widget, Responsive Layout & Offline Sync Flows
```

---

## Cài đặt & Chạy dự án

```bash
git clone https://github.com/meomeohuhu/UngDungDaNenTang.git
cd UngDungDaNenTang
flutter pub get

# Tạo file cấu hình môi trường và sinh mã nguồn Isar / Drift / Envied
cp .env.example .env
dart run build_runner build --delete-conflicting-outputs

# Chạy ứng dụng
flutter run
```

### Huấn luyện lại mô hình Machine Learning (Tùy chọn)

```bash
pip install -r ml_training/requirements.txt
python ml_training/train_vku_ml_models.py
```

---

## Kiểm thử tự động

```bash
# Phân tích tĩnh toàn bộ mã nguồn
dart analyze lib test

# Chạy toàn bộ Unit, Widget, Responsive Layout & On-Device ML Tests
flutter test

# Kiểm thử riêng phân hệ Machine Learning On-Device
flutter test test/features/ml_insights
```
