# VKU Healthy — Tổng quan Tính năng & Kiến trúc

## Giới thiệu
**VKU Healthy** là ứng dụng theo dõi sức khỏe và thể chất đa nền tảng (Cross-Platform Flutter) theo triết lý **Offline-First**, tích hợp **On-Device Machine Learning (TFLite / Neural Network)**, **Google ML Kit** và trợ lý sức khỏe thông minh **Vita AI**.

Ứng dụng hỗ trợ sinh viên và người dùng theo dõi toàn diện vận động (GPS & Timer), dinh dưỡng (nhận diện món ăn bằng AI & On-Device ML, quét mã vạch, OCR nhãn dinh dưỡng), lượng nước uống, giấc ngủ, cân nặng, thời gian sử dụng màn hình và mức độ căng thẳng (Stress).

---

## Các nhóm tính năng cốt lõi

### 1. Xác thực & Bảo mật (Auth & Security)
- Đăng nhập bằng Email/Username, xác thực OTP, đăng nhập Google OAuth.
- Lưu phiên đăng nhập mã hóa phần cứng (`SecureSessionStorage` / Keystore), khóa ứng dụng sinh trắc học (Vân tay / Face ID) kèm cờ chống chụp màn hình `FLAG_SECURE`.
- Phân quyền dữ liệu chặt chẽ với Supabase Row Level Security (RLS).

### 2. Theo dõi Vận động & Sức khỏe (Activity & Health Tracking)
- **GPS Workouts:** Đi bộ, chạy bộ, đạp xe, leo núi với bản đồ Mapbox (hỗ trợ tải bản đồ ngoại tuyến), huấn luyện viên giọng nói (TTS) và kết nối cảm biến nhịp tim BLE.
- **Timed Workouts:** Gym, Yoga, HIIT, Bơi lội với bộ đếm thời gian chạy nền (`ForegroundService`).
- **Dinh dưỡng & Quét thực phẩm:**
  - Quét ảnh món ăn qua Cloud AI (Gemini + Groq fallback) đối chiếu CSDL dinh dưỡng chuẩn USDA FoodData Central.
  - **On-Device ML Food Classifier (TFLite):** Phân loại món ăn & ước tính dinh dưỡng trực tiếp trên thiết bị ngay cả khi mất mạng (100% Offline).
  - Quét mã vạch (Google ML Kit Barcode + Open Food Facts) và đọc bảng thành phần dinh dưỡng (Google ML Kit Text Recognition OCR).
- **Nước uống, Giấc ngủ, Cân nặng & Screen Time:** Ghi nhận nhanh một chạm, tự động ước tính giấc ngủ, đồng bộ hai chiều với Google Health Connect / Apple Health.

### 3. Machine Learning On-Device & Vita AI Coach
- **ML Health Lab (On-Device Neural Network / TFLite):**
  - Dự đoán **Chỉ số Sẵn sàng & Phục hồi cơ thể (Readiness & Recovery Score)**, **Phân loại nguy cơ Stress/Burnout** từ đa biến sinh học (giấc ngủ, vận động, nước uống, calo, thời gian màn hình) chạy trực tiếp trên thiết bị dưới 5ms, không cần Internet.
  - **Dự báo xu hướng Cân nặng & Cân bằng Năng lượng 7 ngày tới** bằng mô hình hồi quy học máy trên chuỗi dữ liệu nhật ký người dùng.
  - **Phân loại thực phẩm trực tiếp trên thiết bị (On-Device Visual Food Classifier)** từ đặc trưng ảnh không gian màu & kết cấu.
- **Vita AI Coach:** Tư vấn sức khỏe cá nhân hóa, phân tích tổng hợp và lập thực đơn dinh dưỡng tự động có món thay thế.

### 4. Đồng bộ Ngoại tuyến (Offline-First Sync)
- Lưu trữ cục bộ tốc độ cao với **Isar** (nhật ký dinh dưỡng, nước, ngủ, cân nặng, thực đơn) và **Drift / SQLite** (phiên tập luyện & tọa độ GPS).
- Hàng đợi `PendingWrites` và `SyncService` tự động đồng bộ tăng dần theo con trỏ `(updated_at, id)` và giải quyết xung đột đa thiết bị khi có mạng trở lại.

### 5. Arena & Gamification
- Hệ thống điểm thưởng, 20 cấp độ, chuỗi ngày liên tiếp (Streaks) kèm ngày nghỉ bảo vệ chuỗi, 32 huy hiệu 3D, thử thách bạn bè và bảng xếp hạng cộng đồng xử lý chống gian lận từ phía Server (Postgres RPC).

---

## Công nghệ sử dụng (Tech Stack)
- **Frontend:** Flutter (Dart 3.12), Clean Architecture (`data` / `domain` / `presentation`), `flutter_bloc` (BLoC/Cubit), `get_it`, `go_router`, `dartz`.
- **On-Device AI & ML:** Mô hình TFLite & Dart Neural Inference Engine (`ml_training/` Python TensorFlow/Scikit-learn pipeline), Google ML Kit (Barcode Scanning, Text Recognition OCR).
- **Cloud AI & Backend:** Supabase (Auth, PostgreSQL + RLS, Edge Functions Deno/TypeScript, Storage, Realtime, `pg_cron`), Google Gemini & Groq Vision/LLM, USDA FoodData Central.
- **Local Storage:** Isar Database, Drift (SQLite), SharedPreferences, Flutter Secure Storage.
- **CI/CD & Testing:** GitHub Actions Automated Lint, Unit/Widget/Flow Tests & Release APK Build.
