# 🤟 SignAI Studio — Hệ Thống Nhận Diện Ngôn Ngữ Ký Hiệu & Chuyển Đổi Sang Văn Bản, Giọng Nói

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![JavaScript](https://img.shields.io/badge/JavaScript-ES6%20Modules-F7DF1E?logo=javascript&logoColor=black)](https://developer.mozilla.org/en-US/docs/Web/JavaScript)
[![MediaPipe](https://img.shields.io/badge/MediaPipe-Hands%2021%203D%20Landmarks-0097A7)](https://developers.google.com/mediapipe)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-SeqMLP%20279D-F7931E?logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![Accuracy](https://img.shields.io/badge/Validation%20Accuracy-98.40%25-10B981)](#đánh-giá-mô-hình-ai)
[![FPS](https://img.shields.io/badge/Realtime-30--60%20FPS-6366F1)](#tính-năng-nổi-bật)

> **Đồ án môn học Trí tuệ nhân tạo — Trường Đại học Kiến trúc Đà Nẵng (Khoa Công nghệ Thông tin)**  
> **Giảng viên hướng dẫn:** TS. Nguyễn Hà Huy Cường  
> **Sinh viên thực hiện:** Đỗ Hiếu & Hoàng Tuấn Anh  

**SignAI Studio** là ứng dụng Web AI hoạt động hoàn toàn theo thời gian thực (**30–60 FPS**) ngay trên trình duyệt, sử dụng **MediaPipe Hands** trích xuất **21 điểm mốc khớp bàn tay 3D** kết hợp mạng nơ-ron đa tầng xử lý chuỗi Không gian – Thời gian (**Spatio-Temporal Sequence MLP 279 chiều — `SignAI-SeqMLP-v2`**) và giải tích hình học góc khớp 3D để nhận diện đồng thời **26 chữ cái đánh vần (A–Z)** lẫn các **cử chỉ giao tiếp động/tĩnh tiếng Việt**, tự động ghép câu, đánh vần tên riêng và phát âm qua **Web Speech API (`vi-VN`)**.

---

## 📑 Mục Lục

- [✨ Tính năng nổi bật](#-tính-năng-nổi-bật)
- [🏗️ Kiến trúc hệ thống & Đặc trưng 279D](#️-kiến-trúc-hệ-thống--đặc-trưng-279d)
- [📊 Đánh giá mô hình AI](#-đánh-giá-mô-hình-ai)
- [📁 Cấu trúc thư mục](#-cấu-trúc-thư-mục)
- [🚀 Hướng dẫn cài đặt và chạy dự án](#-hướng-dẫn-cài-đặt-và-chạy-dự-án)
- [🧠 Thu thập dữ liệu và huấn luyện lại mô hình](#-thu-thập-dữ-liệu-và-huấn-luyện-lại-mô-hình)
- [🛠️ Công nghệ sử dụng](#️-công-nghệ-sử-dụng)

---

## ✨ Tính năng nổi bật

- **Nhận diện thời gian thực tại trình duyệt (Zero Backend Latency):** Toàn bộ quá trình suy luận mạng Deep MLP chạy trực tiếp trên JavaScript ES6 với tốc độ **30–60 FPS** và độ trễ `< 1.5 ms`, không gửi video lên máy chủ.
- **Nhận diện Ký hiệu Động theo chuỗi 1.2 giây (`SignAI-SeqMLP-v2`):** Nội suy tuyến tính chuỗi thời gian (`1200 ms → 16 frames`), đồng bộ hệ trục gương (`mirror_x = true`), trích xuất vector đặc trưng **279 chiều** phân biệt chính xác các cử chỉ giao tiếp như *Xin chào*, *Xin lỗi*, *Cảm ơn bạn*, *Tên tôi là...*, *Tôi cần giúp đỡ*, *Không*, *Tôi yêu bạn*, *Tạm biệt*, *Tốt lắm*.
- **Nhận diện 26 Chữ cái tĩnh (A–Z):** Kết hợp giải tích hình học góc khớp 3D của 5 ngón tay và trọng số Deep MLP.
- **Chống nhiễu & chống lặp 3 lớp:** Bộ lọc làm mượt xác suất **EMA** ($\alpha = 0.45$), kiểm định biên độ tự tin (`Margin ≥ 0.12`), chuỗi đồng thuận (`Streak Gate`) và bộ đếm giữ cử chỉ **Hold Timer (900 ms)** kèm **Cooldown**.
- **Tự động ghép câu & Đánh vần tên riêng:** Máy trạng thái `TextBuilder` tự động ghép chữ cái sau hành động *"Tên tôi là..."* (ví dụ: `H → I → E → U` thành `"Tên tôi là Hieu"`).
- **Chuyển văn bản thành giọng nói tiếng Việt (`vi-VN`):** Tích hợp **Web Speech API** hỗ trợ *Tự động đọc (Auto-Speak)*, tùy chỉnh tốc độ đọc và cao độ giọng nói.

---

## 🏗️ Kiến trúc hệ thống & Đặc trưng 279D

Luồng xử lý thời gian thực của hệ thống:

```text
Webcam (30-60 FPS)
   └──▶ MediaPipe Hands (21 Landmarks 3D)
           └──▶ Đồng bộ gương Mirror-X & Chuẩn hóa cổ tay / lòng bàn tay
                   ├──▶ Nhánh Ký hiệu Tĩnh (Deep MLP + Giải tích góc khớp A–Z)
                   └──▶ Nhánh Ký hiệu Động (Cửa sổ 1.2s → 16 frames → Vector 279D → SeqMLP)
                           └──▶ Lọc mượt EMA + Margin/Streak + Hold Timer
                                   └──▶ Ghép câu / Đánh vần tên riêng (TextBuilder)
                                           └──▶ Phát âm tiếng Việt (Web Speech API vi-VN)
```

Vector đặc trưng **279 chiều** (`training/sign_features.py` & `js/signModel.js`) gồm:
- **252 chiều hình thái chuỗi (`4 × 63`):** Mean Pose, Std Pose, Delta Pose (cuối − đầu) và Mean Velocity Pose qua 16 khung hình chuẩn hóa.
- **21 chiều động học quỹ đạo toàn cục:** Độ dịch chuyển ròng, biên độ quét (`max − min`), độ lệch chuẩn vị trí, vận tốc trung bình/cực đại, gia tốc và số lần đảo chiều vận tốc trục X/Y của cổ tay và đầu ngón trỏ.
- **6 chiều góc khớp khung trung tâm:** Các góc gập và góc tách kẽ ngón tay tại khung hình giữa chuỗi.

---

## 📊 Đánh giá mô hình AI

- **Kiến trúc mạng:** Deep MLP `279 → 256 → 128 → 64 → Softmax` (`ReLU`, `Adam`, `L2 alpha = 0.0008`).
- **Tập dữ liệu:** 624 chuỗi cử chỉ gốc thuộc 17 lớp, mở rộng lên **3.744 chuỗi** nhờ tăng cường dữ liệu 5 chiều (*Scale Jitter, 2D Rotation, Translation Shift, Temporal Speed Warping, Gaussian Noise*).
- **Kết quả kiểm thử:**
  - **Validation Accuracy:** `98.40%`
  - **F1-Score trên các hành động cốt lõi (`XIN_CHAO`, `XIN_LOI`, `KHONG`, `TOI_YEU_BAN`):** `100%`

---

## 📁 Cấu trúc thư mục

```text
sign-language-translator/
├── index.html                  # Giao diện chính của ứng dụng Web SignAI Studio
├── css/
│   └── style.css               # Hệ thống định dạng Dark-mode, HUD & Animation
├── js/
│   ├── app.js                  # Bộ điều phối trung tâm (Main Controller & UI Loop)
│   ├── handTracker.js          # Kết nối Webcam & MediaPipe Hands (21 Landmarks 3D)
│   ├── signModel.js            # Engine suy luận mạng Deep MLP 279D & 63D trên JS
│   ├── gestureClassifier.js    # Bộ phân loại 26 chữ cái tĩnh A–Z (Góc khớp + MLP)
│   ├── actionRecognizer.js     # Bộ nhận diện hành động chuỗi 1.2s + Lọc mượt EMA
│   ├── textBuilder.js          # Máy trạng thái ghép câu & đánh vần tên riêng
│   └── speechSynthesis.js      # Module tổng hợp giọng nói tiếng Việt (Web Speech API)
├── model/
│   └── trained_mlp.json        # Trọng số mạng Deep MLP đã huấn luyện (98.40% Acc)
└── training/
    ├── sign_features.py        # Trích xuất vector 279D, nội suy 16 frames & Augment 5D
    ├── collect_data.py         # Công cụ thu thập dữ liệu cử chỉ qua Webcam (OpenCV)
    ├── train_model.py          # Huấn luyện MLPClassifier & xuất JSON + Biểu đồ
    ├── dataset_seq.npz         # Tập dữ liệu chuỗi thời gian 16x63
    ├── training_history.png    # Biểu đồ quá trình huấn luyện
    └── confusion_matrix.png    # Ma trận nhầm lẫn
```

---

## 🚀 Hướng dẫn cài đặt và chạy dự án

Không cần cài đặt thư viện phức tạp cho trình duyệt — chỉ cần khởi chạy một HTTP server cục bộ:

```bash
# 1. Clone repository
git clone https://github.com/anton-hoang/sign-language-translator.git
cd sign-language-translator

# 2. Khởi chạy máy chủ Web cục bộ bằng Python
python -m http.server 8080
```

Sau đó mở trình duyệt **Google Chrome** hoặc **Microsoft Edge** tại địa chỉ `http://localhost:8080` và nhấn **Bật Camera** để sử dụng.

---

## 🧠 Thu thập dữ liệu và huấn luyện lại mô hình

Nếu muốn thu thập thêm mẫu cử chỉ mới hoặc mở rộng nhãn hành động:

```bash
# Cài đặt thư viện Python
pip install mediapipe opencv-python numpy scikit-learn matplotlib seaborn

# 1. Thu thập chuỗi dữ liệu 1.2 giây qua Webcam
python training/collect_data.py

# 2. Huấn luyện lại mạng Deep MLP 279D và tự động xuất model/trained_mlp.json
python training/train_model.py
```

---

## 🛠️ Công nghệ sử dụng

| Phân hệ | Công nghệ / Thư viện | Vai trò |
| :--- | :--- | :--- |
| **Thị giác máy tính** | MediaPipe Hands, OpenCV | Phát hiện bàn tay và trích xuất 21 điểm mốc 3D theo thời gian thực |
| **Huấn luyện AI** | Python 3.10+, NumPy, Scikit-Learn | Trích xuất vector 279D, tăng cường dữ liệu 5D, huấn luyện `MLPClassifier` |
| **Trực quan hóa** | Matplotlib, Seaborn | Vẽ biểu đồ Loss/Accuracy và Ma trận nhầm lẫn |
| **Ứng dụng Web** | HTML5 Canvas, CSS3, JavaScript ES6 | Suy luận thời gian thực 30–60 FPS trực tiếp trên trình duyệt |
| **Giọng nói (TTS)** | Web Speech API (`vi-VN`) | Chuyển đổi câu văn bản tiếng Việt sang giọng nói tự nhiên |
