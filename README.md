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

<p align="center">
  <img src="docs/images/ui_overview.png" alt="Tổng quan giao diện SignAI Studio" width="92%"/>
  <br/>
  <em>Giao diện tổng quan 5 phân vùng chức năng của ứng dụng SignAI Studio chạy thời gian thực trên trình duyệt.</em>
</p>

---

## 📑 Mục Lục

- [✨ Tính năng nổi bật](#-tính-năng-nổi-bật)
- [🏗️ Kiến trúc hệ thống & Trích xuất đặc trưng 279D](#️-kiến-trúc-hệ-thống--trích-xuất-đặc-trưng-279d)
- [📸 Ảnh minh họa Demo chương trình](#-ảnh-minh-họa-demo-chương-trình)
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

## 🏗️ Kiến trúc hệ thống & Trích xuất đặc trưng 279D

Hệ thống được tổ chức theo mô hình đường ống đa tầng gồm nhánh **Ký hiệu Tĩnh** và nhánh **Ký hiệu Động theo chuỗi thời gian**:

<p align="center">
  <img src="docs/images/system_architecture.png" alt="Kiến trúc tổng thể hệ thống SignAI Studio" width="90%"/>
  <br/>
  <em>Kiến trúc tổng thể hệ thống nhận diện ngôn ngữ ký hiệu SignAI Studio.</em>
</p>

Vector đặc trưng **279 chiều** (`training/sign_features.py` & `js/signModel.js`) kết hợp đồng thời hình thái bàn tay và động học chuyển động trong cửa sổ `1.2s` (`16 khung hình chuẩn hóa`):

<p align="center">
  <img src="docs/images/feature_279d.png" alt="Sơ đồ trích xuất vector đặc trưng 279 chiều" width="90%"/>
  <br/>
  <em>Cấu trúc trích xuất vector đặc trưng Không gian – Thời gian 279 chiều (SignAI-SeqMLP-v2).</em>
</p>

---

## 📸 Ảnh minh họa Demo chương trình

### 1. Nhận diện Ký hiệu Tĩnh & Đồ thị 21 khớp xương 3D (`Tôi yêu bạn! — ILY`)
<p align="center">
  <img src="docs/images/demo_static_ily.png" alt="Demo nhận diện cử chỉ tĩnh Tôi yêu bạn" width="88%"/>
</p>

### 2. Chế độ Đánh vần Chữ cái tĩnh (`A–Z`)
<p align="center">
  <img src="docs/images/demo_alphabet.png" alt="Demo chế độ đánh vần chữ cái A-Z" width="88%"/>
</p>

### 3. Nhận diện Ký hiệu Động theo chuỗi thời gian (`Xin chào!`, `Không!`, `Xin lỗi!`)
<table>
  <tr>
    <td width="50%" align="center">
      <img src="docs/images/demo_dynamic_wave.png" alt="Demo nhận diện động Xin chào"/>
      <br/><sub><b>Xin chào! (XIN_CHAO)</b> — Quỹ đạo vẫy ngang ΔX (98%)</sub>
    </td>
    <td width="50%" align="center">
      <img src="docs/images/demo_dynamic_no_sorry.png" alt="Demo nhận diện động Không và Xin lỗi"/>
      <br/><sub><b>Không! (KHONG) & Xin lỗi! (XIN_LOI)</b> — Lắc ngón trỏ (99%)</sub>
    </td>
  </tr>
</table>

### 4. Tự động ghép câu hội thoại, Đánh vần tên riêng & Phát âm tiếng Việt (TTS)
<table>
  <tr>
    <td width="50%" align="center">
      <img src="docs/images/demo_sentence_spelling.png" alt="Demo tự động ghép câu và đánh vần tên riêng"/>
      <br/><sub><b>Ghép câu & Đánh vần tên riêng:</b> "Xin chào! Tên tôi là Hieu."</sub>
    </td>
    <td width="50%" align="center">
      <img src="docs/images/demo_tts_settings.png" alt="Demo chuyển văn bản thành giọng nói tiếng Việt"/>
      <br/><sub><b>Web Speech API (vi-VN)</b> & Bảng cài đặt thông số AI</sub>
    </td>
  </tr>
</table>

### 5. Công cụ thu thập dữ liệu tập huấn luyện (`training/collect_data.py`)
<p align="center">
  <img src="docs/images/demo_collector.png" alt="Công cụ thu thập dữ liệu OpenCV HUD" width="88%"/>
  <br/>
  <em>Công cụ thu thập chuỗi 16 frames / 1.2 giây trên nền OpenCV & MediaPipe Hands.</em>
</p>

---

## 📊 Đánh giá mô hình AI

Mô hình **Deep MLP `(256 → 128 → 64)`** huấn luyện trên **624 chuỗi cử chỉ gốc** (nhân lên **3.744 chuỗi** nhờ tăng cường dữ liệu 5 chiều: *Scale Jitter, 2D Rotation, Translation Shift, Temporal Speed Warping, Gaussian Noise*) đạt **Validation Accuracy = 98.40%**, với **F1-Score = 100%** trên toàn bộ các hành động đã huấn luyện (`XIN_CHAO`, `XIN_LOI`, `KHONG`, `TOI_YEU_BAN`).

<table>
  <tr>
    <td width="52%" align="center">
      <img src="docs/images/training_history.png" alt="Biểu đồ hội tụ Loss và Accuracy"/>
      <br/><sub>Biểu đồ hội tụ hàm mất mát (Loss) và độ chính xác (Accuracy)</sub>
    </td>
    <td width="48%" align="center">
      <img src="docs/images/confusion_matrix.png" alt="Ma trận nhầm lẫn Confusion Matrix"/>
      <br/><sub>Ma trận nhầm lẫn (Confusion Matrix) trên tập kiểm thử</sub>
    </td>
  </tr>
</table>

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
├── training/
│   ├── sign_features.py        # Trích xuất vector 279D, nội suy 16 frames & Augment 5D
│   ├── collect_data.py         # Công cụ thu thập dữ liệu cử chỉ qua Webcam (OpenCV)
│   ├── train_model.py          # Huấn luyện MLPClassifier & xuất JSON + Biểu đồ
│   ├── dataset_seq.npz         # Tập dữ liệu chuỗi thời gian 16x63
│   ├── training_history.png    # Biểu đồ quá trình huấn luyện
│   └── confusion_matrix.png    # Ma trận nhầm lẫn
└── docs/
    └── images/                 # Bộ ảnh minh họa giao diện, demo và sơ đồ kiến trúc
```

---

## 🚀 Hướng dẫn cài đặt và chạy dự án

### Chạy ứng dụng Web (Nhận diện thời gian thực)

Không cần cài đặt thư viện phức tạp cho trình duyệt — chỉ cần khởi chạy một HTTP server cục bộ:

```bash
# 1. Clone repository
git clone https://github.com/anton-hoang/sign-language-translator.git
cd sign-language-translator

# 2. Khởi chạy máy chủ Web cục bộ bằng Python
python -m http.server 8080
```

Sau đó mở trình duyệt **Google Chrome** hoặc **Microsoft Edge** tại địa chỉ:  
👉 `http://localhost:8080` và nhấn **Bật Camera** để trải nghiệm.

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
