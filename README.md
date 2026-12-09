# Hệ Thống Giám Sát An Toàn Giao Thông Đường Sắt Và Cảnh Báo Xâm Phạm Thời Gian Thực

**RailSafe CV — Phiên Bản Phát Hành: v1.4.0 (Release v1.4.0)**

> Hệ thống giám sát an toàn và cảnh báo xâm phạm hành lang đường ngang đường sắt thời gian thực ứng dụng thị giác máy tính sử dụng mô hình **`YOLO26m` định dạng ONNX (ONNX Runtime)** kết hợp **ByteTrack**, kiểm tra xâm nhập vùng nguy hiểm đa giác ROI bằng **Mặt nạ nhị phân (`Binary Mask Overlap`)**, hỗ trợ đồng thời **Tải video kiểm thử** và **Camera trực tiếp (Webcam / USB / OBS Virtual Camera)** với cơ chế đệm chống trễ (**Zero-Latency Capture**), hộp đen ghi hình sạch và trình phát lại bằng chứng qua lớp phủ siêu dữ liệu (**Spotlight Canvas Overlay**).

---

## Mục lục
1. [Giới thiệu đề tài](#1-giới-thiệu-đề-tài)
2. [Các tính năng trọng tâm](#2-các-tính-năng-trọng-tâm-của-hệ-thống)
3. [Kiến trúc hệ thống (System Pipeline)](#3-kiến-trúc-hệ-thống-system-pipeline)
4. [Cấu trúc thư mục dự án](#4-cấu-trúc-thư-mục-dự-án)
5. [Yêu cầu hệ thống và cài đặt](#5-yêu-cầu-hệ-thống-và-cài-đặt)
6. [Hướng dẫn sử dụng và vận hành hệ thống](#6-hướng-dẫn-sử-dụng-và-vận-hành-hệ-thống)
7. [Hướng dẫn đóng gói ứng dụng (Windows)](#7-hướng-dẫn-đóng-gói-ứng-dụng-windows)
8. [Bảng tham số cấu hình và API hệ thống](#8-bảng-tham-số-cấu-hình-và-api-hệ-thống)
9. [Tác giả và bản quyền](#9-tác-giả-và-bản-quyền)

---

## 1. Giới thiệu đề tài

Đường ngang giao cắt giữa đường sắt và đường bộ là một trong những điểm nóng tiềm ẩn nguy cơ tai nạn giao thông nghiêm trọng nhất trong mạng lưới đường sắt Việt Nam. Đề tài được nghiên cứu và phát triển nhằm cung cấp giải pháp giám sát tự động, thông minh, vận hành liên tục theo thời gian thực (Real-time) để hỗ trợ điều độ viên và nhân viên gác chắn đường sắt:

- **Tự động nhận diện đa đối tượng (5 lớp đường sắt) với `YOLO26m` ONNX:** Nhận diện chính xác 4 lớp chướng ngại vật xâm phạm hành lang an toàn (**Người**, **Ô tô**, **Xe máy**, **Xe tải/Xe buýt**), đồng thời nhận diện **Đoàn tàu hỏa** (`train`) để kích hoạt bộ lọc loại trừ thông minh (không vẽ đè khung, không báo động sai lên tàu và tự động thu hồi trạng thái nếu đầu tàu bị nhận nhầm tạm thời).
- **Tối ưu triển khai bằng ONNX Runtime:** Toàn bộ hệ thống sử dụng duy nhất mô hình **`YOLO26m` định dạng `.onnx`** (`models/yolo26m/model_onnx/yolo26m.onnx`), hỗ trợ tăng tốc GPU thông qua **ONNX Runtime (CUDA / DirectML)** và tự động dự phòng CPU mà không phụ thuộc cấu hình phần cứng phức tạp.
- **Theo dõi quỹ đạo và đo đếm dừng đỗ (ByteTrack & Dwell Time):** Tích hợp giải thuật ByteTrack siêu nhẹ, duy trì định danh (Track ID) bền bỉ khi đối tượng bị che khuất tạm thời.
- **Hai chế độ vận hành chuyên biệt:**
  - *Chế độ "Tàu sắp tới" (`train_approaching`):* Trạng thái nguy cấp, cảnh báo tức thì khi có người hoặc phương tiện đi vào vùng nguy hiểm ($\ge 0.5$ giây xác nhận chống nhiễu).
  - *Chế độ "Không có tàu" (`no_train`):* Giám sát an toàn hành lang đường sắt (phát hiện người nán lại chụp ảnh, xe dừng đỗ hoặc kẹt trên ray), chỉ cảnh báo khi đối tượng ở trong vùng nguy hiểm vượt quá thời gian cài đặt (*Dwell Time*, mặc định `5.0` giây, tùy chỉnh `1–60` giây).
- **Hệ thống âm thanh cảnh báo tự động:** Tự động phát giọng nói cảnh báo tiếng Việt tương ứng với từng chế độ (`tausaptoi.mp3` và `khongcotau.mp3`).
- **Hộp đen bằng chứng và lớp phủ Spotlight:** Ghi hình không phá hủy (Clean Video) kèm tệp siêu dữ liệu JSON đồng bộ từng khung hình, cho phép xem lại từng đối tượng vi phạm với hiệu ứng khoét sáng (Spotlight), làm tối nền xung quanh và tự động tua đến đúng khoảnh khắc xâm phạm.

---

## 2. Các tính năng trọng tâm của hệ thống

### 2.1. Nhận diện và bám vết đa đối tượng thời gian thực
- Sử dụng mô hình **`YOLO26m` (ONNX)** huấn luyện trên tập dữ liệu đường sắt chuẩn 5 lớp (`0: car`, `1: motorcycle`, `2: person`, `3: truck-bus`, `4: train`), tự động ưu tiên GPU rời qua **ONNX Runtime (CUDA / DirectML DXGI)** và dự phòng CPU.
- **4 lớp chướng ngại vật xâm phạm:** `person` (Người), `car` (Ô tô), `motorcycle` (Xe máy), `truck-bus` (Xe tải/Xe buýt) được theo dõi đồng thời và hiển thị nhãn tiếng Việt chuẩn hóa.
- **Bộ lọc tàu hỏa (Train Filter):** Tàu hỏa lưu thông hợp lệ trên ray được tự động loại trừ hoàn toàn: không vẽ khung bounding box đè lên thân tàu, không kích hoạt báo động sai và tự động gỡ trạng thái/nhật ký tạm nếu đầu tàu bị nhận nhầm khi mới tiến vào khung hình.
- **Giải thuật ByteTrack:** Liên kết hộp bao 2 tầng tin cậy kết hợp bộ lọc Kalman Filter (tầng 1 tự đồng bộ theo ngưỡng `conf` người dùng chọn, tầng 2 hạ ngưỡng cứu vết bị che khuất tạm thời), duy trì định danh bền bỉ xuyên suốt khung hình.

### 2.2. Vùng nguy hiểm đa giác tùy biến (Custom Polygon ROI)
- Vẽ trực quan đa giác vùng nguy hiểm trực tiếp trên khung hình giám sát (tối thiểu 3 đỉnh, hỗ trợ **Bỏ điểm cuối**).
- Tọa độ đỉnh được chuẩn hóa về tỷ lệ `(0.0 -> 1.0)` lưu trong `configs/roi.json`, tự động tương thích với mọi độ phân giải camera hoặc video.
- Kiểm tra xâm nhập bằng phương pháp **Mặt nạ nhị phân (`Binary Mask Overlap`)**: tạo mặt nạ `roi_mask` (`0` ngoài ROI, `255` trong ROI) bằng thuật toán quét dòng ngang Scanline (`cv2.fillPoly`), cắt vùng con tương ứng Bounding Box `box_mask = roi_mask[y1:y2, x1:x2]` và kiểm tra `cv2.countNonZero(box_mask) > 0`.

### 2.3. Hai chế độ giám sát đường sắt chuyên biệt
- **Chế độ 1 — Tàu sắp tới (`train_approaching`):** Cảnh báo đỏ và phát âm thanh `tausaptoi.mp3` ngay khi đối tượng ở trong vùng ROI từ `0.5` giây trở lên (lọc nhiễu chớp khung hình).
- **Chế độ 2 — Không có tàu (`no_train`):** Đối tượng đi qua bình thường (chưa vượt ngưỡng *Dwell Time*) hiển thị khung vàng cam đếm giây và không bị tính là vi phạm. Chỉ khi ở trong vùng nguy hiểm vượt quá thời gian cài đặt (mặc định `5.0` giây, tùy chỉnh từ `1` đến `60` giây), hệ thống mới chuyển khung đỏ, phát âm thanh `khongcotau.mp3` và ghi nhận vi phạm.

### 2.4. Cơ chế hộp đen ghi hình (Pre-roll & Post-roll Ring Buffer)
- **Pre-roll Buffer 3 giây:** Bộ đệm xoay vòng (`deque`) liên tục lưu trữ 3 giây khung hình và metadata trước khi sự kiện vi phạm xảy ra.
- **Post-roll Recording 3 giây:** Duy trì ghi thêm 3 giây sau khi đối tượng rời khỏi vùng nguy hiểm để đoạn bằng chứng đầy đủ ngữ cảnh.
- **Dọn dẹp tệp tạm tự động:** Tự động hủy và xóa tệp video tạm nếu phiên ghi không có sự kiện vi phạm hợp lệ nào được xác nhận.
- **Chuyển đổi H.264 bất đồng bộ:** Hàng đợi FFmpeg tuần tự (`-c:v libx264 -preset ultrafast -movflags +faststart`) kèm cân chỉnh FPS thực cho Live Camera, giúp video phát mượt và tua tức thì trên trình duyệt web.

### 2.5. Công nghệ đèn rọi Spotlight và phát lại qua siêu dữ liệu
- **Ghi hình sạch (Non-destructive Recording):** Video `.mp4` lưu trữ giữ nguyên khung hình gốc (chỉ có vùng ROI và timestamp), không vẽ cứng khung bounding box vào video.
- **Đồng bộ siêu dữ liệu JSON:** Từng khung hình lưu tọa độ hộp bao chuẩn hóa, Track ID và nhãn tiếng Việt ra tệp `.json` cùng tên.
- **Khớp nối chính xác sự kiện – video bằng chứng:** Tự động ghép mỗi dòng sự kiện trong nhật ký với tệp video tương ứng dựa trên giao cắt khoảng thời gian (sai số $\pm 2$ giây) kết hợp kiểm tra khớp đúng Track ID trong tệp metadata JSON.
- **Trình phát lại Web Canvas:** Tự động tua đến trước thời điểm vi phạm 1 giây, làm tối nền ~52%, khoét sáng (`destination-out`) và vẽ viền đỏ phát sáng quanh mục tiêu; hỗ trợ chuyển đổi **Đánh dấu đối tượng / Video gốc**, tua `-5s/+5s`, tốc độ `0.5x–2x`, tải MP4 và hiển thị thông báo chờ nếu video đang trong quá trình nén chuẩn H.264.

---

## 3. Kiến trúc hệ thống (System Pipeline)

```mermaid
flowchart TD
    subgraph INPUT ["1. Nguồn dữ liệu đầu vào"]
        CAM["Camera trực tiếp (Webcam / USB / OBS Virtual Camera)"]
        FILE["Tệp video tải lên (MP4 / AVI / MKV / MOV · tối đa 2 GB)"]
        CAP["LiveCameraCapture (Daemon Thread, Buffer=1, Zero-Lag)"]
    end

    subgraph INFERENCE ["2. Suy luận AI & Theo dõi đối tượng"]
        M26["YOLO26m (ONNX Runtime · models/yolo26m/model_onnx/yolo26m.onnx)"]
        BT["ByteTrack Multi-Object Tracker"]
    end

    subgraph EVALUATION ["3. Đánh giá vi phạm hình học và thời gian"]
        TF["Bộ lọc Tàu hỏa (Train Exclusion + Rollback)"]
        ROI["Kiểm tra giao cắt Mặt nạ nhị phân ROI (cv2.fillPoly + countNonZero)"]
        DWELL["Bộ đếm dừng đỗ (Dwell Tracker)"]
        MODE{"Chế độ: Tàu sắp tới vs Không có tàu"}
    end

    subgraph OUTPUT ["4. Xử lý luồng và bằng chứng hộp đen"]
        STREAM["Luồng video trực tiếp"]
        AUDIO["Âm thanh cảnh báo tự động (.mp3)"]
        REC["Ghi video sạch (Clean MP4 + Pre/Post-roll 3s)"]
        META["Xuất tệp siêu dữ liệu đồng bộ (.json)"]
        FFMPEG["Worker FFmpeg H.264 Faststart tuần tự"]
    end

    subgraph DASHBOARD ["5. Giao diện điều khiển Web SPA"]
        LIVE_VIEW["Màn hình Phân tích (Upload Video / Live View & Vẽ ROI)"]
        HIST_VIEW["Trình phát Lịch sử & Hiệu ứng Spotlight Canvas"]
    end

    CAM --> CAP --> M26
    FILE --> M26
    M26 --> BT --> TF --> ROI --> DWELL --> MODE
    MODE --> STREAM --> LIVE_VIEW
    MODE --> AUDIO
    MODE --> REC --> FFMPEG --> HIST_VIEW
    MODE --> META --> HIST_VIEW
```

---

## 4. Cấu trúc thư mục dự án

```text
RailSafe-CV/
│
├── main.py                          # Điểm khởi chạy ứng dụng Web Flask (Single Instance Mutex, v1.4.0)
├── run.bat                          # File batch khởi động nhanh 1-click trên Windows
├── requirements.txt                 # Danh sách thư viện phụ thuộc Python
├── .gitignore                       # Cấu hình loại trừ file tạm, cache và dữ liệu lớn
├── build_release.py                 # Script tự động hóa đóng gói phát hành v1.4.0 (PyInstaller)
├── RailwaySafety.spec               # Kịch bản PyInstaller đóng gói tối ưu dung lượng
├── RailwaySafety_Installer.iss      # Kịch bản Inno Setup tạo Setup_RailSafeCV_v1.4.0.exe
├── ffmpeg.exe                       # Công cụ mã hóa video chuẩn web H.264
│
├── app/                             # Mã nguồn ứng dụng Backend (Flask Application Factory)
│   ├── __init__.py                  # Khởi tạo Flask app, giới hạn upload 2 GB và dọn dẹp khi tắt
│   ├── config.py                    # Quản lý cấu hình runtime (ROI, conf, dwell_time, train_mode, obs_cam)
│   ├── routes/                      # Tầng định tuyến API (3 Blueprints)
│   │   ├── __init__.py              # Đăng ký các Blueprint
│   │   ├── stream.py                # Upload/xóa video, điều khiển luồng MJPEG và trạng thái AI
│   │   ├── history.py               # API tra cứu lịch sử (khớp theo thời gian & Track ID), xuất MP4 và JSON
│   │   └── settings.py              # API cập nhật ROI, conf, dwell_time, train_mode, quét & đổi camera
│   ├── services/                    # Tầng nghiệp vụ xử lý AI và phân tích
│   │   ├── detector.py              # Nạp YOLO26m ONNX, theo dõi ByteTrack, hộp đen Pre/Post-roll
│   │   └── tracker.py               # Kiểm tra giao cắt mặt nạ ROI nhị phân & đánh giá dừng đỗ
│   └── utils/                       # Module tiện ích dùng chung
│       ├── camera_utils.py          # Quét DirectShow camera (Webcam/USB/OBS) & LiveCameraCapture
│       └── video_utils.py           # Hàng đợi FFmpeg H.264 bất đồng bộ, định dạng thời gian, vẽ ROI
│
├── audio_alerts/                    # Tệp âm thanh giọng nói cảnh báo tiếng Việt
│   ├── tausaptoi.mp3                # Cảnh báo khẩn cấp khi đoàn tàu đang đến gần
│   └── khongcotau.mp3               # Cảnh báo phương tiện dừng đỗ quá thời gian
│
├── configs/                         # Cấu hình runtime của hệ thống
│   ├── detection.json               # Ngưỡng tin cậy conf, dwell_time, train_mode, obs_cam
│   ├── roi.json                     # Tọa độ các đỉnh đa giác vùng nguy hiểm ROI
│   └── bytetrack.yaml               # Tham số giải thuật theo dõi ByteTrack
│
├── models/                          # Trọng số mô hình AI YOLO26m
│   └── yolo26m/
│       ├── model_pytorch/           # Trọng số gốc PyTorch (yolo26m.pt)
│       ├── model_onnx/              # Trọng số ONNX chạy thực tế (yolo26m.onnx)
│       └── export_onnx.py           # Script chuyển đổi PyTorch (.pt) -> ONNX (.onnx)
│
├── research/                        # Hồ sơ huấn luyện fine-tune YOLO26m (notebook, kết quả, biểu đồ đánh giá)
│
├── static/                          # Tài nguyên giao diện Frontend tĩnh (Offline SPA)
│   ├── css/                         # main.css, sidebar-topbar.css, monitor.css, modal.css, history.css
│   └── js/                          # tab_lock.js, app.js, roi.js, monitor.js, history.js, settings.js
│
├── templates/                       # Giao diện web HTML (Single Page Application)
│   └── index.html
│
└── data/                            # Dữ liệu vận hành thực tế (tự tạo khi chạy)
    ├── recordings/                  # Video vi phạm sạch (.mp4) và siêu dữ liệu (.json) theo ngày
    └── intrusion_logs/              # Tệp nhật ký sự kiện văn bản (Lich_su_DD-MM-YYYY.txt)
```

---

## 5. Yêu cầu hệ thống và cài đặt

### 5.1. Yêu cầu môi trường
- **Hệ điều hành:** Windows 10 / 11 (64-bit) hoặc Linux (Ubuntu 20.04 / 22.04 LTS).
- **Phiên bản Python:** Python 3.10 hoặc 3.11.
- **Phần cứng khuyến nghị:** Máy tính có card đồ họa rời (NVIDIA GTX/RTX hoặc AMD Radeon RX hỗ trợ DirectX 12 / CUDA) để chạy `YOLO26m` ONNX đạt tốc độ thời gian thực, RAM $\ge 16$ GB, ổ cứng trống $\ge 5$ GB.

### 5.2. Các bước cài đặt môi trường
```bash
# 1. Tạo và kích hoạt môi trường ảo (Windows)
python -m venv venv
.\venv\Scripts\activate

# 2. Cập nhật pip và cài đặt các thư viện phụ thuộc
pip install --upgrade pip
pip install -r requirements.txt
```

---

## 6. Hướng dẫn sử dụng và vận hành hệ thống

### 6.1. Bố cục giao diện điều khiển
Giao diện người dùng thiết kế dạng Single Page Application (100% offline, không phụ thuộc CDN) gồm 3 khu vực chính:
- **Thanh điều hướng trái (Sidebar) & Thanh đầu trang (Topbar):** Chuyển nhanh giữa **Phân tích**, **Lịch sử** và **Cài đặt**; hiển thị trạng thái máy chủ và đồng hồ thời gian thực.
- **Cột điều khiển bên trái (Control Panel):** Chọn nguồn (**Tải video** tối đa 2 GB / **Live View**), chọn chế độ (**Tàu sắp tới** / **Không có tàu**) kèm trạng thái cảnh báo, và cụm điều khiển **Vùng nguy hiểm (ROI)**.
- **Khu vực trung tâm & Cột phải:** Khung hiển thị video trực tiếp/AI, nút **Bắt đầu giám sát / Dừng giám sát** và bảng **Trạng thái & Nhật ký** cập nhật mỗi `500 ms`.

### 6.2. Quy trình khởi động ứng dụng
- **Khởi động nhanh trên Windows:** Nhấp đúp tệp `run.bat` tại thư mục gốc dự án.
- **Khởi động qua Terminal / Command Prompt:**
  ```bash
  python main.py
  ```
- Hệ thống nạp trực tiếp mô hình **`YOLO26m` ONNX**, dò cổng trống (ưu tiên `5000`) và mở trình duyệt tại `http://127.0.0.1:5000/`.

### 6.3. Thiết lập nguồn dữ liệu & vùng nguy hiểm (ROI)
1. **Tải video hoặc Live View:** Chọn tệp video (`MP4, AVI, MKV, MOV`, tối đa **2 GB**) hoặc chuyển sang **Live View** để đọc camera trực tiếp. Khi chạy video tải lên, hết video luồng sẽ tự động dừng, chốt sự kiện/clip đang ghi, đặt lại tracker và đưa giao diện về trạng thái sẵn sàng chạy lại từ đầu.
2. **Vẽ vùng nguy hiểm (ROI):** Nhấn **Vẽ vùng**, chấm tối thiểu 3 điểm bao quanh đường ray, nhấn **Lưu** để chuẩn hóa tọa độ `(0.0 -> 1.0)` vào `configs/roi.json`.
3. **Vận hành & Tra cứu Lịch sử:** Bấm **Bắt đầu giám sát**; có thể chuyển sang mục **Lịch sử** để xem lại bằng chứng vi phạm với trình phát **Spotlight Canvas** trong khi AI vẫn giám sát ngầm ở nền. Hệ thống hỗ trợ khóa đơn tiến trình (Windows Mutex) và khóa đơn tab trình duyệt để tránh xung đột camera.

---

## 7. Hướng dẫn đóng gói ứng dụng (Windows)

```bash
# Đóng gói bằng PyInstaller kèm ONNX Runtime DirectML & mô hình YOLO26m ONNX
python build_release.py --require-directml
```
Sau đó mở `RailwaySafety_Installer.iss` bằng **Inno Setup** và bấm **Compile** để tạo bộ cài đặt 1 tệp duy nhất `Output/Setup_RailSafeCV_v1.4.0.exe`.

---

## 8. Bảng tham số cấu hình và API hệ thống

### 8.1. Tệp cấu hình (`configs/`)

| Tệp cấu hình | Khóa tham số | Giá trị mặc định | Diễn giải chức năng |
| :--- | :--- | :--- | :--- |
| **`detection.json`** | `conf` | `0.5` | Ngưỡng tin cậy tối thiểu để chấp nhận phát hiện đối tượng. |
| | `dwell_time` | `5.0` | Thời gian dừng đỗ tối đa cho phép ở chế độ Không có tàu (giây, `1–60s`). |
| | `train_mode` | `"train_approaching"` | Chế độ mặc định khi khởi động (`train_approaching` hoặc `no_train`). |
| | `obs_cam` | `"auto"` | Cổng camera được cấu hình (`"auto"`, `"0"`, `"1"`, ...). |
| **`roi.json`** | `polygon` | `[{x, y}, ...]` | Tọa độ chuẩn hóa `(0.0 -> 1.0)` của đa giác vùng nguy hiểm. |
| **`bytetrack.yaml`** | `track_high_thresh` | `0.5` | Ngưỡng điểm số để ByteTrack liên kết vết ở giai đoạn 1 (tự đồng bộ theo `conf`). |
| | `track_buffer` | `30` | Số khung hình lưu giữ Track ID khi đối tượng bị che khuất. |

### 8.2. Các API Endpoints chính
- **Luồng phát & giám sát:** `GET /`, `POST /upload_video`, `POST /delete_video`, `GET /start_stream/<stream_type>`, `GET /set_ai/<stream_type>`, `GET /stop_stream/<stream_type>`, `GET /video_feed/<stream_type>`, `GET /get_data/<stream_type>`, `GET /get_events`, `GET /audio_alerts/<filename>`.
- **Cấu hình & Camera:** `GET /get_config`, `GET /get_cameras`, `POST /set_roi`, `POST /set_train_mode`, `POST /set_settings`.
- **Lịch sử & bằng chứng:** `GET /api/history/events?date=...`, `GET /history_video/<date>/<file>`, `GET /history_metadata/<date>/<file>`.

---

## 9. Tác giả và bản quyền

- **Người thực hiện:** Group 1 (Trần Đại Lâm - Nguyễn Nhật Minh - Quản Lan Anh - Nguyễn Thái An)
- **Giảng viên hướng dẫn:** TS. Lê Đình Huynh
- **Đề tài:** Ứng dụng thị giác máy tính trong giám sát an toàn và cảnh báo xâm phạm đường ngang đường sắt.
- **Phiên bản:** `v1.4.0`
- **Kho lưu trữ mã nguồn:** [Application-of-Computer-Vision-in-Railway-Safety-Surveillance-and-Intrusion-Detection](https://github.com/LamTDHE186036/Application-of-Computer-Vision-in-Railway-Safety-Surveillance-and-Intrusion-Detection.git)
