# Gói đánh giá đồ án giám sát đường sắt

Gói này chứa mã chấm và dữ liệu của các phép thử dùng trong thesis. Sau khi giải nén, mở PowerShell trong thư mục chứa `evaluate.py`.

## Chạy lại kết quả đã có

Dùng Python 3.11 trong môi trường ảo. Cài các thư viện rồi chạy hai lệnh chấm dưới đây. Phần chấm đọc dự đoán đã lưu nên có thể chạy trên CPU.

```powershell
python -m pip install -r requirements.txt
python evaluate.py --output ket-qua-anh.json images
python evaluate.py --output ket-qua-video.json video
```

| Mục | Mã và dữ liệu | Cách đối chiếu |
|---|---|---|
| 4.2.1–4.2.2 · Nhận diện | `image_metrics.py` và `data/images/` chứa 405 ảnh, nhãn YOLO, 12 mặt nạ vùng bỏ qua, danh sách coverage và đầu ra của hai model. | So với `results/historical-images.json`. Các giá trị mAP được lưu dạng tỉ lệ, ví dụ 0.6514 là 65.14%. |
| 4.2.3 · Tracking | `video_metrics.py` và `data/video/` chứa 3 clip MP4, nhãn CVAT có ID, cấu hình ROI, dự đoán và kết quả tracking lưu theo từng khung. | So với `results/historical-video.json`. Lịch 1 xử lý mọi khung. Lịch 2 và 3 giữ mỗi 2 hoặc 3 khung, bắt đầu từ khung 0. Ca hai xe máy sau rà nằm trong `data/occlusion/`. |
| 4.2.4 · Cảnh báo theo khung | Lệnh `video` chấm lại cảnh báo mô phỏng từ tệp trong `data/video/reference/`. | Lịch 1 và chế độ `train_approaching` cho 33/3/132 khung đúng/thừa/sót với YOLO26m gốc và 40/4/125 với epoch 13. |

Bộ ảnh gồm 100 ảnh RCD góc cao, 185 ảnh RCD góc thấp và 120 ảnh đường ngang từ Roboflow. Coverage trong manifest xác định từng lớp được chấm trên từng ảnh. Xe hai bánh chỉ được chấm trên 120 ảnh có coverage. Khi chạy đánh giá nhận diện, cả hai checkpoint gộp điểm lớp trước top-k theo điểm lớn nhất của từng nhóm. Với checkpoint epoch 13, nhóm xe bốn bánh lấy điểm lớn hơn giữa `car` và `truck-bus`. Các kết quả tracking dùng đầu ra detector đã lưu và cách quy đổi lớp theo giao thức video.

`results/protocol.json` ghi checksum hai checkpoint, checksum manifest lịch sử và thông số chấm. `results/training-results.csv` là nhật ký validation nội bộ để đối chiếu việc chọn epoch 13. Bản chất của lệnh `images` và `video` là chấm lại kết quả đã lưu. Các tệp `.pt` được quản lý ở hồ sơ mô hình của nhóm.

## Chấm theo từng sự kiện cho mục 4.2.4

Ba clip nằm ở `data/video/clips/`. Chọn chế độ và các clip cần đánh giá trước khi chấm. Nhóm có thể chạy cả hai chế độ trên cùng clip và phải ghi rõ chế độ của từng dòng. Người rà video đánh dấu thời điểm đủ điều kiện phát cảnh báo và thời điểm ra khỏi ROI trên timeline của clip. Lưu các mốc vào bản sao của `templates/events-reference.csv`.

Sau lần chạy web, dùng một dòng cho cảnh báo đầu tiên của mỗi lượt cảnh báo liên tục và ghi thời gian theo timeline của cùng clip. Đối chiếu đối tượng cảnh báo với ID người hoặc xe tham chiếu. Giữ trống `road_user_id` nếu cảnh báo không tương ứng với đối tượng thật. Lưu vào bản sao của `templates/events-alerts.csv`.

```powershell
python evaluate.py --output ket-qua-su-kien.json events events-reference.csv events-alerts.csv
```

Mỗi sự kiện khớp tối đa một cảnh báo đầu tiên trong khoảng từ `eligible_s` đến `exit_s`, cùng clip, chế độ và đối tượng. Cảnh báo ngoài khoảng hoặc chưa ghép được tính là báo thừa. Sự kiện chưa ghép được tính là bỏ sót. Độ trễ là thời điểm cảnh báo đầu tiên trừ thời điểm đủ điều kiện. Hai CSV mẫu chỉ có tiêu đề và cần điền kết quả rà độc lập.

## Tổng hợp tốc độ xử lý cho mục 4.2.5

Chạy cùng các clip trên bản web dùng để demo. Ghi một dòng mỗi khung được xử lý vào bản sao của `templates/runtime-frames.csv`. Dùng cùng đồng hồ đơn điệu, đơn vị mili giây, cho các mốc nhận khung, bắt đầu suy luận, kết thúc suy luận và đầu ra xử lý. Điền `device`, `backend` và `checkpoint` từ lần chạy thật, giữ một cấu hình cho mỗi `run_id`. Ghi rõ đầu ra được đo ở server hay ở trình duyệt khi đưa thời gian vào thesis.

```powershell
python evaluate.py --output ket-qua-toc-do.json runtime runtime-frames.csv
```

Lệnh tổng hợp FPS trên khoảng thời gian đo và trả về trung vị, p95 cho cả suy luận lẫn toàn luồng đã đo. Phần này cần log của web và CSV mẫu đang trống. Khi phân tích ca lỗi, đối chiếu clip, khung, box, track ID, ROI và bộ đếm thời gian cảnh báo.
