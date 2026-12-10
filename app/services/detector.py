import cv2
import numpy as np
from ultralytics import YOLO
import time
import datetime
import os
import json
import re
import threading
from collections import deque


def _detect_dxgi_gpus():
    """Quét danh sách GPU phần cứng qua Windows DXGI theo đúng thứ tự device_id của DirectML."""
    if os.name != "nt":
        return []
    gpus = []
    try:
        import ctypes
        from ctypes import wintypes, Structure, byref, c_void_p, POINTER, cast

        class GUID(Structure):
            _fields_ = [("d1", wintypes.DWORD), ("d2", wintypes.WORD), ("d3", wintypes.WORD), ("d4", wintypes.BYTE * 8)]

        class ADAPTER_DESC1(Structure):
            _fields_ = [
                ("Description", wintypes.WCHAR * 128), ("VendorId", wintypes.UINT), ("DeviceId", wintypes.UINT),
                ("SubSysId", wintypes.UINT), ("Revision", wintypes.UINT), ("DedicatedVRAM", ctypes.c_size_t),
                ("DedicatedSysRAM", ctypes.c_size_t), ("SharedRAM", ctypes.c_size_t),
                ("LuidHigh", wintypes.LONG), ("LuidLow", wintypes.DWORD), ("Flags", wintypes.UINT),
            ]

        iid = GUID(0x770AAE78, 0xF26F, 0x4DBA, (wintypes.BYTE * 8)(0xA8, 0x29, 0x25, 0x3C, 0x83, 0xD1, 0xB3, 0x87))
        factory = c_void_p()
        if ctypes.windll.dxgi.CreateDXGIFactory1(byref(iid), byref(factory)) != 0 or not factory:
            return []

        f_vtbl = cast(factory, POINTER(POINTER(c_void_p * 15))).contents.contents
        release_f = ctypes.WINFUNCTYPE(wintypes.ULONG, c_void_p)(f_vtbl[2])
        enum_adapters = ctypes.WINFUNCTYPE(ctypes.c_long, c_void_p, wintypes.UINT, POINTER(c_void_p))(f_vtbl[12])
        idx = 0
        try:
            while True:
                adapter = c_void_p()
                if enum_adapters(factory, idx, byref(adapter)) != 0 or not adapter:
                    break
                a_vtbl = cast(adapter, POINTER(POINTER(c_void_p * 12))).contents.contents
                release_a = ctypes.WINFUNCTYPE(wintypes.ULONG, c_void_p)(a_vtbl[2])
                get_desc = ctypes.WINFUNCTYPE(ctypes.c_long, c_void_p, POINTER(ADAPTER_DESC1))(a_vtbl[10])
                desc = ADAPTER_DESC1()
                if get_desc(adapter, byref(desc)) == 0 and not (desc.Flags & 2):  # Bỏ qua Software Render Driver
                    vram_mb = int(desc.DedicatedVRAM // (1024 * 1024))
                    shared_mb = int(desc.SharedRAM // (1024 * 1024))
                    vendor = int(desc.VendorId)
                    is_discrete = (
                        vendor == 0x10DE                                # Mọi GPU rời NVIDIA (GTX/RTX/Quadro...)
                        or (vendor == 0x1002 and vram_mb >= 1024)       # GPU rời AMD Radeon RX (>= 1GB VRAM)
                        or (vendor == 0x8086 and vram_mb >= 2048)       # GPU rời Intel Arc (>= 2GB VRAM)
                    )
                    gpus.append({"device_id": idx, "name": desc.Description.strip(), "vendor_id": vendor,
                                 "vram_mb": vram_mb, "shared_mb": shared_mb, "is_discrete": is_discrete})
                release_a(adapter)
                idx += 1
        finally:
            release_f(factory)
    except Exception:
        pass
    return gpus


def _select_dml_gpu():
    """Chọn GPU rời mạnh nhất (ưu tiên NVIDIA/AMD/Intel Arc theo VRAM), nếu không có thì chọn iGPU tốt nhất."""
    gpus = _detect_dxgi_gpus()
    if not gpus:
        return {"device_id": 0, "name": "DirectML Default", "vram_mb": 0, "is_discrete": False}
    discrete = [g for g in gpus if g["is_discrete"]]
    if discrete:
        discrete.sort(key=lambda g: (g["vram_mb"], 1 if g["vendor_id"] == 0x10DE else 0), reverse=True)
        return discrete[0]
    gpus.sort(key=lambda g: (g["vram_mb"], g["shared_mb"]), reverse=True)
    return gpus[0]


_DML_GPU_INFO = _select_dml_gpu()


# Cấu hình ONNX Runtime ưu tiên GPU rời (CUDA / DirectML đúng device_id) rồi tự động fallback sang CPU
try:
    from ultralytics.nn.backends import onnx as _ultralytics_onnx_backend
    import torch as _torch

    def _patched_onnx_load_model(self, weight):
        if not isinstance(self.device, _torch.device):
            self.device = _torch.device("cpu")
        self.apply_metadata(self.read_metadata(weight))

        if self.format == "dnn":
            self.net = cv2.dnn.readNetFromONNX(str(weight))
            return

        import onnxruntime

        available = onnxruntime.get_available_providers()
        sess_options = self.session_options or onnxruntime.SessionOptions()
        sess_options.graph_optimization_level = onnxruntime.GraphOptimizationLevel.ORT_ENABLE_ALL

        if "CUDAExecutionProvider" in available:
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
            self.session = onnxruntime.InferenceSession(str(weight), sess_options, providers=providers)
        elif "DmlExecutionProvider" in available:
            sess_options.enable_mem_pattern = False
            sess_options.execution_mode = onnxruntime.ExecutionMode.ORT_SEQUENTIAL
            self.device = _torch.device("cpu")
            try:
                providers = [("DmlExecutionProvider", {"device_id": _DML_GPU_INFO["device_id"]}), "CPUExecutionProvider"]
                self.session = onnxruntime.InferenceSession(str(weight), sess_options, providers=providers)
            except Exception:
                providers = ["DmlExecutionProvider", "CPUExecutionProvider"]
                self.session = onnxruntime.InferenceSession(str(weight), sess_options, providers=providers)
        else:
            providers = ["CPUExecutionProvider"]
            self.session = onnxruntime.InferenceSession(str(weight), sess_options, providers=providers)

        self.output_names = [x.name for x in self.session.get_outputs()]
        self.dynamic = isinstance(self.session.get_outputs()[0].shape[0], str)
        self.fp16 = "float16" in self.session.get_inputs()[0].type
        self.use_io_binding = False

    _ultralytics_onnx_backend.ONNXBackend.load_model = _patched_onnx_load_model
except Exception:
    pass

from app import config
from app.utils.video_utils import (
    convert_video_to_h264_async,
    safe_rename_with_retry,
    format_time_str,
    format_file_time_str,
    draw_roi as util_draw_roi
)
from app.utils.camera_utils import find_obs_camera_index, live_camera
from app.services.tracker import (
    reset_tracker as svc_reset_tracker,
    sync_tracker_thresholds,
    check_roi_intersection,
    update_dwell_and_evaluate_violation
)


def _resolve_tracker_cfg():
    """Lấy đường dẫn cấu hình ByteTrack trong configs/; nếu thiếu thì dùng cấu hình mặc định của Ultralytics."""
    if os.path.exists(config.BYTETRACK_FILE):
        return config.BYTETRACK_FILE
    return "bytetrack.yaml"


# --- NẠP MÔ HÌNH DUY NHẤT: YOLO26m (ONNX) ---
def load_yolo_model():
    onnx_path = os.path.join(config.BASE_DIR, "models", "yolo26m", "model_onnx", "yolo26m.onnx")
    if not os.path.isfile(onnx_path):
        raise FileNotFoundError(
            "Không tìm thấy tệp mô hình ONNX trong models/yolo26m/model_onnx/ (cần yolo26m.onnx)."
        )

    model_instance = YOLO(onnx_path, task="detect")

    # Warm-up 1 khung hình rỗng để khởi tạo phiên ONNX Runtime và bộ theo dõi ByteTrack ngay lúc khởi động
    dummy = np.zeros((640, 640, 3), dtype=np.uint8)
    model_instance.track(
        source=dummy, conf=0.1, imgsz=640, device="cpu",
        verbose=False, persist=True, tracker=_resolve_tracker_cfg()
    )
    svc_reset_tracker(model_instance)

    active_providers = []
    try:
        active_providers = model_instance.predictor.model.session.get_providers()
    except Exception:
        pass

    print("=" * 70)
    print("[*] Mô hình AI : YOLO26m (ONNX)")
    print(f"[*] Đường dẫn  : {onnx_path}")
    print(f"[*] ONNX RT    : {', '.join(active_providers) if active_providers else 'ONNX Runtime'}")
    if "DmlExecutionProvider" in active_providers:
        gpu_kind = "GPU Rời" if _DML_GPU_INFO.get("is_discrete") else "iGPU"
        print(f"[*] Thiết bị   : {_DML_GPU_INFO['name']} ({_DML_GPU_INFO['vram_mb']} MB VRAM | {gpu_kind} | device_id={_DML_GPU_INFO['device_id']})")
    print("=" * 70)

    return model_instance


model = load_yolo_model()

# --- THƯ MỤC LƯU TRỮ DỮ LIỆU RUNTIME (DATA/) ---
TXT_DIR = config.INTRUSION_LOGS_DIR
VID_DIR = config.RECORDINGS_DIR

# --- TỪ ĐIỂN DỊCH NHÃN YOLO SANG TIẾNG VIỆT CHUẨN (MODEL YOLO26m ONNX) ---
CLASS_NAMES_VI = {
    "car": "Ô tô",
    "motorcycle": "Xe máy",
    "person": "Người",
    "truck-bus": "Xe tải/Xe buýt"
}

def translate_class(eng_name):
    return CLASS_NAMES_VI.get(eng_name.lower(), eng_name)

# --- THAM SỐ CẤU HÌNH TỐI ƯU HÓA HỆ THỐNG ---
PRE_ROLL_SECONDS = 3.0  # Lưu trước sự kiện vi phạm 3 giây (Hộp đen Ring Buffer)
TIMEOUT_SECONDS = 3.0   # Duy trì ghi thêm 3 giây sau sự kiện (Post-roll) và timeout đối tượng
MIN_CONFIRM_SECONDS = 0.5  # Lọc nhiễu: Phải ở trong ROI >= 0.5s mới xác nhận vi phạm (chống nháy bbox 1-2 frame)
TRAIN_CANCEL_CLASSES = {"truck-bus", "car"}  # Chỉ các lớp dễ nhầm với đầu tàu mới được hủy khi xác nhận là train
TRAIN_CANCEL_MIN_FRAMES = 5  # Số khung hình liên tiếp nhận là train (đủ ngưỡng conf) trước khi hủy sự kiện đang có

# --- BIẾN TOÀN CỤC QUẢN LÝ TRẠNG THÁI ---
active_objects = {}   
completed_events = [] 
current_date_str = ""
recording_start_date_str = ""

is_recording = False
video_writer = None
recording_start_time_str = ""
recording_start_t = 0.0
recording_last_frame_t = 0.0
recording_writer_fps = 30.0
recording_stream_type = "obs"
temp_video_filename = ""
last_activity_time = 0.0
has_valid_event_in_recording = False
roi_dwell_tracker = {}  # {track_id: {"enter_time": float, "last_seen": float}}
train_confirm_counts = {}  # {track_id: int} đếm số frame liên tiếp nhận diện là train đủ ngưỡng conf
pre_roll_buffer = deque() # Bộ đệm xoay vòng lưu trước sự kiện
pre_roll_meta = deque()   # Bộ đệm xoay vòng lưu metadata trước sự kiện
pre_roll_times = deque()  # Mốc thời gian thực của từng khung hình trong pre_roll_buffer
current_recording_meta = []         # Danh sách metadata các khung hình của clip đang ghi
_generator_busy_lock = threading.Lock()  # Đảm bảo luồng stream cũ dọn dẹp xong trước khi luồng mới chạy

def save_recording_metadata(final_video_path, fps, meta_frames):
    """Lưu metadata khung hình (tọa độ bbox chuẩn hóa, track_id, trạng thái vi phạm) ra file .json đồng bộ"""
    if not final_video_path or not meta_frames:
        return
    try:
        json_path = os.path.splitext(final_video_path)[0] + ".json"
        payload = {
            "video": os.path.basename(final_video_path),
            "fps": round(fps, 2) if fps > 0 else 30.0,
            "total_frames": len(meta_frames),
            "frames": meta_frames
        }
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(payload, f, ensure_ascii=False)
        print(f"[*] Đã lưu metadata vi phạm: {os.path.basename(json_path)} ({len(meta_frames)} frames)")
    except Exception as e:
        print(f"[!] Lỗi khi lưu metadata video vi phạm: {e}")

# --- HÀM KHÔI PHỤC LỊCH SỬ HÔM NAY KHI MỞ PHẦN MỀM ---
def load_today_events():
    global current_date_str
    now = datetime.datetime.now()
    current_date_str = now.strftime("%d-%m-%Y")
    completed_events.clear()
    
    filename = os.path.join(TXT_DIR, f"Lich_su_{current_date_str}.txt")
    if os.path.exists(filename):
        with open(filename, 'r', encoding='utf-8') as f:
            lines = f.readlines()
            for line in lines:
                match = re.search(r'(?:(\d{2}-\d{2}-\d{4})\s+)?(\d{2}:\d{2}:\d{2})\s*-\s*(\d{2}:\d{2}:\d{2}):\s*(.*?)\s*\(ID\s*(.*?)\)\s*(.*)', line)
                if match:
                    _, start, end, name, _tid, desc = match.groups()
                    completed_events.insert(0, {"name": name, "start": start, "end": end, "desc": desc.strip()})

def check_day_transition():
    """Kiểm tra và tự động chuyển ngày mới (qua nửa đêm)"""
    now_date = datetime.datetime.now().strftime("%d-%m-%Y")
    if now_date != current_date_str:
        load_today_events()

load_today_events()

def update_txt_file(date_str, tid, start_time, end_time, obj_name, status, mode="train_approaching", dwell_sec=0):
    class_name_vn = translate_class(obj_name)
    filename = os.path.join(TXT_DIR, f"Lich_su_{date_str}.txt")
    
    target_prefix = f"{date_str} {start_time}: {class_name_vn} (ID {tid})"
    if mode == "no_train":
        target_str_active = f"{target_prefix} ở trong vùng nguy hiểm {dwell_sec} giây\n"
        target_str_done = f"{date_str} {start_time} - {end_time}: {class_name_vn} (ID {tid}) ở trong vùng nguy hiểm {dwell_sec} giây\n"
    else:
        target_str_active = f"{target_prefix} đang ở trong vùng nguy hiểm\n"
        target_str_done = f"{date_str} {start_time} - {end_time}: {class_name_vn} (ID {tid}) đã đi vào vùng nguy hiểm\n"

    lines = []
    if os.path.exists(filename):
        with open(filename, 'r', encoding='utf-8') as f:
            lines = f.readlines()
            
    target_str = target_str_active if status == "active" else target_str_done
    found = False
    for i in range(len(lines)):
        if lines[i].startswith(target_prefix):
            lines[i] = target_str
            found = True
            break
    if not found:
        lines.append(target_str)

    try:
        with open(filename, 'w', encoding='utf-8') as f:
            f.writelines(lines)
    except Exception:
        pass

def remove_active_txt_entry(date_str, tid, start_time, obj_name):
    class_name_vn = translate_class(obj_name)
    filename = os.path.join(TXT_DIR, f"Lich_su_{date_str}.txt")
    if not os.path.exists(filename):
        return

    target_prefix = f"{date_str} {start_time}: {class_name_vn} (ID {tid})"
    try:
        with open(filename, 'r', encoding='utf-8') as f:
            lines = f.readlines()
        new_lines = [l for l in lines if not l.startswith(target_prefix)]
        if len(new_lines) != len(lines):
            with open(filename, 'w', encoding='utf-8') as f:
                f.writelines(new_lines)
    except Exception:
        pass

def generate_html():
    check_day_transition()

    html_text = ""
    for data in active_objects.values():
        name_vn = translate_class(data['name'])
        if data.get('mode') == 'no_train':
            dwell_s = max(int(data.get('last_seen', 0) - data.get('enter_time', 0)), int(getattr(config, 'dwell_time', 5)))
            html_text += f"<div class='event-item' style='background: #fff0f0; border-radius: 6px; border-left: 3px solid var(--danger);'><div class='time' style='color: var(--danger);'>{data['start_time_str']}</div><div><b>{name_vn}:</b> <span style='color: var(--danger);'>ở trong vùng nguy hiểm {dwell_s} giây</span></div></div>"
        else:
            html_text += f"<div class='event-item' style='background: #fff0f0; border-radius: 6px; border-left: 3px solid var(--danger);'><div class='time' style='color: var(--danger);'>{data['start_time_str']}</div><div><b>{name_vn}</b> <span style='color: var(--danger);'>đang ở trong vùng nguy hiểm</span></div></div>"
        
    for ev in completed_events:
        desc = ev.get('desc', 'đã đi vào vùng nguy hiểm')
        html_text += f"<div class='event-item'><div class='time'>{ev['start']} - {ev['end']}</div><div><b>{ev['name']}</b> {desc}</div></div>"
    return html_text

_roi_cache = {"key": None, "mask": None, "pts": None}


def _get_roi_geometry(w, h):
    """
    Lấy (roi_mask, pts) từ bộ nhớ đệm; chỉ tạo lại mặt nạ nhị phân (0 / 255)
    khi vùng ROI hoặc kích thước khung hình thay đổi.
    """
    poly = config.roi_polygon
    if not poly or len(poly) < 3:
        return None, None

    cache_key = (w, h, tuple((round(float(p['x']), 6), round(float(p['y']), 6)) for p in poly))
    if _roi_cache["key"] != cache_key:
        pts = np.array([[int(p['x'] * w), int(p['y'] * h)] for p in poly], np.int32).reshape((-1, 1, 2))
        mask = np.zeros((h, w), dtype=np.uint8)
        cv2.fillPoly(mask, [pts], 255)
        _roi_cache["key"] = cache_key
        _roi_cache["mask"] = mask
        _roi_cache["pts"] = pts

    return _roi_cache["mask"], _roi_cache["pts"]


def draw_roi(frame, pts=None):
    if pts is None and config.roi_polygon and len(config.roi_polygon) >= 3:
        h, w = frame.shape[:2]
        _, pts = _get_roi_geometry(w, h)
    return util_draw_roi(frame, pts=pts)

def _finalize_violation_event(tid, data, date_str):
    """Chốt một sự kiện vi phạm và ghi vào lịch sử."""
    entry_d = data.get("entry_date", date_str)
    total_duration = max(0.0, data["last_seen"] - data.get("enter_time", data["last_seen"]))

    stype = data.get("stream_type", "obs")
    bdt = data.get("base_dt")
    end_time_str = format_time_str(data["last_seen"], stype, bdt)
    mode = data.get("mode", "train_approaching")
    name_vn = translate_class(data["name"])
    overnight_note = f" (vắt qua ngày {date_str})" if entry_d != date_str else ""

    if mode == "no_train":
        total_dwell = max(1, int(total_duration))
        desc = f"ở trong vùng nguy hiểm {total_dwell} giây{overnight_note}"
        update_txt_file(entry_d, tid, data["start_time_str"], end_time_str, data["name"], "done", mode="no_train", dwell_sec=total_dwell)
    else:
        desc = f"đã đi vào vùng nguy hiểm{overnight_note}"
        update_txt_file(entry_d, tid, data["start_time_str"], end_time_str, data["name"], "done", mode="train_approaching")

    completed_events.insert(0, {"name": name_vn, "start": data["start_time_str"], "end": end_time_str, "desc": desc})

def _finalize_recording_file(rec_date, end_time_str, save_fps):
    """Xóa video tạm nếu không có sự kiện hợp lệ, hoặc đổi tên, lưu metadata và nén H.264."""
    if not has_valid_event_in_recording:
        if os.path.exists(temp_video_filename):
            time.sleep(0.03)
            try:
                os.remove(temp_video_filename)
            except Exception:
                pass
        current_recording_meta.clear()
    else:
        day_dir = os.path.join(VID_DIR, rec_date)
        os.makedirs(day_dir, exist_ok=True)
        final_filename = os.path.join(day_dir, f"{rec_date}_{recording_start_time_str}_den_{end_time_str}.mp4")
        time.sleep(0.04)  # Đảm bảo Windows giải phóng handle hoàn toàn sau khi release VideoWriter
        if safe_rename_with_retry(temp_video_filename, final_filename):
            source_fps = None
            target_fps = None
            num_frames = len(current_recording_meta)
            if recording_stream_type == "obs" and num_frames >= 2:
                # Đồng bộ tốc độ video theo thời gian thực để clip khớp 1:1 với số giây vi phạm
                actual_dur = max(0.5, recording_last_frame_t - recording_start_t)
                effective_fps = max(1.0, min(60.0, num_frames / actual_dur))
                save_fps = round(effective_fps, 3)
                for idx_m, item_m in enumerate(current_recording_meta):
                    item_m["t"] = round(idx_m / effective_fps, 3)
                source_fps = recording_writer_fps
                target_fps = effective_fps
            save_recording_metadata(final_filename, save_fps, current_recording_meta)
            convert_video_to_h264_async(final_filename, source_fps=source_fps, target_fps=target_fps)
        else:
            print(f"[!] Cảnh báo: Không thể đổi tên video từ {temp_video_filename} sang {final_filename}")
        current_recording_meta.clear()

def process_and_draw(frame, results, fps, stream_type="obs", current_time=None, current_dt=None, base_video_datetime=None):
    global is_recording, video_writer, temp_video_filename, recording_start_time_str, last_activity_time
    global has_valid_event_in_recording, recording_start_date_str
    global recording_start_t, recording_last_frame_t, recording_writer_fps, recording_stream_type

    if current_dt is None:
        current_dt = datetime.datetime.now()
    if current_time is None:
        current_time = time.time()

    date_str = current_dt.strftime("%d-%m-%Y")
    time_str = current_dt.strftime("%H:%M:%S")
    file_time_str = current_dt.strftime("%Hh%Mm%Ss")

    h, w = frame.shape[:2]
    has_danger = False

    roi_mask, roi_pts = _get_roi_geometry(w, h)
    has_roi = roi_mask is not None

    frame = draw_roi(frame, pts=roi_pts)
    # Bản sao khung hình sạch (có ROI nhưng KHÔNG vẽ đè bbox/ID) dùng để ghi video vi phạm
    rec_frame = frame.copy()
    current_ids_in_roi = set()
    current_frame_objs = []
    
    if results and len(results) > 0 and results[0].boxes is not None:
        classes = results[0].names
        for box in results[0].boxes:
            cls_id = int(box.cls)
            obj_name = classes[cls_id]

            # Bỏ qua các phát hiện chưa được ByteTrack cấp ID (lọc nhiễu chớp thoáng qua)
            if box.id is None:
                continue
            track_id = str(int(box.id[0]))

            # Nếu là Tàu hỏa: Tàu lưu thông hợp lệ trên ray, KHÔNG vẽ bbox, KHÔNG lưu sự kiện, KHÔNG cảnh báo vi phạm
            if obj_name == "train":
                in_active = track_id in active_objects
                in_dwell = track_id in roi_dwell_tracker
                if in_active or in_dwell:
                    # Chỉ hủy sự kiện đang vi phạm nếu lớp ban đầu là truck-bus/car (không hủy person/motorcycle)
                    can_cancel = (not in_active) or (active_objects[track_id].get("name", "").lower() in TRAIN_CANCEL_CLASSES)
                    box_conf = float(box.conf[0]) if box.conf is not None else 0.0
                    conf_thresh = float(config.current_conf.get(stream_type, config.DEFAULT_CONF))
                    if can_cancel and box_conf >= conf_thresh:
                        train_confirm_counts[track_id] = train_confirm_counts.get(track_id, 0) + 1
                        if train_confirm_counts[track_id] >= TRAIN_CANCEL_MIN_FRAMES:
                            if in_active:
                                data = active_objects[track_id]
                                entry_d = data.get("entry_date", date_str)
                                remove_active_txt_entry(entry_d, track_id, data.get("start_time_str", ""), data.get("name", "train"))
                                del active_objects[track_id]
                            roi_dwell_tracker.pop(track_id, None)
                            train_confirm_counts.pop(track_id, None)
                    else:
                        train_confirm_counts.pop(track_id, None)
                continue

            train_confirm_counts.pop(track_id, None)

            x1, y1, x2, y2 = map(int, box.xyxy[0].cpu().numpy())
            obj_name_vn = translate_class(obj_name)

            intersect = False
            if has_roi:
                intersect = check_roi_intersection((x1, y1, x2, y2), roi_mask, (h, w))

            if intersect:
                current_train_mode = getattr(config, 'train_mode', 'train_approaching')
                dwell_limit = float(getattr(config, 'dwell_time', 5.0))
                is_violation, label_suffix = update_dwell_and_evaluate_violation(
                    track_id, current_time, current_train_mode, dwell_limit,
                    roi_dwell_tracker, MIN_CONFIRM_SECONDS
                )
                label = f"{obj_name_vn} - ID: {track_id} {label_suffix}"

                if is_violation:
                    color = (0, 0, 255)  # Màu đỏ cảnh báo vi phạm
                    has_danger = True
                    current_ids_in_roi.add(track_id)
                    
                    enter_t = roi_dwell_tracker[track_id]["enter_time"]
                    enter_str = format_time_str(enter_t, stream_type, base_video_datetime)

                    if track_id not in active_objects:
                        active_objects[track_id] = {
                            "name": obj_name,
                            "mode": current_train_mode,
                            "entry_date": date_str,
                            "start_time_str": enter_str,
                            "enter_time": enter_t,
                            "last_seen": current_time,
                            "stream_type": stream_type,
                            "base_dt": base_video_datetime
                        }
                        dwell_s = int(current_time - enter_t) if current_train_mode == 'no_train' else 0
                        update_txt_file(date_str, track_id, enter_str, None, obj_name, "active", mode=current_train_mode, dwell_sec=dwell_s)
                    else:
                        active_objects[track_id]["last_seen"] = current_time
                else:
                    color = (0, 215, 255)  # Màu vàng cam (đối tượng mới chạm ROI hoặc chưa quá thời gian)
            else:
                if track_id in roi_dwell_tracker:
                    if current_time - roi_dwell_tracker[track_id]["last_seen"] > 1.5:
                        del roi_dwell_tracker[track_id]

            # Ghi nhận metadata tọa độ chuẩn hóa (0.0 -> 1.0)
            norm_box = [
                round(max(0.0, min(1.0, x1 / w)), 4),
                round(max(0.0, min(1.0, y1 / h)), 4),
                round(max(0.0, min(1.0, x2 / w)), 4),
                round(max(0.0, min(1.0, y2 / h)), 4)
            ]
            current_frame_objs.append({
                "id": track_id,
                "name_vn": obj_name_vn,
                "box": norm_box
            })

            if not intersect:
                continue

            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            t_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)[0]
            c2 = x1 + t_size[0], y1 - t_size[1] - 3
            cv2.rectangle(frame, (x1, y1), c2, color, -1, cv2.LINE_AA)
            cv2.putText(frame, label, (x1, y1 - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.45, [255, 255, 255], 1, cv2.LINE_AA)
            
    ids_to_remove = []
    for tid, data in active_objects.items():
        if tid not in current_ids_in_roi:
            if current_time - data["last_seen"] > TIMEOUT_SECONDS:
                _finalize_violation_event(tid, data, date_str)
                has_valid_event_in_recording = True
                ids_to_remove.append(tid)

    for tid in ids_to_remove:
        del active_objects[tid]
        train_confirm_counts.pop(tid, None)

    # In ngày giờ theo timeline video / đồng hồ thực lên cả live frame và recording frame
    cv2.putText(frame, f"{date_str} {time_str}", (15, 35), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2, cv2.LINE_AA)
    cv2.putText(rec_frame, f"{date_str} {time_str}", (15, 35), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2, cv2.LINE_AA)

    rec_fps = fps if (fps and fps > 0) else 30.0

    # XỬ LÝ LƯU VIDEO VI PHẠM (PRE-ROLL VÀ POST-ROLL)
    if len(active_objects) > 0:
        last_activity_time = current_time
        if not is_recording:
            is_recording = True
            recording_start_date_str = date_str
            recording_stream_type = stream_type
            recording_writer_fps = rec_fps
            has_valid_event_in_recording = False
            current_recording_meta.clear()

            rec_start_t = pre_roll_times[0] if len(pre_roll_times) > 0 else current_time
            recording_start_t = rec_start_t
            recording_last_frame_t = current_time

            # Đổ toàn bộ metadata từ pre_roll_meta vào current_recording_meta
            for p_idx, p_objs in enumerate(pre_roll_meta):
                current_recording_meta.append({
                    "t": round(p_idx / rec_fps, 3),
                    "objs": p_objs
                })
            pre_roll_meta.clear()
            pre_roll_times.clear()

            recording_start_time_str = format_file_time_str(rec_start_t, stream_type, base_video_datetime)
            
            day_dir = os.path.join(VID_DIR, date_str)
            os.makedirs(day_dir, exist_ok=True)
            temp_video_filename = os.path.join(day_dir, f"{date_str}_{recording_start_time_str}_dang_ghi.mp4")
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            video_writer = cv2.VideoWriter(temp_video_filename, fourcc, rec_fps, (w, h))
            
            # Ghi toàn bộ khung hình trong pre-roll buffer vào đầu video
            while len(pre_roll_buffer) > 0:
                buffered_frame = pre_roll_buffer.popleft()
                video_writer.write(buffered_frame)
    else:
        # Nếu không còn đối tượng vi phạm, duy trì ghi tiếp cho đến khi hết TIMEOUT_SECONDS (Post-roll)
        if is_recording and (current_time - last_activity_time > TIMEOUT_SECONDS):
            is_recording = False
            try:
                if video_writer:
                    video_writer.release()
                    video_writer = None
                    rec_date = recording_start_date_str if recording_start_date_str else date_str
                    _finalize_recording_file(rec_date, file_time_str, rec_fps)
            except Exception as e_rec:
                print(f"[!] Cảnh báo khi đóng gói video vi phạm: {e_rec}")
                current_recording_meta.clear()

    # Ghi frame sạch hiện tại vào video nếu đang ghi, hoặc lưu vào pre_roll_buffer nếu chưa ghi
    if is_recording and video_writer:
        try:
            video_writer.write(rec_frame)
            recording_last_frame_t = current_time
            current_recording_meta.append({
                "t": round(len(current_recording_meta) / rec_fps, 3),
                "objs": current_frame_objs
            })
        except Exception:
            pass
    else:
        pre_roll_buffer.append(rec_frame)
        pre_roll_meta.append(current_frame_objs)
        pre_roll_times.append(current_time)
        while len(pre_roll_times) > 1 and (current_time - pre_roll_times[0]) > PRE_ROLL_SECONDS:
            pre_roll_buffer.popleft()
            pre_roll_meta.popleft()
            pre_roll_times.popleft()

    return frame, has_danger

def cleanup_recording(current_dt=None, fps=None):
    global is_recording, video_writer, has_valid_event_in_recording

    now = datetime.datetime.now() if current_dt is None else current_dt
    date_str = now.strftime("%d-%m-%Y")

    for tid, data in list(active_objects.items()):
        _finalize_violation_event(tid, data, date_str)
        has_valid_event_in_recording = True

    active_objects.clear()
    roi_dwell_tracker.clear()
    train_confirm_counts.clear()
    pre_roll_buffer.clear()
    pre_roll_meta.clear()
    pre_roll_times.clear()

    if is_recording and video_writer:
        video_writer.release()
        video_writer = None
        is_recording = False
        now_str = now.strftime("%Hh%Mm%Ss")
        day_str = recording_start_date_str if recording_start_date_str else (current_date_str if current_date_str else date_str)
        actual_fps = fps if (fps and fps > 0) else 30.0
        _finalize_recording_file(day_str, now_str, actual_fps)


def reset_tracker():
    svc_reset_tracker(model)

def generate_frames(stream_type):
    global pre_roll_buffer, pre_roll_meta, pre_roll_times

    with config.stream_lock:
        config.stream_gen_id[stream_type] = config.stream_gen_id.get(stream_type, 0) + 1
        my_gen_id = config.stream_gen_id[stream_type]

    with _generator_busy_lock:
        if not config.stream_active.get(stream_type) or config.stream_gen_id.get(stream_type) != my_gen_id:
            return

        cap = None
        if stream_type == "obs":
            obs_idx = find_obs_camera_index(config.obs_cam)
            print(f"[*] Đang khởi động camera Live Stream (Index {obs_idx})...")
            if not live_camera.start(obs_idx):
                if config.stream_gen_id.get(stream_type) == my_gen_id:
                    config.stream_active[stream_type] = False
                    config.ai_active[stream_type] = False
                    config.latest_data[stream_type]["alarm"] = False
                return
            fps = live_camera.fps
        else:
            cap = cv2.VideoCapture(config.TEMP_VIDEO_PATH)
            fps = cap.get(cv2.CAP_PROP_FPS)

        if fps is None or np.isnan(fps) or fps <= 0 or fps > 120:
            fps = 30.0
        delay = 1.0 / fps

        # Đặt kích thước buffer cho pre-roll (3 giây)
        max_buf = max(30, int(fps * PRE_ROLL_SECONDS))
        pre_roll_buffer = deque(maxlen=max_buf)
        pre_roll_meta = deque(maxlen=max_buf)
        pre_roll_times = deque(maxlen=max_buf)
        current_recording_meta.clear()

        frame_idx = 0
        base_video_datetime = datetime.datetime.now()
        current_dt = base_video_datetime

        reset_tracker()
        tracker_cfg = _resolve_tracker_cfg()

        camera_retry = 0
        try:
            while config.stream_active.get(stream_type) and config.stream_gen_id.get(stream_type) == my_gen_id:
                start_time = time.time()
                if stream_type == "obs":
                    ret, frame = live_camera.read()
                    if not ret or frame is None:
                        camera_retry += 1
                        if camera_retry < 60 and config.stream_active.get(stream_type) and config.stream_gen_id.get(stream_type) == my_gen_id:
                            time.sleep(0.02)
                            continue
                        break
                    camera_retry = 0
                else:
                    if cap is None or not cap.isOpened():
                        break
                    ret, frame = cap.read()
                    if not ret or frame is None:
                        # Video kết thúc -> Dừng luồng để chốt sự kiện và giải phóng tài nguyên
                        break

                frame_idx += 1
                if stream_type == "video":
                    video_time_sec = frame_idx / fps
                    current_time = video_time_sec
                    current_dt = base_video_datetime + datetime.timedelta(seconds=video_time_sec)
                else:
                    current_time = time.time()
                    current_dt = datetime.datetime.now()

                if config.ai_active[stream_type]:
                    if not config.roi_polygon or len(config.roi_polygon) < 3:
                        config.ai_active[stream_type] = False
                        if is_recording:
                            try:
                                cleanup_recording(current_dt, fps=fps)
                            except Exception:
                                pass
                        res_img = frame
                        config.latest_data[stream_type]["alarm"] = False
                    else:
                        conf = config.current_conf[stream_type]
                        low_conf = sync_tracker_thresholds(model, conf)
                        try:
                            results = model.track(
                                source=frame, conf=low_conf, imgsz=640,
                                device="cpu", verbose=False, persist=True,
                                tracker=tracker_cfg
                            )
                        except Exception as e_track:
                            print(f"[!] Lỗi theo dõi đối tượng AI (tracker): {e_track}")
                            results = None

                        try:
                            res_img, has_danger = process_and_draw(
                                frame, results, fps, stream_type=stream_type,
                                current_time=current_time, current_dt=current_dt, base_video_datetime=base_video_datetime
                            )
                            config.latest_data[stream_type]["alarm"] = has_danger
                        except Exception as e_proc:
                            print(f"[!] Cảnh báo lỗi xử lý AI (đã cách ly an toàn): {e_proc}")
                            res_img = draw_roi(frame.copy())
                            cv2.putText(res_img, f"{current_dt.strftime('%d-%m-%Y %H:%M:%S')}", (15, 35), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2, cv2.LINE_AA)
                            config.latest_data[stream_type]["alarm"] = False
                else:
                    if is_recording:
                        try:
                            cleanup_recording(current_dt, fps=fps)
                        except Exception:
                            pass
                    res_img = draw_roi(frame.copy())
                    cv2.putText(res_img, f"{current_dt.strftime('%d-%m-%Y %H:%M:%S')}", (15, 35), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2, cv2.LINE_AA)
                    config.latest_data[stream_type]["alarm"] = False

                ret_enc, buffer = cv2.imencode('.jpg', res_img, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
                if ret_enc:
                    frame_bytes = buffer.tobytes()
                    yield (b'--frame\r\n' b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

                elapsed = time.time() - start_time
                if elapsed < delay:
                    time.sleep(delay - elapsed)

        finally:
            if stream_type == "obs":
                # Không đóng phần cứng camera nếu đã có phiên Live View mới (ví dụ bấm F5) tiếp quản
                is_superseded_by_new_live = (
                    config.stream_active.get("obs") and config.stream_gen_id.get("obs") != my_gen_id
                )
                if not is_superseded_by_new_live:
                    live_camera.stop()
            elif cap:
                cap.release()
            cleanup_recording(current_dt, fps=fps)
            reset_tracker()
            if config.stream_gen_id.get(stream_type) == my_gen_id:
                config.stream_active[stream_type] = False
                config.ai_active[stream_type] = False
                config.latest_data[stream_type]["alarm"] = False
