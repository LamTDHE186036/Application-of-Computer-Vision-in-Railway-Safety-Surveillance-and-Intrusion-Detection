import os
import json
import sys
import threading

# Xác định thư mục ứng dụng động:
# - Khi đóng gói bằng PyInstaller (sys.frozen = True):
#   os.path.dirname(sys.executable) chính là thư mục chứa file .exe thực tế
# - Khi chạy trong môi trường dev (python main.py):
#   BASE_DIR chính là thư mục gốc của dự án
if getattr(sys, 'frozen', False):
    BASE_DIR = os.path.dirname(sys.executable)
    BUNDLE_DIR = getattr(sys, '_MEIPASS', BASE_DIR)
else:
    BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    BUNDLE_DIR = BASE_DIR

# 1. Thư mục dữ liệu runtime trong data/ (LUÔN nằm ngang hàng với file .exe)
DATA_DIR = os.path.join(BASE_DIR, "data")
RECORDINGS_DIR = os.path.join(DATA_DIR, "recordings")
INTRUSION_LOGS_DIR = os.path.join(DATA_DIR, "intrusion_logs")
TEMP_VIDEO_PATH = os.path.join(BASE_DIR, "temp_video.mp4")

os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(RECORDINGS_DIR, exist_ok=True)
os.makedirs(INTRUSION_LOGS_DIR, exist_ok=True)

# 2. Thư mục cấu hình configs/ (Nằm ngang hàng với file .exe để tiện chỉnh sửa)
CONFIGS_DIR = os.path.join(BASE_DIR, "configs")
os.makedirs(CONFIGS_DIR, exist_ok=True)

ROI_FILE = os.path.join(CONFIGS_DIR, "roi.json")
DETECTION_FILE = os.path.join(CONFIGS_DIR, "detection.json")
BYTETRACK_FILE = os.path.join(CONFIGS_DIR, "bytetrack.yaml")

DEFAULT_CONF = 0.5
DEFAULT_DWELL_TIME = 5.0
DEFAULT_TRAIN_MODE = "train_approaching"

def _load_detection_json():
    if os.path.exists(DETECTION_FILE):
        try:
            with open(DETECTION_FILE, 'r', encoding='utf-8') as f:
                return json.load(f)
        except Exception:
            return {}
    return {}

def _save_detection_json(data):
    current = _load_detection_json()
    current.update(data)
    with open(DETECTION_FILE, 'w', encoding='utf-8') as f:
        json.dump(current, f, indent=2)

def load_roi_from_file():
    if os.path.exists(ROI_FILE):
        try:
            with open(ROI_FILE, 'r', encoding='utf-8') as f:
                data = json.load(f)
                return data.get("polygon", [])
        except Exception:
            return []
    return []

def save_roi_to_file(polygon):
    with open(ROI_FILE, 'w', encoding='utf-8') as f:
        json.dump({"polygon": polygon}, f, indent=2)

def load_conf_from_file():
    det_data = _load_detection_json()
    if "conf" in det_data:
        return float(det_data["conf"])
    return DEFAULT_CONF

def save_conf_to_file(conf):
    _save_detection_json({"conf": float(conf)})

def load_dwell_from_file():
    det_data = _load_detection_json()
    if "dwell_time" in det_data:
        return float(det_data["dwell_time"])
    return DEFAULT_DWELL_TIME

def save_dwell_to_file(dwell_time):
    _save_detection_json({"dwell_time": float(dwell_time)})

def load_train_mode_from_file():
    det_data = _load_detection_json()
    if "train_mode" in det_data:
        return det_data["train_mode"]
    return DEFAULT_TRAIN_MODE

def save_train_mode_to_file(mode):
    _save_detection_json({"train_mode": mode})

DEFAULT_OBS_CAM = "auto"

def load_obs_cam_from_file():
    det_data = _load_detection_json()
    if "obs_cam" in det_data and det_data["obs_cam"] is not None:
        return str(det_data["obs_cam"]).strip()
    return DEFAULT_OBS_CAM

def save_obs_cam_to_file(cam):
    _save_detection_json({"obs_cam": str(cam).strip()})


def load_detection_settings():
    det_data = _load_detection_json()
    return {
        "conf": float(det_data["conf"]) if "conf" in det_data else DEFAULT_CONF,
        "dwell_time": float(det_data["dwell_time"]) if "dwell_time" in det_data else DEFAULT_DWELL_TIME,
        "train_mode": det_data["train_mode"] if "train_mode" in det_data else DEFAULT_TRAIN_MODE,
        "obs_cam": str(det_data["obs_cam"]).strip() if det_data.get("obs_cam") is not None else DEFAULT_OBS_CAM,
    }


# --- KHỞI TẠO BIẾN TOÀN CỤC (GLOBAL STATE) ---
_initial_det = load_detection_settings()
roi_polygon = load_roi_from_file()
initial_conf = _initial_det["conf"]
dwell_time = _initial_det["dwell_time"]
train_mode = _initial_det["train_mode"]
obs_cam = _initial_det["obs_cam"]

latest_data = {
    "obs": {"alarm": False},
    "video": {"alarm": False}
}
stream_active = {"obs": False, "video": False}
stream_gen_id = {"obs": 0, "video": 0}
stream_lock = threading.Lock()
ai_active = {"obs": False, "video": False} 
current_conf = {
    "obs": initial_conf,
    "video": initial_conf
}

