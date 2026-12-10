from flask import Blueprint, request, jsonify
from app import config
from app.utils.camera_utils import get_system_cameras, find_obs_camera_index

settings_bp = Blueprint('settings', __name__)

@settings_bp.route('/get_config', methods=['GET'])
def get_config():
    det = config.load_detection_settings()
    return jsonify({
        "polygon": config.load_roi_from_file(),
        "conf": det["conf"],
        "dwell_time": det["dwell_time"],
        "train_mode": det["train_mode"],
        "obs_cam": det["obs_cam"]
    })

@settings_bp.route('/get_cameras', methods=['GET'])
def get_cameras():
    return jsonify({
        "cameras": get_system_cameras()
    })

@settings_bp.route('/set_train_mode', methods=['POST'])
def set_train_mode():
    data = request.json or {}
    mode = data.get('train_mode', 'train_approaching')
    if mode in ['train_approaching', 'no_train']:
        config.train_mode = mode
        config.save_train_mode_to_file(mode)
    return jsonify({"status": "success", "train_mode": config.train_mode})

@settings_bp.route('/set_roi', methods=['POST'])
def set_roi():
    data = request.json
    if data and data.get('enabled'):
        config.roi_polygon = data['polygon']
        config.save_roi_to_file(config.roi_polygon)
    else:
        config.roi_polygon = []
        config.save_roi_to_file([]) 
        
    return jsonify({"status": "success"})

@settings_bp.route('/set_settings', methods=['POST'])
def set_settings():
    data = request.json or {}
    if 'conf' in data:
        val = float(data['conf'])
        config.current_conf["obs"] = val
        config.current_conf["video"] = val
        config.save_conf_to_file(val)
    if 'dwell_time' in data:
        val = max(1.0, float(data['dwell_time']))
        config.dwell_time = val
        config.save_dwell_to_file(val)
    if 'obs_cam' in data:
        cam = str(data['obs_cam']).strip()
        config.obs_cam = cam
        config.save_obs_cam_to_file(cam)
        # Nếu đang phát live camera, chuyển nguồn camera ngay lập tức và reset tracker
        if config.stream_active.get("obs"):
            try:
                from app.utils.camera_utils import live_camera
                from app.services import detector
                target_idx = find_obs_camera_index(cam)
                if not live_camera.start(target_idx):
                    return jsonify({"status": "error", "message": f"Không thể mở camera cổng {target_idx}"}), 500
                detector.reset_tracker()
            except Exception as e:
                print(f"[!] Lỗi chuyển đổi camera: {e}")
    return jsonify({"status": "success"})
