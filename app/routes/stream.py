import os
import cv2
import base64
from flask import Blueprint, request, jsonify, Response, render_template, send_from_directory

from app import config
from app.services import detector

stream_bp = Blueprint('stream', __name__)

@stream_bp.route('/')
def index():
    return render_template('index.html')

@stream_bp.route('/audio_alerts/<path:filename>')
def serve_audio(filename):
    audio_dir = os.path.join(config.BASE_DIR, "audio_alerts")
    return send_from_directory(audio_dir, filename)

@stream_bp.route('/upload_video', methods=['POST'])
def upload_video():
    if 'video' not in request.files:
        return jsonify({"status": "error", "message": "Không tìm thấy file video trong yêu cầu tải lên."}), 400

    file = request.files['video']
    if not file or file.filename == '':
        return jsonify({"status": "error", "message": "Chưa chọn tệp video hoặc tên tệp không hợp lệ."}), 400

    # Dừng luồng stream cũ nếu có để tránh khóa tệp trên Windows
    config.stream_active['video'] = False
    import time
    time.sleep(0.1)

    try:
        file.save(config.TEMP_VIDEO_PATH)
    except Exception as e:
        return jsonify({"status": "error", "message": f"Lỗi khi lưu video lên hệ thống: {str(e)}"}), 500
    
    cap = cv2.VideoCapture(config.TEMP_VIDEO_PATH)
    ret, frame = cap.read()
    cap.release()
    if ret and frame is not None:
        _, buffer = cv2.imencode('.jpg', frame)
        img_b64 = base64.b64encode(buffer).decode('utf-8')
        return jsonify({"status": "OK", "frame": f"data:image/jpeg;base64,{img_b64}"})
    return jsonify({"status": "error", "message": "Không thể giải mã khung hình từ video. Vui lòng kiểm tra định dạng tệp."}), 400

@stream_bp.route('/delete_video', methods=['POST'])
def delete_video():
    try:
        if os.path.exists(config.TEMP_VIDEO_PATH):
            os.remove(config.TEMP_VIDEO_PATH)
        return jsonify({"status": "success"})
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)})

@stream_bp.route('/start_stream/<stream_type>')
def start_stream(stream_type):
    if stream_type not in config.stream_active:
        return "Invalid stream type", 400
    for k in config.stream_active:
        if k != stream_type:
            config.stream_active[k] = False
    config.stream_active[stream_type] = True
    config.ai_active[stream_type] = request.args.get('ai', '1') == '1'
    raw_conf = request.args.get('conf')
    config.current_conf[stream_type] = float(raw_conf) if raw_conf is not None else config.load_conf_from_file()
    return "Started"

@stream_bp.route('/set_ai/<stream_type>')
def set_ai(stream_type):
    if stream_type not in config.ai_active:
        return "Invalid stream type", 400
    config.ai_active[stream_type] = request.args.get('ai', '1') == '1'
    return "OK"

@stream_bp.route('/stop_stream/<stream_type>')
def stop_stream(stream_type):
    if stream_type not in config.stream_active:
        return "Invalid stream type", 400
    config.stream_active[stream_type] = False
    if stream_type == "obs":
        try:
            from app.utils.camera_utils import live_camera
            live_camera.stop()
        except Exception:
            pass
    return "Stopped"

@stream_bp.route('/video_feed/<stream_type>')
def video_feed(stream_type):
    if stream_type not in config.stream_active:
        return "Invalid stream type", 400
    return Response(detector.generate_frames(stream_type), mimetype='multipart/x-mixed-replace; boundary=frame')

@stream_bp.route('/get_data/<stream_type>')
def get_data(stream_type):
    alarm_state = config.latest_data.get(stream_type, {}).get("alarm", False)
    return jsonify({
        "text": detector.generate_html(),
        "alarm": bool(alarm_state),
        "stream_active": bool(config.stream_active.get(stream_type, False))
    })

@stream_bp.route('/get_events', methods=['GET'])
def get_events():
    return jsonify({
        "text": detector.generate_html()
    })
