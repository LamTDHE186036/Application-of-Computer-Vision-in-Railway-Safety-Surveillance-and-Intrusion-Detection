import os
import cv2
import datetime
import subprocess
import threading
import queue
import time

import sys
import shutil

_cached_ffmpeg_cmd = None

_video_queue = queue.Queue()
_worker_thread = None
_worker_lock = threading.Lock()
_is_converting = False
_stop_worker_signal = False

def get_ffmpeg_path():
    """
    Tự động dò tìm đường dẫn ffmpeg khả dụng theo thứ tự ưu tiên:
    1. Trong thư mục ứng dụng (ngang hàng với .exe hoặc main.py), kể cả thư mục con bin/
    2. Từ thư viện imageio_ffmpeg
    3. Từ biến môi trường PATH hệ thống
    """
    global _cached_ffmpeg_cmd
    if _cached_ffmpeg_cmd and os.path.isfile(_cached_ffmpeg_cmd):
        return _cached_ffmpeg_cmd

    from app import config  # import tại chỗ để tránh vòng lặp import (app -> routes -> detector -> video_utils)
    for fname in ("ffmpeg.exe", "ffmpeg"):
        for candidate in (os.path.join(config.BASE_DIR, fname), os.path.join(config.BASE_DIR, "bin", fname)):
            if os.path.isfile(candidate):
                _cached_ffmpeg_cmd = candidate
                return candidate

    # Dò từ imageio_ffmpeg nếu có
    try:
        import imageio_ffmpeg
        p = imageio_ffmpeg.get_ffmpeg_exe()
        if p and os.path.isfile(p):
            _cached_ffmpeg_cmd = p
            return p
    except Exception:
        pass

    # Dò từ PATH hệ thống
    sys_path = shutil.which("ffmpeg")
    if sys_path:
        _cached_ffmpeg_cmd = sys_path
        return sys_path

    return None

def safe_rename_with_retry(src, dst, max_retries=10, delay=0.05):
    """
    Đổi tên file an toàn trên Windows với cơ chế thử lại nếu bị hệ điều hành giữ khóa tạm thời (File Lock).
    """
    if not os.path.exists(src):
        return False

    for _ in range(max_retries):
        try:
            if os.path.exists(dst):
                try:
                    os.remove(dst)
                except Exception:
                    pass
            os.rename(src, dst)
            return True
        except (PermissionError, OSError):
            time.sleep(delay)

    # Thử lần cuối bằng os.replace
    try:
        os.replace(src, dst)
        return True
    except Exception as e:
        print(f"[!] Không thể đổi tên file '{os.path.basename(src)}' sang '{os.path.basename(dst)}': {e}")
        return False

def _process_single_video(video_path, source_fps=None, target_fps=None):
    if not os.path.exists(video_path):
        return

    ffmpeg_bin = get_ffmpeg_path()
    if not ffmpeg_bin:
        print(f"[!] Cảnh báo: Không tìm thấy ffmpeg.exe! Video '{os.path.basename(video_path)}' giữ nguyên định dạng gốc.")
        return

    tmp_converted = video_path + ".h264.mp4"
    cmd = [ffmpeg_bin, '-y', '-i', video_path]
    if source_fps and target_fps and source_fps > 0 and target_fps > 0:
        speed_factor = float(source_fps) / float(target_fps)
        # Chỉ cân chỉnh tốc độ khi FPS thực tế lệch > 5% so với tốc độ ghi
        if abs(speed_factor - 1.0) > 0.05:
            out_fps = max(15, min(30, int(round(target_fps))))
            cmd.extend(['-filter:v', f'setpts={speed_factor:.6f}*PTS', '-r', str(out_fps)])
    cmd.extend([
        '-c:v', 'libx264', '-preset', 'ultrafast',
        '-pix_fmt', 'yuv420p',
        '-movflags', '+faststart',
        tmp_converted
    ])

    creation_flags = 0
    if sys.platform.startswith('win'):
        creation_flags = getattr(subprocess, 'CREATE_NO_WINDOW', 0x08000000)

    try:
        res = subprocess.run(
            cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=creation_flags
        )
        if res.returncode == 0 and os.path.exists(tmp_converted) and os.path.getsize(tmp_converted) > 1000:
            # Cơ chế thử lại thông minh (Retry Loop) chống xung đột khóa file trên Windows
            replaced = False
            for _ in range(12):  # Thử tối đa trong 6 giây (12 x 0.5s)
                try:
                    os.replace(tmp_converted, video_path)
                    replaced = True
                    print(f"[*] Đã chuyển đổi thành công video sang chuẩn web H.264: {os.path.basename(video_path)}")
                    break
                except (PermissionError, OSError):
                    time.sleep(0.5)

            if not replaced:
                # Nếu file đang bị trình duyệt / Flask mở đọc, KHÔNG XÓA tmp_converted!
                # Giữ nguyên tmp_converted để route serve_history_video tự động phục vụ tệp H.264 này
                print(f"[*] Tệp '{os.path.basename(video_path)}' đang được phát, đã giữ nguyên bản H.264 để tự động thay thế sau.")
        elif os.path.exists(tmp_converted):
            try:
                os.remove(tmp_converted)
            except Exception:
                pass
    except Exception as e:
        print(f"[!] Lỗi khi thực hiện chuyển đổi video bằng ffmpeg: {e}")
        if os.path.exists(tmp_converted):
            try:
                os.remove(tmp_converted)
            except Exception:
                pass

def _video_worker_loop():
    global _is_converting
    while True:
        try:
            job = _video_queue.get(timeout=1.0)
        except queue.Empty:
            if _stop_worker_signal:
                break
            continue

        _is_converting = True
        try:
            if isinstance(job, tuple):
                video_path, source_fps, target_fps = job
            else:
                video_path, source_fps, target_fps = job, None, None
            _process_single_video(video_path, source_fps=source_fps, target_fps=target_fps)
        finally:
            _is_converting = False
            _video_queue.task_done()

def _ensure_worker_started():
    global _worker_thread
    with _worker_lock:
        if _worker_thread is None or not _worker_thread.is_alive():
            _worker_thread = threading.Thread(target=_video_worker_loop, daemon=True, name="FFmpegWorker")
            _worker_thread.start()

def convert_video_to_h264_async(video_path, source_fps=None, target_fps=None):
    """
    Đưa video vào hàng đợi (Queue) để Worker chuyển đổi tuần tự sang H.264 (+faststart),
    đảm bảo chỉ chạy tối đa 1 tiến trình ffmpeg tại 1 thời điểm, tránh tràn CPU/RAM.
    """
    if not video_path:
        return
    _ensure_worker_started()
    _video_queue.put((video_path, source_fps, target_fps))
    pending = _video_queue.qsize()
    if pending > 1:
        print(f"[*] Đã đưa video '{os.path.basename(video_path)}' vào hàng đợi chuyển đổi H.264 (Đang chờ: {pending} video).")

def wait_for_video_converter(timeout=30):
    """
    Đợi Worker giải quyết nốt các video còn tồn trong hàng đợi trước khi tắt ứng dụng.
    """
    global _stop_worker_signal
    total_pending = _video_queue.unfinished_tasks
    if total_pending <= 0 and not _is_converting:
        return

    print("\n" + "=" * 65)
    print("  [*] Đang hoàn tất lưu các video cuối cùng, vui lòng chờ vài giây...")
    print(f"      (Còn lại: {total_pending} video cần chuyển đổi sang H.264)")
    print("=" * 65)

    start_t = time.time()
    while _video_queue.unfinished_tasks > 0 or _is_converting:
        if time.time() - start_t > timeout:
            print("[!] Cảnh báo: Hết thời gian chờ xử lý video, ứng dụng sẽ đóng.")
            break
        time.sleep(0.3)

    _stop_worker_signal = True
    print("[*] Đã hoàn tất toàn bộ video trong hàng đợi.")

def format_time_str(t, stream_type="obs", base_dt=None):
    """
    Định dạng thời gian theo hệ quy chiếu video hoặc đồng hồ thực (HH:MM:SS)
    """
    if stream_type == "video" and base_dt is not None:
        return (base_dt + datetime.timedelta(seconds=float(t))).strftime("%H:%M:%S")
    try:
        return datetime.datetime.fromtimestamp(float(t)).strftime("%H:%M:%S")
    except Exception:
        return datetime.datetime.now().strftime("%H:%M:%S")

def format_file_time_str(t, stream_type="obs", base_dt=None):
    """
    Định dạng thời gian để đặt tên file an toàn (HHhMMmSSs)
    """
    if stream_type == "video" and base_dt is not None:
        return (base_dt + datetime.timedelta(seconds=float(t))).strftime("%Hh%Mm%Ss")
    try:
        return datetime.datetime.fromtimestamp(float(t)).strftime("%Hh%Mm%Ss")
    except Exception:
        return datetime.datetime.now().strftime("%Hh%Mm%Ss")

def draw_roi(frame, pts=None):
    """
    Vẽ vùng nhận diện ROI (vàng mờ và viền vàng cam) lên khung hình.
    `pts` là mảng tọa độ đỉnh đã tính sẵn (cache) trong detector._get_roi_geometry();
    nếu chưa có ROI (pts = None) thì trả nguyên khung hình.
    """
    if pts is None:
        return frame

    overlay = frame.copy()
    cv2.fillPoly(overlay, [pts], (0, 255, 255))
    cv2.addWeighted(overlay, 0.15, frame, 0.85, 0, frame)
    cv2.polylines(frame, [pts], True, (0, 200, 255), 2)
    return frame
