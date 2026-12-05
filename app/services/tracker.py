import cv2


def reset_tracker(model):
    """
    Khôi phục trạng thái bộ theo dõi ByteTrack khi đổi stream hoặc lặp lại video
    """
    try:
        if hasattr(model, 'predictor') and hasattr(model.predictor, 'trackers'):
            for t in model.predictor.trackers:
                if hasattr(t, 'reset'):
                    t.reset()
    except Exception:
        pass


def sync_tracker_thresholds(model, high_conf):
    """
    Đồng bộ ngưỡng tin cậy người dùng chọn (high_conf) vào bộ theo dõi 2 tầng ByteTrack:
    - Tầng 1 & Khởi tạo ID mới (track_high_thresh, new_track_thresh) = high_conf
    - Tầng 2 cứu đối tượng bị che khuất tạm thời (track_low_thresh) = min(0.1, high_conf * 0.5)
    Trả về ngưỡng đầu vào low_conf để truyền vào model.track(conf=low_conf).
    """
    high_conf = float(high_conf)
    low_conf = round(min(0.1, high_conf * 0.5), 3)
    try:
        if hasattr(model, 'predictor') and hasattr(model.predictor, 'trackers'):
            for t in model.predictor.trackers:
                if hasattr(t, 'args'):
                    t.args.track_high_thresh = high_conf
                    t.args.new_track_thresh = high_conf
                    t.args.track_low_thresh = low_conf
    except Exception:
        pass
    return low_conf


def check_roi_intersection(box_xyxy, roi_mask, frame_shape):
    """
    Kiểm tra xem bounding box có giao cắt với vùng ROI hay không
    bằng phương pháp mặt nạ nhị phân (Binary Mask Overlap).
    """
    h, w = frame_shape[:2]
    x1, y1, x2, y2 = box_xyxy
    y1_c, y2_c = max(0, y1), min(h, y2)
    x1_c, x2_c = max(0, x1), min(w, x2)

    if y1_c < y2_c and x1_c < x2_c:
        box_mask = roi_mask[y1_c:y2_c, x1_c:x2_c]
        return cv2.countNonZero(box_mask) > 0
    return False

def update_dwell_and_evaluate_violation(
    track_id, current_time, current_train_mode, dwell_limit,
    roi_dwell_tracker, min_confirm_seconds=0.5
):
    """
    Cập nhật thời gian lưu trú trong ROI và đánh giá trạng thái vi phạm:
    - Chế độ 1 (train_approaching): Vi phạm khi đối tượng ở trong ROI >= min_confirm_seconds (0.5s chống nháy bbox)
    - Chế độ 2 (no_train): Chỉ vi phạm khi ở trong ROI quá dwell_limit giây
    """
    if track_id not in roi_dwell_tracker:
        roi_dwell_tracker[track_id] = {
            "enter_time": current_time,
            "last_seen": current_time
        }
    else:
        roi_dwell_tracker[track_id]["last_seen"] = current_time

    dwell_duration = current_time - roi_dwell_tracker[track_id]["enter_time"]

    if current_train_mode == 'train_approaching':
        is_violation = dwell_duration >= min_confirm_seconds
        label_suffix = f"({dwell_duration:.1f}s)"
    else:
        if dwell_duration >= dwell_limit:
            is_violation = True
            label_suffix = f"(DUNG {dwell_duration:.0f}s)"
        else:
            is_violation = False
            label_suffix = f"({dwell_duration:.1f}s/{dwell_limit:.0f}s)"

    return is_violation, label_suffix
