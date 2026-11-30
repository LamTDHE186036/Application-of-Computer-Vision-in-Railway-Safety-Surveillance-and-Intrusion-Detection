"""
Thực nghiệm 5: Đo thời gian chạy 4 công đoạn của luồng xử lý Web
(cap.read -> model.track -> process_and_draw -> JPEG quality=80)
và chẩn đoán 3 nhóm nguyên nhân báo sót / lọc bỏ trên ROI.
"""

import csv
import json
import sys
import time
from pathlib import Path
import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = Path(__file__).resolve().parent / "results"
DEFAULT_VIDEO = PROJECT_ROOT / "data" / "recordings" / "25-11-2026" / "25-11-2026_09h55m59s_den_09h56m25s.mp4"

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app import config
from app.services.detector import MIN_CONFIRM_SECONDS, MIN_EVENT_DURATION, load_yolo_model, translate_class
from app.services.tracker import check_roi_intersection, reset_tracker, update_dwell_and_evaluate_violation
from app.utils.video_utils import draw_roi as util_draw_roi


def compute_stats(values):
    arr = np.asarray(values, dtype=np.float64)
    return {
        "mean": round(float(arr.mean()), 2),
        "median": round(float(np.median(arr)), 2),
        "p95": round(float(np.percentile(arr, 95)), 2),
        "max": round(float(arr.max()), 2),
    }


def bbox_iou(b1, b2):
    inter = max(0, min(b1[2], b2[2]) - max(b1[0], b2[0])) * max(0, min(b1[3], b2[3]) - max(b1[1], b2[1]))
    union = max(0, b1[2] - b1[0]) * max(0, b1[3] - b1[1]) + max(0, b2[2] - b2[0]) * max(0, b2[3] - b2[1]) - inter
    return inter / union if union > 0 else 0.0


def evaluate_web_pipeline(video_path=DEFAULT_VIDEO, warmup=20):
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Nạp đúng mô hình và cấu hình của ứng dụng Web
    model, device, active_model_name = load_yolo_model()
    roi_polygon = config.load_roi_from_file()
    conf_web = config.load_conf_from_file()
    selected_classes = set(config.load_classes_from_file())

    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    pts = np.array([[int(p["x"] * w), int(p["y"] * h)] for p in roi_polygon], np.int32)
    roi_mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(roi_mask, [pts], 255)

    t_reads, t_infers, t_posts, t_jpegs, t_totals = [], [], [], [], []
    track_history, roi_dwell, track_roi_stats = {}, {}, {}
    untracked_in_roi = 0

    reset_tracker(model)
    frame_idx = 0

    while True:
        # Bước 1: Đọc khung hình
        t0 = time.perf_counter()
        ret, frame = cap.read()
        t1 = time.perf_counter()
        if not ret:
            break
        frame_idx += 1
        t_sec = frame_idx / fps

        # Bước 2: Suy luận YOLO + ByteTrack
        t_inf0 = time.perf_counter()
        results = model.track(
            source=frame, conf=conf_web, imgsz=640, device=device,
            verbose=False, persist=True, tracker=config.BYTETRACK_FILE,
        )
        t_inf1 = time.perf_counter()

        # Bước 3: Kiểm tra ROI, cập nhật Dwell Time và vẽ lớp phủ
        t_post0 = time.perf_counter()
        vis = util_draw_roi(frame.copy(), roi_polygon)
        _ = vis.copy()

        if results and results[0].boxes is not None:
            names = results[0].names
            for box in results[0].boxes:
                obj_name = names[int(box.cls)]
                if obj_name not in selected_classes or obj_name == "train":
                    continue
                x1, y1, x2, y2 = map(int, box.xyxy[0].cpu().numpy())
                intersect = check_roi_intersection((x1, y1, x2, y2), roi_mask, pts, (h, w))

                if box.id is None:
                    untracked_in_roi += int(intersect)
                    continue

                tid = str(int(box.id[0]))
                track_history.setdefault(tid, []).append((frame_idx, t_sec, obj_name, [x1, y1, x2, y2], intersect))

                if intersect:
                    is_viol, suffix = update_dwell_and_evaluate_violation(
                        tid, t_sec, "train_approaching", 5.0, roi_dwell, MIN_CONFIRM_SECONDS
                    )
                    st = track_roi_stats.setdefault(tid, {"cls": obj_name, "first_f": frame_idx, "last_f": frame_idx, "first_t": t_sec, "last_t": t_sec, "frames_in_roi": 0})
                    st.update({"last_f": frame_idx, "last_t": t_sec, "frames_in_roi": st["frames_in_roi"] + 1})

                    color = (0, 0, 255) if is_viol else (0, 215, 255)
                    cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
                    cv2.putText(vis, f"{translate_class(obj_name)} - ID: {tid} {suffix}", (x1, max(15, y1 - 4)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
                elif tid in roi_dwell and t_sec - roi_dwell[tid]["last_seen"] > 1.5:
                    del roi_dwell[tid]

        t_post1 = time.perf_counter()

        # Bước 4: Mã hóa MJPEG (JPEG quality=80)
        t_jpg0 = time.perf_counter()
        cv2.imencode(".jpg", vis, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
        t_jpg1 = time.perf_counter()

        if frame_idx > warmup:
            t_reads.append((t1 - t0) * 1000.0)
            t_infers.append((t_inf1 - t_inf0) * 1000.0)
            t_posts.append((t_post1 - t_post0) * 1000.0)
            t_jpegs.append((t_jpg1 - t_jpg0) * 1000.0)
            t_totals.append((t_jpg1 - t0) * 1000.0)

    cap.release()

    # Chẩn đoán 3 nhóm nguyên nhân báo sót / lọc bỏ trong ROI
    lost_boxes = []
    ends, starts = [], []
    for tid, hist in track_history.items():
        roi_h = [e for e in hist if e[4]]
        if roi_h:
            starts.append((tid, roi_h[0]))
            ends.append((tid, roi_h[-1]))
        for i in range(1, len(roi_h)):
            gap = roi_h[i][0] - roi_h[i - 1][0] - 1
            if 1 <= gap <= 25:
                lost_boxes.append({"tid": tid, "cls": roi_h[i][2], "before_f": roi_h[i - 1][0], "after_f": roi_h[i][0], "gap_frames": gap})
    lost_boxes.sort(key=lambda x: -x["gap_frames"])

    id_switches = []
    for tid1, e1 in ends:
        for tid2, s2 in starts:
            if tid1 != tid2 and e1[2] == s2[2] and 1 <= s2[0] - e1[0] <= 12:
                ov = bbox_iou(e1[3], s2[3])
                c1 = ((e1[3][0] + e1[3][2]) / 2, (e1[3][1] + e1[3][3]) / 2)
                c2 = ((s2[3][0] + s2[3][2]) / 2, (s2[3][1] + s2[3][3]) / 2)
                dist = ((c1[0] - c2[0]) ** 2 + (c1[1] - c2[1]) ** 2) ** 0.5
                if ov >= 0.25 or dist < 70.0:
                    id_switches.append({"old_id": tid1, "new_id": tid2, "cls": e1[2], "gap_f": s2[0] - e1[0], "iou": round(ov, 2)})

    short_under_05, short_05_to_10, valid_over_10 = [], [], []
    for tid, st in track_roi_stats.items():
        dur = round(st["last_t"] - st["first_t"], 2)
        entry = {"tid": tid, "cls": st["cls"], "dur_s": dur, "frames_in_roi": st["frames_in_roi"]}
        if dur < MIN_CONFIRM_SECONDS:
            short_under_05.append(entry)
        elif dur < MIN_EVENT_DURATION:
            short_05_to_10.append(entry)
        else:
            valid_over_10.append(entry)

    # Xuất kết quả CSV & JSON vào results/
    s_read, s_inf, s_post, s_jpg, s_tot = map(compute_stats, (t_reads, t_infers, t_posts, t_jpegs, t_totals))
    tot_mean = s_tot["mean"] or 1.0
    rows = [
        ("1. Doc khung hinh (cap.read)", s_read["mean"], s_read["median"], s_read["p95"], round(s_read["mean"] / tot_mean * 100, 1)),
        ("2. Suy luan + Tracking (model.track)", s_inf["mean"], s_inf["median"], s_inf["p95"], round(s_inf["mean"] / tot_mean * 100, 1)),
        ("3. Nghiep vu ROI + Canh bao + Ve phu", s_post["mean"], s_post["median"], s_post["p95"], round(s_post["mean"] / tot_mean * 100, 1)),
        ("4. Ma hoa MJPEG (JPEG quality=80)", s_jpg["mean"], s_jpg["median"], s_jpg["p95"], round(s_jpg["mean"] / tot_mean * 100, 1)),
        ("Tong toan luong Web", s_tot["mean"], s_tot["median"], s_tot["p95"], 100.0),
    ]
    with open(RESULTS_DIR / "web_pipeline_runtime.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["stage", "mean_ms", "median_ms", "p95_ms", "share_pct"])
        writer.writerows(rows)

    eff_fps = round(1000.0 / tot_mean, 1)
    summary = {
        "model": active_model_name, "device": device, "video": video_path.name,
        "measured_frames": len(t_totals), "processing_fps": eff_fps,
        "timing": {"read": s_read, "infer_track": s_inf, "post_draw": s_post, "jpeg": s_jpg, "total": s_tot},
        "untracked_in_roi_count": untracked_in_roi,
        "lost_box_cases": lost_boxes, "id_switches": id_switches,
        "short_under_05": short_under_05, "short_05_to_10": short_05_to_10, "valid_over_10": valid_over_10,
    }
    with open(RESULTS_DIR / "web_pipeline_diagnostics.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("\n=== KẾT QUẢ ĐO LUỒNG WEB PIPELINE ===")
    for name, m, med, p95, pct in rows:
        print(f"  {name:<38} | mean={m:>6.2f} ms | median={med:>6.2f} ms | P95={p95:>6.2f} ms | {pct:>5.1f}%")
    print(f"  Processing FPS: {eff_fps} FPS | Lost boxes: {len(lost_boxes)} | ID switches: {len(id_switches)}")


if __name__ == "__main__":
    evaluate_web_pipeline()
