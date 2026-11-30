"""
Thực nghiệm 2: Đánh giá & So sánh giải thuật Tracking đa đối tượng (MOT)
cho YOLO26s và YOLO26m trên 150 khung hình video dataset_test/test_exp.mp4:
1. Pure YOLO (Không Tracking)
2. BoT-SORT (Kalman Filter + bù chuyển động camera GMC)
3. ByteTrack (Liên kết 2 tầng IoU + Kalman Filter — Đề xuất)
"""

import os
import time
from collections import defaultdict
import cv2
import numpy as np
import pandas as pd
from ultralytics import YOLO
from ultralytics.nn import autobackend

EXP2_DIR = os.path.abspath(os.path.dirname(__file__))
BASE_DIR = os.path.abspath(os.path.join(EXP2_DIR, "..", ".."))
RESULTS_DIR = os.path.join(EXP2_DIR, "results")
VIDEO_PATH = os.path.join(BASE_DIR, "dataset_test", "test_exp.mp4")
BYTETRACK_CFG = os.path.join(EXP2_DIR, "bytetrack.yaml")

# Patch AutoBackend để Ultralytics nhận diện thư mục model_openvino
_orig_model_type = autobackend.AutoBackend._model_type
autobackend.AutoBackend._model_type = staticmethod(
    lambda p, dnn=False: "openvino" if (_orig_model_type(p, dnn) is None and "openvino" in str(p).lower()) else _orig_model_type(p, dnn)
)


def resolve_models():
    """Ưu tiên chạy OpenVINO FP16 trên Intel Iris Xe iGPU; dự phòng PyTorch CPU."""
    try:
        import openvino as ov
        if "GPU" in ov.Core().available_devices:
            return {
                "YOLO26s": os.path.join(BASE_DIR, "models", "yolo26s", "model_openvino"),
                "YOLO26m": os.path.join(BASE_DIR, "models", "yolo26m", "model_openvino"),
            }, "openvino", "intel:gpu"
    except Exception:
        pass
    return {
        "YOLO26s": os.path.join(BASE_DIR, "models", "yolo26s", "model_pytorch", "train-railway-yolo26s-all.pt"),
        "YOLO26m": os.path.join(BASE_DIR, "models", "yolo26m", "model_pytorch", "yolo26m.pt"),
    }, "pytorch", "cpu"


def reset_trackers(model):
    if hasattr(model, "predictor") and hasattr(model.predictor, "trackers"):
        for t in model.predictor.trackers:
            if hasattr(t, "reset"):
                t.reset()


def evaluate_tracking_mode(model, mode, frames, device, warmup_iters=10, conf=0.25, imgsz=640):
    if hasattr(model, "predictor") and model.predictor is not None:
        reset_trackers(model)
        if hasattr(model.predictor, "trackers"):
            delattr(model.predictor, "trackers")

    def run_one(frame):
        if mode == "none":
            return model.predict(frame, imgsz=imgsz, device=device, verbose=False, conf=conf)
        tracker_yaml = "botsort.yaml" if mode == "botsort" else BYTETRACK_CFG
        return model.track(frame, tracker=tracker_yaml, imgsz=imgsz, device=device, verbose=False, conf=conf, persist=True)

    # Warmup riêng cho từng chế độ rồi reset sạch trạng thái tracker
    for _ in range(warmup_iters):
        run_one(frames[0])
    reset_trackers(model)

    latencies, unique_ids, id_frames = [], set(), defaultdict(list)
    for f_idx, frame in enumerate(frames):
        t0 = time.perf_counter()
        results = run_one(frame)
        latencies.append((time.perf_counter() - t0) * 1000.0)

        if mode != "none" and results and results[0].boxes is not None and results[0].boxes.id is not None:
            for tid in results[0].boxes.id.int().cpu().tolist():
                unique_ids.add(tid)
                id_frames[tid].append(f_idx)

    avg_lat = float(np.mean(latencies))
    p95_lat = float(np.percentile(latencies, 95))
    fps = 1000.0 / avg_lat if avg_lat > 0 else 0.0

    if mode == "none" or not unique_ids:
        avg_lifespan, frags = 0.0, 0
        dwell_status = "Không thể đo (Không có ID)"
    else:
        avg_lifespan = float(np.mean([len(fl) for fl in id_frames.values()]))
        frags = sum(1 for fl in id_frames.values() for i in range(1, len(fl)) if fl[i] - fl[i - 1] > 1)
        dwell_status = f"Khả thi (Lưu bình quân {avg_lifespan:.1f} frames/ID)"

    return {
        "avg_latency_ms": round(avg_lat, 2),
        "p95_latency_ms": round(p95_lat, 2),
        "fps": round(fps, 1),
        "total_unique_ids": len(unique_ids) if mode != "none" else "N/A",
        "avg_lifespan_frames": round(avg_lifespan, 1),
        "id_fragmentations": frags if mode != "none" else "N/A",
        "dwell_support": dwell_status,
    }


def run_experiment(num_frames=150):
    models, backend, device = resolve_models()

    # Nạp sẵn 150 frames vào RAM để loại trừ độ trễ đọc ổ cứng
    cap = cv2.VideoCapture(VIDEO_PATH)
    frames = []
    while cap.isOpened() and len(frames) < num_frames:
        ret, frame = cap.read()
        if not ret:
            break
        frames.append(frame)
    cap.release()

    mode_specs = [("none", "Pure YOLO (No Tracking)"), ("botsort", "BoT-SORT"), ("bytetrack", "ByteTrack (Đề xuất)")]
    all_rows = []

    for model_name, model_path in models.items():
        print(f"\n>>> Đánh giá MOT cho {model_name} ({backend} / {device})")
        shared_model = YOLO(model_path)
        for _ in range(20):
            shared_model.predict(frames[0], imgsz=640, device=device, verbose=False, conf=0.25)

        base_lat = 0.0
        for mode_key, mode_label in mode_specs:
            res = evaluate_tracking_mode(shared_model, mode_key, frames, device)
            if mode_key == "none":
                base_lat, overhead = res["avg_latency_ms"], 0.0
            else:
                overhead = round(res["avg_latency_ms"] - base_lat, 2)

            all_rows.append({
                "Model": model_name, "Method": mode_label, "Backend": f"{backend} ({device})",
                "Frames": len(frames), "Latency_ms": res["avg_latency_ms"],
                "P95_Latency_ms": res["p95_latency_ms"], "Overhead_ms": overhead,
                "FPS": res["fps"], "Unique_IDs": res["total_unique_ids"],
                "Avg_Lifespan_Frames": res["avg_lifespan_frames"],
                "ID_Fragmentations": res["id_fragmentations"], "Dwell_Support": res["dwell_support"],
            })
            print(f"    {mode_label:<25} | Avg={res['avg_latency_ms']}ms | P95={res['p95_latency_ms']}ms | Overhead={overhead:+.2f}ms | FPS={res['fps']}")

    os.makedirs(RESULTS_DIR, exist_ok=True)
    df = pd.DataFrame(all_rows)
    df.to_csv(os.path.join(RESULTS_DIR, "tracker_comparison.csv"), index=False)
    print("\n=== BẢNG TỔNG KẾT THỰC NGHIỆM 2 ===")
    print(df.to_string(index=False))


if __name__ == "__main__":
    run_experiment()
