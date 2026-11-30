"""
Thực nghiệm 3: Đánh giá Tăng tốc Phần cứng (PyTorch CPU vs OpenVINO CPU vs OpenVINO Intel Iris Xe iGPU)
cho 2 mô hình YOLO26s và YOLO26m trên 50 khung hình video dataset_test/test_exp.mp4 (sau 10 warmup).
"""

import os
import time
import cv2
import numpy as np
import pandas as pd
from ultralytics import YOLO
from ultralytics.nn import autobackend

EXP3_DIR = os.path.abspath(os.path.dirname(__file__))
BASE_DIR = os.path.abspath(os.path.join(EXP3_DIR, "..", ".."))
RESULTS_DIR = os.path.join(EXP3_DIR, "results")
VIDEO_PATH = os.path.join(BASE_DIR, "dataset_test", "test_exp.mp4")

MODEL_PAIRS = {
    "YOLO26s": {
        "pt": os.path.join(BASE_DIR, "models", "yolo26s", "model_pytorch", "train-railway-yolo26s-all.pt"),
        "ov": os.path.join(BASE_DIR, "models", "yolo26s", "model_openvino"),
    },
    "YOLO26m": {
        "pt": os.path.join(BASE_DIR, "models", "yolo26m", "model_pytorch", "yolo26m.pt"),
        "ov": os.path.join(BASE_DIR, "models", "yolo26m", "model_openvino"),
    },
}

# Patch AutoBackend để Ultralytics nhận diện thư mục model_openvino
_orig_model_type = autobackend.AutoBackend._model_type
autobackend.AutoBackend._model_type = staticmethod(
    lambda p, dnn=False: "openvino" if (_orig_model_type(p, dnn) is None and "openvino" in str(p).lower()) else _orig_model_type(p, dnn)
)


def get_hardware_info():
    info = {"cpu": "Standard CPU", "gpu": None, "has_ov_gpu": False, "has_cuda": False, "cuda_name": None}
    try:
        import torch
        if torch.cuda.is_available():
            info["has_cuda"], info["cuda_name"] = True, torch.cuda.get_device_name(0)
    except Exception:
        pass
    try:
        import openvino as ov
        core = ov.Core()
        if "CPU" in core.available_devices:
            info["cpu"] = core.get_property("CPU", "FULL_DEVICE_NAME")
        if "GPU" in core.available_devices:
            info["gpu"] = core.get_property("GPU", "FULL_DEVICE_NAME")
            info["has_ov_gpu"] = True
    except Exception:
        pass
    return info


def benchmark_target(model_path, frames, device, imgsz=640, warmup_iters=10):
    model = YOLO(model_path)
    for _ in range(warmup_iters):
        model(frames[0], verbose=False, device=device, imgsz=imgsz)

    latencies = []
    for f in frames:
        t0 = time.perf_counter()
        model(f, verbose=False, device=device, imgsz=imgsz)
        latencies.append((time.perf_counter() - t0) * 1000.0)

    avg_lat = float(np.mean(latencies))
    return {
        "avg_lat": round(avg_lat, 2),
        "med_lat": round(float(np.median(latencies)), 2),
        "min_lat": round(float(np.min(latencies)), 2),
        "max_lat": round(float(np.max(latencies)), 2),
        "p95_lat": round(float(np.percentile(latencies, 95)), 2),
        "fps": round(1000.0 / avg_lat, 1),
    }


def run_hardware_benchmark(num_frames=50):
    cap = cv2.VideoCapture(VIDEO_PATH)
    frames = []
    while cap.isOpened() and len(frames) < num_frames:
        ret, frame = cap.read()
        if not ret:
            break
        frames.append(frame)
    cap.release()

    hw = get_hardware_info()
    print(f"CPU: {hw['cpu']} | iGPU: {hw['gpu']} | CUDA: {hw['cuda_name']}")

    rows = []
    for model_name, paths in MODEL_PAIRS.items():
        print(f"\n>>> Benchmark phần cứng cho {model_name}:")
        targets = [
            ("PyTorch Framework (.pt)", "Intel CPU", "PyTorch (.pt) — Intel CPU", paths["pt"], "cpu"),
            ("Intel OpenVINO FP16 (.xml)", "Intel CPU", "OpenVINO FP16 — Intel CPU", paths["ov"], "cpu"),
        ]
        if hw["has_ov_gpu"]:
            targets.append(("Intel OpenVINO FP16 (.xml)", "Intel Iris Xe iGPU", "OpenVINO FP16 — Intel Iris Xe iGPU", paths["ov"], "intel:gpu"))
        if hw["has_cuda"]:
            targets.append(("PyTorch Framework (.pt)", hw["cuda_name"], "PyTorch (.pt) — NVIDIA CUDA", paths["pt"], "cuda"))

        baseline_lat = None
        for cfg_name, dev_name, cfg_label, m_path, dev_arg in targets:
            r = benchmark_target(m_path, frames, device=dev_arg)
            if baseline_lat is None:
                baseline_lat, speedup = r["avg_lat"], "1.00x (Gốc)"
            else:
                speedup = f"{baseline_lat / r['avg_lat']:.2f}x"

            rows.append({
                "Model": model_name, "Configuration": cfg_name, "Device": dev_name,
                "Config_Label": cfg_label, "Frames": len(frames),
                "Avg_Latency_ms": r["avg_lat"], "Median_Latency_ms": r["med_lat"],
                "P95_Latency_ms": r["p95_lat"], "Min_Latency_ms": r["min_lat"],
                "Max_Latency_ms": r["max_lat"], "FPS": r["fps"],
                "Speedup": speedup, "RealTime_25FPS": "Đạt" if r["fps"] >= 25.0 else "Không đạt",
            })
            print(f"    {cfg_label:<35} | Avg={r['avg_lat']}ms | P95={r['p95_lat']}ms | FPS={r['fps']} | Speedup={speedup}")

    os.makedirs(RESULTS_DIR, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(RESULTS_DIR, "hardware_benchmark.csv"), index=False)
    print("\n=== BẢNG TỔNG HỢP THỰC NGHIỆM 3 ===")
    print(df[["Model", "Configuration", "Device", "Avg_Latency_ms", "P95_Latency_ms", "FPS", "Speedup", "RealTime_25FPS"]].to_string(index=False))


if __name__ == "__main__":
    run_hardware_benchmark()
