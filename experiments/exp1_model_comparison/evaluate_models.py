"""
Thực nghiệm 1: Đánh giá & So sánh 3 mô hình nhận diện (YOLO11s vs YOLO26s vs YOLO26m)
trên 3 tập dữ liệu kiểm thử độc lập thuộc dataset_test/ (404 ảnh / 1.238 đối tượng).
"""

import os
import time
import tempfile
import yaml
import pandas as pd
import torch
from ultralytics import YOLO
from ultralytics.models.yolo.detect import DetectionValidator
from ultralytics.utils.metrics import ConfusionMatrix
from ultralytics.utils.torch_utils import get_flops, get_num_params

EXP1_DIR = os.path.abspath(os.path.dirname(__file__))
BASE_DIR = os.path.abspath(os.path.join(EXP1_DIR, "..", ".."))
RESULTS_DIR = os.path.join(EXP1_DIR, "results")

MODELS = {
    "YOLO11s": os.path.join(BASE_DIR, "research", "finetune", "train_yolo11s", "yolo11s.pt"),
    "YOLO26s": os.path.join(BASE_DIR, "models", "yolo26s", "model_pytorch", "train-railway-yolo26s-all.pt"),
    "YOLO26m": os.path.join(BASE_DIR, "models", "yolo26m", "model_pytorch", "yolo26m.pt"),
}

DATASETS = {
    "roboflow_crossing": os.path.join(BASE_DIR, "dataset_test", "roboflow_crossing", "data.yaml"),
    "rcd_ground": os.path.join(BASE_DIR, "dataset_test", "rcd_ground", "data.yaml"),
    "rcd_elevated": os.path.join(BASE_DIR, "dataset_test", "rcd_elevated", "data.yaml"),
}


def normalize_names(names_obj):
    if isinstance(names_obj, dict):
        return {int(k): str(v) for k, v in names_obj.items()}
    return {i: str(v) for i, v in enumerate(names_obj)}


def prepare_dataset_yaml(ds_yaml, temp_dir):
    """Tạo file YAML tạm trỏ đúng thư mục images/ mà không sửa dataset_test gốc."""
    ds_dir = os.path.abspath(os.path.dirname(ds_yaml))
    with open(ds_yaml, "r", encoding="utf-8") as fp:
        cfg = yaml.safe_load(fp) or {}
    cfg.update({"path": ds_dir, "train": "images", "val": "images", "test": "images"})
    tmp_yaml = os.path.join(temp_dir, f"{os.path.basename(ds_dir)}.yaml")
    with open(tmp_yaml, "w", encoding="utf-8") as fp:
        yaml.safe_dump(cfg, fp, sort_keys=False, allow_unicode=True)
    return tmp_yaml


class MappedDetectionValidator(DetectionValidator):
    """Ánh xạ 1-1 ID lớp theo tên lớp giữa mô hình (5 lớp) và từng tập kiểm thử."""

    def init_metrics(self, model):
        super().init_metrics(model)
        m_names = normalize_names(model.names)
        ds_names = normalize_names(self.data.get("names", model.names))
        ds_name_to_id = {v.lower().strip(): k for k, v in ds_names.items()}

        lut = torch.full((max(m_names) + 1,), -1, dtype=torch.long)
        for m_id, m_name in m_names.items():
            lut[m_id] = ds_name_to_id.get(m_name.lower().strip(), -1)
        self._class_lut = lut

        self.names = ds_names
        self.nc = len(ds_names)
        self.class_map = list(range(1, self.nc + 1))
        self.metrics.names = ds_names
        self.confusion_matrix = ConfusionMatrix(names=ds_names)

    def postprocess(self, preds):
        outputs = super().postprocess(preds)
        remapped = []
        for pred in outputs:
            cls_t = pred["cls"]
            if cls_t.numel() == 0:
                remapped.append(pred)
                continue
            lut = self._class_lut.to(cls_t.device)
            mapped = lut[cls_t.long()]
            keep = mapped >= 0
            remapped.append({
                "bboxes": pred["bboxes"][keep],
                "conf": pred["conf"][keep],
                "cls": mapped[keep].to(cls_t.dtype),
                "extra": pred["extra"][keep],
            })
        return remapped


def inspect_model_specs(model_name, model_path, model_obj):
    file_size_mb = os.path.getsize(model_path) / (1024 * 1024)
    n_layers = len(list(model_obj.model.modules()))
    n_params = get_num_params(model_obj.model)
    gflops = float(get_flops(model_obj.model, imgsz=640))
    return {
        "Model": model_name,
        "Path": os.path.relpath(model_path, BASE_DIR),
        "File_Size_MB": round(file_size_mb, 2),
        "Layers": int(n_layers),
        "Params_M": round(float(n_params) / 1e6, 2),
        "GFLOPs": round(gflops, 2),
        "Num_Classes": len(model_obj.names),
    }


def extract_per_class_metrics(val_results):
    ds_classes = normalize_names(val_results.names)
    ap_indices = [int(c) for c in getattr(val_results.box, "ap_class_index", [])]
    idx_to_pos = {c_idx: pos for pos, c_idx in enumerate(ap_indices)}
    nt_per_class = getattr(val_results, "nt_per_class", None)

    rows = []
    for c_idx, c_name in sorted(ds_classes.items()):
        targets = int(nt_per_class[c_idx]) if (nt_per_class is not None and c_idx < len(nt_per_class)) else 0
        if c_idx in idx_to_pos and targets > 0:
            p_c, r_c, ap50_c, ap50_95_c = val_results.box.class_result(idx_to_pos[c_idx])
            f1_c = (2 * p_c * r_c / (p_c + r_c)) if (p_c + r_c) > 0 else 0.0
            rows.append({
                "Class": c_name, "Targets": targets,
                "Precision": round(float(p_c), 4), "Recall": round(float(r_c), 4),
                "F1": round(float(f1_c), 4), "mAP50": round(float(ap50_c), 4),
                "mAP50-95": round(float(ap50_95_c), 4),
            })
    return rows


def run_evaluation(batch_size=1, imgsz=640, device="cpu"):
    os.makedirs(RESULTS_DIR, exist_ok=True)
    spec_rows, summary_rows, class_rows = [], [], []
    model_order = list(MODELS.keys())

    with tempfile.TemporaryDirectory(prefix="railsafe_val_") as tmp_dir:
        resolved_datasets = {name: prepare_dataset_yaml(path, tmp_dir) for name, path in DATASETS.items()}

        for model_name, model_path in MODELS.items():
            print(f"\n>>> Đánh giá mô hình {model_name}: {model_path}")
            model = YOLO(model_path)
            spec_rows.append(inspect_model_specs(model_name, model_path, model))

            for ds_name, eval_yaml in resolved_datasets.items():
                t0 = time.perf_counter()
                val_res = model.val(
                    validator=MappedDetectionValidator,
                    data=eval_yaml, batch=batch_size, imgsz=imgsz, device=device,
                    plots=False, save=False, verbose=False,
                )
                val_time = time.perf_counter() - t0

                p, r = float(val_res.box.mp), float(val_res.box.mr)
                f1 = (2 * p * r / (p + r)) if (p + r) > 0 else 0.0
                inf_ms = float(val_res.speed.get("inference", 0.0))
                tot_ms = sum(float(val_res.speed.get(k, 0.0)) for k in ("preprocess", "inference", "postprocess"))
                targets = int(val_res.nt_per_class.sum()) if getattr(val_res, "nt_per_class", None) is not None else 0

                summary_rows.append({
                    "Model": model_name, "Dataset": ds_name, "Targets": targets,
                    "Precision": round(p, 4), "Recall": round(r, 4), "F1": round(f1, 4),
                    "mAP50": round(float(val_res.box.map50), 4), "mAP50-95": round(float(val_res.box.map), 4),
                    "Inference_ms": round(inf_ms, 2), "Total_Latency_ms": round(tot_ms, 2),
                    "Validation_Time_s": round(val_time, 2),
                })
                for c_row in extract_per_class_metrics(val_res):
                    class_rows.append({"Model": model_name, "Dataset": ds_name, **c_row})

                print(f"    [{ds_name}] mAP50={val_res.box.map50*100:.2f}% | mAP50-95={val_res.box.map*100:.2f}% | Inf={inf_ms:.2f}ms")

    df_specs = pd.DataFrame(spec_rows)
    df_summary = pd.DataFrame(summary_rows)
    df_class = pd.DataFrame(class_rows)

    metric_cols = ["Precision", "Recall", "F1", "mAP50", "mAP50-95", "Inference_ms", "Total_Latency_ms", "Validation_Time_s"]
    df_avg = df_summary.groupby("Model", as_index=False)[metric_cols].mean().round(4)
    df_avg = df_avg.sort_values("Model", key=lambda s: s.map(model_order.index)).reset_index(drop=True)

    df_class_avg = (
        df_class.groupby(["Model", "Class"], as_index=False)
        .agg(Total_Targets=("Targets", "sum"), Datasets_Present=("Dataset", "count"),
             Precision=("Precision", "mean"), Recall=("Recall", "mean"),
             F1=("F1", "mean"), mAP50=("mAP50", "mean"), mAP50_95=("mAP50-95", "mean"))
        .round(4)
    )
    df_class_avg = df_class_avg.sort_values(["Model", "Class"], key=lambda s: s.map(model_order.index) if s.name == "Model" else s).reset_index(drop=True)

    df_specs.to_csv(os.path.join(RESULTS_DIR, "comparison_model_specs.csv"), index=False)
    df_summary.to_csv(os.path.join(RESULTS_DIR, "comparison_summary.csv"), index=False)
    df_class.to_csv(os.path.join(RESULTS_DIR, "comparison_per_class.csv"), index=False)
    df_avg.to_csv(os.path.join(RESULTS_DIR, "comparison_average.csv"), index=False)
    df_class_avg.to_csv(os.path.join(RESULTS_DIR, "comparison_per_class_avg.csv"), index=False)

    print("\n=== KẾT QUẢ TRUNG BÌNH 3 TẬP KIỂM THỬ (MACRO AVERAGE) ===")
    print(df_avg.to_string(index=False))


if __name__ == "__main__":
    run_evaluation()
