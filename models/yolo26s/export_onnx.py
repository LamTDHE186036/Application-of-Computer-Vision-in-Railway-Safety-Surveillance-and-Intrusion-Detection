"""
Chuyển đổi mô hình YOLO26s từ PyTorch (.pt) sang định dạng ONNX (.onnx)
"""

import os
import shutil
from ultralytics import YOLO


def export_model_to_onnx():
    current_dir = os.path.dirname(os.path.abspath(__file__))
    source_pt = os.path.join(current_dir, "model_pytorch", "train-railway-yolo26s-all.pt")
    output_dir = os.path.join(current_dir, "model_onnx")

    # 1. Nạp mô hình PyTorch (.pt) và xuất sang ONNX (Opset 17, 640x640)
    model = YOLO(source_pt)
    exported_path = str(model.export(format="onnx", opset=17, imgsz=640))

    # 2. Tạo thư mục model_onnx/ và chuyển file .onnx vào
    os.makedirs(output_dir, exist_ok=True)
    target_onnx = os.path.join(output_dir, os.path.basename(exported_path))
    if os.path.abspath(exported_path) != os.path.abspath(target_onnx):
        shutil.move(exported_path, target_onnx)

    print(f"Đã xuất thành công mô hình ONNX tại: {target_onnx}")
    return target_onnx


if __name__ == "__main__":
    export_model_to_onnx()
