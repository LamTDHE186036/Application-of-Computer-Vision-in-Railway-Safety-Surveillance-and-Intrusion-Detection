"""
Chuyển đổi mô hình YOLO26s từ PyTorch (.pt) sang định dạng Intel OpenVINO FP16 (.xml / .bin)
"""

import os
import shutil
from ultralytics import YOLO


def export_model_to_openvino():
    current_dir = os.path.dirname(os.path.abspath(__file__))
    source_pt = os.path.join(current_dir, "model_pytorch", "train-railway-yolo26s-all.pt")
    output_dir = os.path.join(current_dir, "model_openvino")

    # 1. Nạp mô hình PyTorch (.pt) và xuất sang OpenVINO (FP16, 640x640)
    model = YOLO(source_pt)
    exported_dir = str(model.export(format="openvino", half=True, imgsz=640))

    # 2. Tạo thư mục model_openvino/ và chuyển các file (.xml, .bin, metadata.yaml) vào
    os.makedirs(output_dir, exist_ok=True)
    if os.path.abspath(exported_dir) != os.path.abspath(output_dir):
        for item in os.listdir(exported_dir):
            src = os.path.join(exported_dir, item)
            dst = os.path.join(output_dir, item)
            if os.path.exists(dst):
                if os.path.isdir(dst):
                    shutil.rmtree(dst)
                else:
                    os.remove(dst)
            shutil.move(src, dst)
        shutil.rmtree(exported_dir, ignore_errors=True)

    print(f"Đã xuất thành công mô hình OpenVINO tại: {output_dir}")
    return output_dir


if __name__ == "__main__":
    export_model_to_openvino()
