"""
Công cụ đánh giá ngoại tuyến ở cấp độ sự kiện (Event-Level Evaluation):
Tính tIoU, ghép sự kiện 1-1 (TP/FP/FN), Event Precision/Recall/F1, FAR và Alert Detection Delay.
"""

import json


def temporal_iou(e1, e2):
    s1, t1 = float(e1["t_start"]), float(e1["t_end"])
    s2, t2 = float(e2["t_start"]), float(e2["t_end"])
    inter = max(0.0, min(t1, t2) - max(s1, s2))
    union = max(t1, t2) - min(s1, s2)
    return inter / union if union > 0.0 else 0.0


def evaluate_events(gt_events, pred_events, tiou_threshold=0.3, duration_hours=1.0, match_class=True):
    """Khớp sự kiện 1-1 theo tIoU giảm dần và tính Event P/R/F1, FAR, Alert Delay."""
    candidates = []
    for gi, gt in enumerate(gt_events):
        for pi, pr in enumerate(pred_events):
            if match_class and gt.get("cls") and pr.get("cls") and gt["cls"] != pr["cls"]:
                continue
            score = temporal_iou(gt, pr)
            if score >= tiou_threshold:
                candidates.append((score, gi, pi))

    candidates.sort(key=lambda item: -item[0])
    matched_gt, matched_pred, matched_pairs = set(), set(), []
    for score, gi, pi in candidates:
        if gi in matched_gt or pi in matched_pred:
            continue
        matched_gt.add(gi)
        matched_pred.add(pi)
        delay = float(pred_events[pi]["t_start"]) - float(gt_events[gi]["t_start"])
        matched_pairs.append({"gt_idx": gi, "pred_idx": pi, "tiou": round(score, 4), "delay_s": round(delay, 3)})

    tp = len(matched_pairs)
    fp = len(pred_events) - tp
    fn = len(gt_events) - tp
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    far = fp / duration_hours if duration_hours > 0 else 0.0
    mean_delay = sum(p["delay_s"] for p in matched_pairs) / tp if tp > 0 else None

    return {
        "tiou_threshold": tiou_threshold, "duration_hours": duration_hours,
        "TP": tp, "FP": fp, "FN": fn,
        "event_precision": round(precision, 4), "event_recall": round(recall, 4),
        "event_f1": round(f1, 4), "far_per_hour": round(far, 4),
        "mean_alert_delay_s": round(mean_delay, 3) if mean_delay is not None else None,
        "matches": matched_pairs,
    }


def run_self_test():
    """Kiểm chứng logic hàm chấm điểm trên 2 sự kiện giả lập."""
    gt_sample = [
        {"t_start": 10.0, "t_end": 18.0, "cls": "person", "mode": "no_train"},
        {"t_start": 30.0, "t_end": 35.0, "cls": "motorcycle", "mode": "train_approaching"},
    ]
    pred_sample = [
        {"t_start": 10.6, "t_end": 18.2, "cls": "person", "mode": "no_train"},
        {"t_start": 50.0, "t_end": 52.0, "cls": "car", "mode": "train_approaching"},
    ]
    result = evaluate_events(gt_sample, pred_sample, tiou_threshold=0.3, duration_hours=0.5)
    assert result["TP"] == 1 and result["FP"] == 1 and result["FN"] == 1
    print("[SELF-TEST PASSED]")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    run_self_test()
