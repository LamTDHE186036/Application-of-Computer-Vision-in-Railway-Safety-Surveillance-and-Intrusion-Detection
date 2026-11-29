"""Score the packaged railway thesis tests and new event or runtime logs."""

import argparse
import csv
import json
import math
import os
from collections import Counter
from pathlib import Path
from statistics import median, quantiles


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
MODELS = ("coco", "epoch13")


def read_json(path):
    return json.loads(path.read_bytes())


def evaluate_images():
    os.environ.setdefault("YOLO_AUTOINSTALL", "false")
    os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / ".settings"))
    from image_metrics import road_metrics

    manifest = {row["file"]: row for row in read_json(DATA / "images/manifest.json")}
    output = {}
    for model in MODELS:
        rows = read_json(DATA / "images" / f"{model}-predictions.json")
        if len(rows) != 405 or {row["file"] for row in rows} != set(manifest):
            raise ValueError(f"{model}: prediction cache must contain the 405 manifest images")
        for row in rows:
            info = manifest[row["file"]]
            classes = {i for i in range(3) if info["coverage"][i]}
            for key in ("ground_truth", "predictions"):
                row[key] = [item for item in row[key] if item["cls"] in classes]
            row["scored_classes"] = sorted(classes)
            row["group"] = info["group"]
        groups = sorted({row["group"] for row in rows})
        output[model] = {
            "road_all": road_metrics(rows),
            "road_by_source": {
                group: road_metrics([row for row in rows if row["group"] == group])
                for group in groups
            },
        }
    return output


def evaluate_video():
    from video_metrics import alarm_metrics, mm, read_gt, track_metrics

    mm.lap.default_solver = "scipy"
    folder = DATA / "video"
    clips = read_json(folder / "clips.json")
    for clip in clips:
        clip["gt"] = read_gt(folder / clip["annotation"], clip["frames"])
    result = {}
    for model in MODELS:
        result[model] = {}
        for stride in (1, 2, 3):
            tracking = {}
            for scope in ("full_frame", "roi_buffer"):
                tracks = {}
                for clip in clips:
                    name = clip["name"]
                    rows = read_json(folder / "tracks" / model / f"{scope}-{stride}-{name}.json")
                    if [row["frame"] for row in rows] != list(range(0, clip["frames"], stride)):
                        raise ValueError(f"{model}, {name}: unexpected frame indices")
                    tracks[name] = rows
                tracking[scope] = track_metrics(clips, tracks, scope, stride)
            totals = {mode: Counter() for mode in ("train_approaching", "no_train")}
            per_clip = {}
            for clip in clips:
                name = clip["name"]
                expected = read_json(folder / "reference" / f"{stride}-{name}.json")
                if [row["frame"] for row in expected] != [row["frame"] for row in tracks[name]]:
                    raise ValueError(f"{name}: reference and predictions cover different frames")
                per_clip[name] = alarm_metrics(clip, tracks[name], expected)
                for mode, counts in totals.items():
                    counts.update({key: per_clip[name][mode]["frame_counts"][key] for key in ("tp", "fp", "fn", "tn")})
            result[model][str(stride)] = {
                "tracking": tracking, "warning_frames": totals, "warning_details": per_clip,
            }
    return result


def read_csv(path, fields):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not set(fields).issubset(reader.fieldnames or []):
            raise ValueError(f"{path.name}: required columns {', '.join(fields)}")
        for line, row in enumerate(reader, 2):
            if any(row.get(field) is None for field in fields):
                raise ValueError(f"{path.name}:{line}: incomplete row")
            yield {field: row[field].strip() for field in fields}


def nonnegative(value):
    number = float(value)
    if not math.isfinite(number) or number < 0:
        raise ValueError(f"Expected a finite, non-negative number, got {value!r}")
    return number


def event_key(row):
    if not row["clip"] or row["mode"] not in ("train_approaching", "no_train"):
        raise ValueError("Each row needs a clip and a valid mode")
    return row["clip"], row["mode"], row["road_user_id"]


def evaluate_events(reference_path, alerts_path):
    references = {}
    field_names = ("clip", "mode", "road_user_id", "eligible_s", "exit_s")
    for row in read_csv(reference_path, field_names):
        key = event_key(row)
        window = (nonnegative(row["eligible_s"]), nonnegative(row["exit_s"]))
        if not key[-1] or window[0] > window[1]:
            raise ValueError("An event needs a road-user ID and a valid time window")
        references.setdefault(key, []).append(window)
    for windows in references.values():
        windows.sort()
        if any(left[1] >= right[0] for left, right in zip(windows, windows[1:])):
            raise ValueError("Event windows for the same road user overlap")

    alerts = []
    for row in read_csv(alerts_path, ("clip", "mode", "road_user_id", "first_alert_s")):
        alerts.append((nonnegative(row["first_alert_s"]), event_key(row)))
    if not references and not alerts:
        raise ValueError("Both CSV files are empty")

    matched = {}
    extras = []
    for timestamp, key in sorted(alerts):
        match = next(
            (window for window in references.get(key, [])
             if window[0] <= timestamp <= window[1] and (key, window) not in matched),
            None,
        )
        if match is None:
            extras.append({"key": key, "first_alert_s": timestamp})
        else:
            matched[(key, match)] = timestamp - match[0]
    missed = [
        {"key": key, "eligible_s": window[0], "exit_s": window[1]}
        for key, windows in references.items() for window in windows if (key, window) not in matched
    ]
    return {
        "matched_events": len(matched), "false_alerts": len(extras), "missed_events": len(missed),
        "median_delay_s": median(matched.values()) if matched else None,
        "matched": [
            {"key": key, "eligible_s": window[0], "exit_s": window[1], "delay_s": delay}
            for (key, window), delay in matched.items()
        ],
        "false": extras, "missed": missed,
    }


def latency(values):
    return {
        "median_ms": median(values),
        "p95_ms": quantiles(values, n=100, method="inclusive")[94] if len(values) > 1 else values[0],
    }


def evaluate_runtime(path):
    time_fields = ("input_ms", "inference_start_ms", "inference_end_ms", "output_ms")
    sessions = {}
    for row in read_csv(path, ("run_id", "clip", "frame", "device", "backend", "checkpoint", *time_fields)):
        key = row["run_id"]
        context = {field: row[field] for field in ("clip", "device", "backend", "checkpoint")}
        frame = int(row["frame"])
        times = tuple(nonnegative(row[name]) for name in time_fields)
        if not key or not all(context.values()) or frame < 0 or tuple(sorted(times)) != times:
            raise ValueError("Invalid run identity, frame index, or timestamp sequence")
        session = sessions.setdefault(key, {"context": context, "frames": {}})
        if session["context"] != context or frame in session["frames"]:
            raise ValueError(f"{key}: inconsistent runtime settings or repeated frame")
        session["frames"][frame] = times
    if not sessions:
        raise ValueError("No measured frames")

    results = {}
    for key, session in sessions.items():
        frames = list(session["frames"].values())
        span_ms = max(t[3] for t in frames) - min(t[0] for t in frames)
        results[key] = {
            **session["context"], "processed_frames": len(frames),
            "fps": len(frames) * 1000 / span_ms if span_ms > 0 else None,
            "inference": latency([t[2] - t[1] for t in frames]),
            "pipeline": latency([t[3] - t[0] for t in frames]),
        }
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Optional new JSON output file")
    commands = parser.add_subparsers(dest="task", required=True)
    commands.add_parser("images", help="Re-score archived detector predictions")
    commands.add_parser("video", help="Re-score tracking IDs and simulated warnings")
    events = commands.add_parser("events", help="Score manually reviewed events and actual alerts")
    events.add_argument("reference", type=Path)
    events.add_argument("alerts", type=Path)
    runtime = commands.add_parser("runtime", help="Summarise timestamp logs")
    runtime.add_argument("frames", type=Path)
    args = parser.parse_args()
    try:
        if args.task == "images":
            result = evaluate_images()
        elif args.task == "video":
            result = evaluate_video()
        elif args.task == "events":
            result = evaluate_events(args.reference, args.alerts)
        else:
            result = evaluate_runtime(args.frames)
        value = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)
        if args.output:
            with args.output.open("x", encoding="utf-8") as stream:
                stream.write(value + "\n")
        else:
            print(value)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
