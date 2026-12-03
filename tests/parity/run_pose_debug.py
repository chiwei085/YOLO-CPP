#!/usr/bin/env python3

from __future__ import annotations

import math
import tempfile
from pathlib import Path

try:
    from tests.parity._shared import (
        letterbox_tensor,
        POSE_DEBUG_STAGES,
        debug_tolerances,
        max_abs_diff,
        missing_asset_message,
        parse_debug_args,
        report_debug_results,
        run_json_tool,
        to_ppm,
        xyxy_to_xywh,
    )
except ModuleNotFoundError:
    from _shared import (
        letterbox_tensor,
        POSE_DEBUG_STAGES,
        debug_tolerances,
        max_abs_diff,
        missing_asset_message,
        parse_debug_args,
        report_debug_results,
        run_json_tool,
        to_ppm,
        xyxy_to_xywh,
    )


def build_python_debug(model_path: Path, image_path: Path) -> dict[str, object]:
    import numpy as np
    import onnxruntime as ort
    import torch
    from ultralytics.utils import nms, ops
    from PIL import Image

    session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    input_info = session.get_inputs()[0]
    _, channels, height, width = input_info.shape
    if channels != 3:
        raise RuntimeError(f"expected 3-channel input, got {input_info.shape}")

    (
        tensor,
        (source_width, source_height),
        scale,
        (resized_width, resized_height),
        (pad_left, pad_top, pad_right, pad_bottom),
    ) = letterbox_tensor(image_path, width, height)

    raw_outputs = session.run(None, {input_info.name: tensor})
    if len(raw_outputs) != 1:
        raise RuntimeError(f"expected 1 output, got {len(raw_outputs)}")

    prediction = raw_outputs[0]
    raw_pred = prediction[0]
    class_count = 1
    keypoint_count = (raw_pred.shape[0] - 4 - class_count) // 3

    decoded_candidates: list[dict[str, object]] = []
    for index in range(raw_pred.shape[1]):
        score = float(raw_pred[4, index])
        cx = float(raw_pred[0, index])
        cy = float(raw_pred[1, index])
        w = float(raw_pred[2, index])
        h = float(raw_pred[3, index])
        keypoints: list[dict[str, object]] = []
        keypoint_base = 5
        for keypoint_index in range(keypoint_count):
            offset = keypoint_base + keypoint_index * 3
            kp_score = float(raw_pred[offset + 2, index])
            keypoints.append(
                {
                    "point": [
                        float(raw_pred[offset, index]),
                        float(raw_pred[offset + 1, index]),
                    ],
                    "score": kp_score,
                    "visible": kp_score > 0.0,
                }
            )
        decoded_candidates.append(
            {
                "class_id": 0,
                "score": score,
                "bbox_xywh": [cx - w / 2.0, cy - h / 2.0, w, h],
                "keypoints": keypoints,
            }
        )

    decoded_candidates.sort(key=lambda item: item["score"], reverse=True)
    confidence_filtered = [item for item in decoded_candidates if item["score"] >= 0.25]

    prediction_tensor = torch.from_numpy(prediction.copy())
    detections = nms.non_max_suppression(
        prediction_tensor,
        conf_thres=0.25,
        iou_thres=0.45,
        nc=1,
        agnostic=False,
        max_det=300,
    )[0]

    nms_candidates: list[dict[str, object]] = []
    final_poses: list[dict[str, object]] = []
    if len(detections) > 0:
        keypoints = detections[:, 6:].view(detections.shape[0], keypoint_count, 3).clone()
        detections_scaled = detections.clone()
        detections_scaled[:, :4] = ops.scale_boxes(
            (height, width), detections_scaled[:, :4], (source_height, source_width)
        )
        keypoints = ops.scale_coords((height, width), keypoints, (source_height, source_width))

        for index in range(detections.shape[0]):
            row = detections[index]
            scaled = detections_scaled[index]
            nms_keypoints: list[dict[str, object]] = []
            final_keypoints: list[dict[str, object]] = []
            for keypoint in row[6:].view(keypoint_count, 3):
                score = float(keypoint[2].item())
                nms_keypoints.append(
                    {
                        "point": [float(keypoint[0].item()), float(keypoint[1].item())],
                        "score": score,
                        "visible": score > 0.0,
                    }
                )
            for keypoint in keypoints[index]:
                score = float(keypoint[2].item())
                final_keypoints.append(
                    {
                        "point": [float(keypoint[0].item()), float(keypoint[1].item())],
                        "score": score,
                        "visible": score > 0.0,
                    }
                )

            nms_candidates.append(
                {
                    "class_id": int(row[5].item()),
                    "score": float(row[4].item()),
                    "bbox_xywh": xyxy_to_xywh([float(value) for value in row[:4].tolist()]),
                    "keypoints": nms_keypoints,
                }
            )
            final_poses.append(
                {
                    "class_id": int(scaled[5].item()),
                    "score": float(scaled[4].item()),
                    "bbox_xywh": xyxy_to_xywh([float(value) for value in scaled[:4].tolist()]),
                    "keypoints": final_keypoints,
                }
            )

    return {
        "task": "pose",
        "image": image_path.name,
        "preprocess": {
            "tensor_shape": [int(value) for value in tensor.shape],
            "tensor_values": [float(value) for value in tensor.reshape(-1).tolist()],
            "record": {
                "source_size": [int(source_width), int(source_height)],
                "target_size": [int(width), int(height)],
                "resized_size": [int(resized_width), int(resized_height)],
                "resize_scale": [
                    float(scale),
                    float(scale),
                ],
                "padding": {
                    "left": int(pad_left),
                    "top": int(pad_top),
                    "right": int(pad_right),
                    "bottom": int(pad_bottom),
                },
            },
        },
        "raw_outputs": [
            {
                "name": output.name,
                "shape": [int(value) for value in array.shape],
                "values": [float(value) for value in array.reshape(-1).tolist()],
            }
            for output, array in zip(session.get_outputs(), raw_outputs)
        ],
        "decoded": {
            "candidate_count": len(decoded_candidates),
            "candidates": decoded_candidates,
        },
        "confidence_filtered": {
            "candidate_count": len(confidence_filtered),
            "candidates": confidence_filtered,
        },
        "nms": {
            "candidate_count": len(nms_candidates),
            "candidates": nms_candidates,
        },
        "final": {
            "poses": final_poses,
        },
    }


def compare_keypoints(lhs: list[dict[str, object]], rhs: list[dict[str, object]]) -> tuple[float, float]:
    if len(lhs) != len(rhs):
        return math.inf, math.inf

    point_diff = 0.0
    score_diff = 0.0
    for left, right in zip(lhs, rhs):
        point_diff = max(point_diff, max_abs_diff(left["point"], right["point"]))
        score_diff = max(score_diff, abs(left["score"] - right["score"]))
    return point_diff, score_diff


def compare_debug(python_payload: dict[str, object], cpp_payload: dict[str, object]) -> dict[str, object]:
    tolerances = debug_tolerances("pose")
    comparisons: list[dict[str, object]] = []

    def record(stage: str, ok: bool, detail: str) -> None:
        comparisons.append({"stage": stage, "ok": ok, "detail": detail})

    preprocess_diff = max_abs_diff(
        python_payload["preprocess"]["tensor_values"],
        cpp_payload["preprocess"]["tensor_values"],
    )
    record(
        POSE_DEBUG_STAGES[0],
        preprocess_diff <= tolerances["preprocess"],
        f"max_abs_diff={preprocess_diff}",
    )

    python_raw = python_payload["raw_outputs"]
    cpp_raw = cpp_payload["raw_outputs"]
    raw_ok = len(python_raw) == len(cpp_raw)
    raw_detail = [f"count={len(python_raw)}:{len(cpp_raw)}"]
    if raw_ok:
        for index, (py_output, cpp_output) in enumerate(zip(python_raw, cpp_raw)):
            diff = max_abs_diff(py_output["values"], cpp_output["values"])
            raw_detail.append(f"{index}:{diff}")
            if diff > tolerances["raw_outputs"]:
                raw_ok = False
    record(POSE_DEBUG_STAGES[1], raw_ok, ", ".join(raw_detail))

    python_nms = python_payload["nms"]["candidates"]
    cpp_nms = cpp_payload["nms"]["candidates"]
    nms_ok = bool(python_nms) and bool(cpp_nms)
    if nms_ok:
        py_top = python_nms[0]
        cpp_top = cpp_nms[0]
        bbox_diff = max_abs_diff(py_top["bbox_xywh"], cpp_top["bbox_xywh"])
        score_diff = abs(py_top["score"] - cpp_top["score"])
        keypoint_point_diff, keypoint_score_diff = compare_keypoints(
            py_top["keypoints"], cpp_top["keypoints"]
        )
        class_ok = py_top["class_id"] == cpp_top["class_id"]
        nms_ok = (
            class_ok
            and bbox_diff <= tolerances["bbox_delta"]
            and score_diff <= tolerances["score_delta"]
            and keypoint_point_diff <= tolerances["keypoint_point_delta"]
            and keypoint_score_diff <= tolerances["keypoint_score_delta"]
        )
        record(
            POSE_DEBUG_STAGES[4],
            nms_ok,
            "class_match="
            f"{class_ok}, bbox_max_abs_diff={bbox_diff}, score_diff={score_diff}, "
            f"keypoint_point_diff={keypoint_point_diff}, keypoint_score_diff={keypoint_score_diff}",
        )
    else:
        record(POSE_DEBUG_STAGES[4], False, "missing top pose in python or cpp payload")

    python_final = python_payload["final"]["poses"]
    cpp_final = cpp_payload["final"]["poses"]
    final_ok = bool(python_final) and bool(cpp_final)
    if final_ok:
        py_top = python_final[0]
        cpp_top = cpp_final[0]
        bbox_diff = max_abs_diff(py_top["bbox_xywh"], cpp_top["bbox_xywh"])
        score_diff = abs(py_top["score"] - cpp_top["score"])
        keypoint_point_diff, keypoint_score_diff = compare_keypoints(
            py_top["keypoints"], cpp_top["keypoints"]
        )
        class_ok = py_top["class_id"] == cpp_top["class_id"]
        final_ok = (
            class_ok
            and bbox_diff <= tolerances["bbox_delta"]
            and score_diff <= tolerances["score_delta"]
            and keypoint_point_diff <= tolerances["keypoint_point_delta"]
            and keypoint_score_diff <= tolerances["keypoint_score_delta"]
        )
        record(
            POSE_DEBUG_STAGES[5],
            final_ok,
            "class_match="
            f"{class_ok}, bbox_max_abs_diff={bbox_diff}, score_diff={score_diff}, "
            f"keypoint_point_diff={keypoint_point_diff}, keypoint_score_diff={keypoint_score_diff}",
        )
    else:
        record(POSE_DEBUG_STAGES[5], False, "missing final pose in python or cpp payload")

    first_fail = next((entry["stage"] for entry in comparisons if not entry["ok"]), None)
    return {
        "comparisons": comparisons,
        "first_fail": first_fail,
    }


def main() -> int:
    args = parse_debug_args(
        "Generate staged pose debug dumps for Python and C++",
        "yolov8n-pose.onnx",
        "test2.jpg",
    )
    model_path = Path(args.model)
    image_path = Path(args.image)
    output_dir = Path(args.output_dir)
    tool_path = Path(args.build_dir) / "yolo_cpp_pose_debug_dump"

    if not model_path.exists():
        raise SystemExit(missing_asset_message("model", model_path))
    if not image_path.exists():
        raise SystemExit(missing_asset_message("image", image_path))
    if not tool_path.exists():
        raise SystemExit(missing_asset_message("tool", tool_path))

    with tempfile.TemporaryDirectory(prefix="yolo_cpp_pose_debug_") as scratch:
        ppm_path = to_ppm(image_path, Path(scratch))
        python_payload = build_python_debug(model_path, ppm_path)
        cpp_payload = run_json_tool(
            [str(tool_path), str(model_path), str(ppm_path)],
            "C++ pose debug tool",
        )
    comparison_payload = compare_debug(python_payload, cpp_payload)

    report_debug_results(
        "pose", "pose", output_dir, python_payload, cpp_payload, comparison_payload
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
