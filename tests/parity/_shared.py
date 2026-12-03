from __future__ import annotations

import argparse
import json
import math
import subprocess
from pathlib import Path

TASKS = ("detect", "classify", "seg", "pose", "obb")

STAGE_PREPROCESS = "preprocess"
STAGE_RAW_OUTPUTS = "raw_outputs"
STAGE_DECODED = "decoded"
STAGE_CONFIDENCE_FILTERED = "confidence_filtered"
STAGE_NMS = "nms"
STAGE_FINAL = "final"
STAGE_MASK_PROJECTION = "mask_projection"
STAGE_CANONICALIZED = "canonicalized"

COMMON_DEBUG_STAGES = (
    STAGE_PREPROCESS,
    STAGE_RAW_OUTPUTS,
    STAGE_DECODED,
    STAGE_CONFIDENCE_FILTERED,
    STAGE_NMS,
    STAGE_FINAL,
)
SEGMENTATION_DEBUG_STAGES = COMMON_DEBUG_STAGES[:-1] + (
    STAGE_MASK_PROJECTION,
    STAGE_FINAL,
)
POSE_DEBUG_STAGES = COMMON_DEBUG_STAGES
OBB_DEBUG_STAGES = (
    STAGE_PREPROCESS,
    STAGE_RAW_OUTPUTS,
    STAGE_DECODED,
    STAGE_CANONICALIZED,
    STAGE_CONFIDENCE_FILTERED,
    STAGE_NMS,
    STAGE_FINAL,
)

PARITY_TOLERANCES: dict[str, dict[str, float]] = {
    "detect": {"count_delta": 2.0, "score_delta": 0.15, "bbox_delta": 6.0},
    "classify": {"score_delta": 0.02},
    "seg": {
        "count_delta": 1.0,
        "score_delta": 0.2,
        "bbox_delta": 8.0,
        "mask_area_delta": 2000.0,
        "mask_iou_min": 0.5,
    },
    "pose": {
        "count_delta": 1.0,
        "score_delta": 0.2,
        "bbox_delta": 8.0,
        "keypoint_point_delta": 8.0,
        "keypoint_score_delta": 0.25,
    },
    "obb": {
        "count_delta": 1.0,
        "score_delta": 0.15,
        "center_delta": 6.0,
        "size_delta": 6.0,
        "angle_delta": 0.15,
        "corner_delta": 8.0,
    },
}

DEBUG_TOLERANCES: dict[str, dict[str, float]] = {
    "seg": {
        "preprocess": 1e-4,
        "raw_outputs": 1e-4,
        "bbox_delta": 8.0,
        "score_delta": 0.2,
        "mask_projection": 1e-3,
        "mask_area_delta": 2000.0,
    },
    "pose": {
        "preprocess": 1e-4,
        "raw_outputs": 1e-4,
        "bbox_delta": 8.0,
        "score_delta": 0.2,
        "keypoint_point_delta": 8.0,
        "keypoint_score_delta": 0.25,
    },
    "obb": {
        "preprocess": 1e-4,
        "raw_outputs": 1e-4,
        "center_delta": 8.0,
        "size_delta": 8.0,
        "angle_delta": 0.2,
        "score_delta": 0.2,
    },
}


def repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def default_build_dir() -> Path:
    # mcpp builds into target/<triple>/<fingerprint>/bin; take the newest.
    bins = sorted(
        (repo_root() / "target").glob("*/*/bin"),
        key=lambda path: path.stat().st_mtime,
    )
    return bins[-1] if bins else repo_root() / "target"


def default_output_dir() -> Path:
    return repo_root() / "tests" / "assets" / "baselines" / "parity"


def write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def parity_summary_path(task: str, side: str, output_dir: Path | None = None) -> Path:
    root = output_dir if output_dir is not None else default_output_dir()
    return root / f"{task}_{side}.json"


def debug_dump_path(task: str, side: str, output_dir: Path | None = None) -> Path:
    root = output_dir if output_dir is not None else default_output_dir()
    return root / f"{task}_{side}_debug.json"


def debug_comparison_path(task: str, output_dir: Path | None = None) -> Path:
    root = output_dir if output_dir is not None else default_output_dir()
    return root / f"{task}_debug_comparison.json"


def manifest_path(output_dir: Path | None = None) -> Path:
    root = output_dir if output_dir is not None else default_output_dir()
    return root / "manifest.json"


def ppm_input_path(image_path: Path, scratch_dir: Path) -> Path:
    return scratch_dir / f"{image_path.stem}.ppm"


def to_ppm(image_path: Path, scratch_dir: Path) -> Path:
    from PIL import Image

    ppm_path = ppm_input_path(image_path, scratch_dir)
    Image.open(image_path).convert("RGB").save(ppm_path, format="PPM")
    return ppm_path


def parity_skip_message(task: str) -> str:
    return f"run_parity.py has not generated {task} parity JSON yet"


def missing_asset_message(kind: str, path: Path) -> str:
    return f"missing {kind}: {path}"


def skipped_manifest_entry(reason: str, detail: str | None = None) -> dict[str, str]:
    entry = {
        "status": "skipped",
        "reason": reason,
    }
    if detail is not None:
        entry["detail"] = detail
    return entry


def ok_manifest_entry(task: str) -> dict[str, str]:
    return {
        "status": "ok",
        "python": parity_summary_path(task, "python").name,
        "cpp": parity_summary_path(task, "cpp").name,
    }


def extract_json_payload(stdout: str, stderr: str, tool_name: str) -> dict[str, object]:
    json_start = stdout.find('{"task"')
    if json_start < 0:
        raise RuntimeError(f"{tool_name} did not emit JSON. stderr was:\n{stderr}")
    return json.loads(stdout[json_start:])


def parity_tolerances(task: str) -> dict[str, float]:
    return PARITY_TOLERANCES[task]


def debug_tolerances(task: str) -> dict[str, float]:
    return DEBUG_TOLERANCES[task]


def run_json_tool(command: list[str], tool_name: str) -> dict[str, object]:
    completed = subprocess.run(
        command,
        check=True,
        capture_output=True,
        text=True,
    )
    return extract_json_payload(completed.stdout, completed.stderr, tool_name)


def max_abs_diff(lhs: list[float], rhs: list[float]) -> float:
    if len(lhs) != len(rhs):
        return math.inf
    return max((abs(left - right) for left, right in zip(lhs, rhs)), default=0.0)


def xyxy_to_xywh(values: list[float]) -> list[float]:
    return [
        float(values[0]),
        float(values[1]),
        float(values[2] - values[0]),
        float(values[3] - values[1]),
    ]


def encode_rle(mask_values: list[int]) -> list[int]:
    if not mask_values:
        return []

    runs: list[int] = []
    current = 0
    count = 0
    for value in mask_values:
        if value == current:
            count += 1
            continue

        runs.append(count)
        current = value
        count = 1

    runs.append(count)
    return runs


def parse_debug_args(
    description: str, model_name: str, image_name: str
) -> argparse.Namespace:
    assets = repo_root() / "tests" / "assets"
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--model", default=str(assets / "models" / model_name))
    parser.add_argument("--image", default=str(assets / "images" / image_name))
    parser.add_argument("--build-dir", default=str(default_build_dir()))
    parser.add_argument("--output-dir", default=str(default_output_dir()))
    return parser.parse_args()


def report_debug_results(
    task: str,
    label: str,
    output_dir: Path,
    python_payload: dict[str, object],
    cpp_payload: dict[str, object],
    comparison_payload: dict[str, object],
) -> None:
    write_json(debug_dump_path(task, "python", output_dir), python_payload)
    write_json(debug_dump_path(task, "cpp", output_dir), cpp_payload)
    write_json(debug_comparison_path(task, output_dir), comparison_payload)

    first_fail = comparison_payload["first_fail"]
    if first_fail is None:
        print(f"{label} debug comparison: all stages within tolerance")
    else:
        print(f"{label} debug comparison: first_fail={first_fail}")


def letterbox_tensor(image_path: Path, width: int, height: int):
    """The model input Ultralytics builds for an image, and its geometry.

    Returns (tensor, (source_width, source_height), scale,
    (resized_width, resized_height), (left, top, right, bottom)).
    """
    import numpy as np
    from PIL import Image
    from ultralytics.data.augment import LetterBox

    bgr = np.ascontiguousarray(np.array(Image.open(image_path).convert("RGB"))[..., ::-1])
    source_height, source_width = bgr.shape[:2]
    letterboxed = LetterBox(new_shape=(height, width), auto=False, stride=32)(image=bgr)
    tensor = (
        np.ascontiguousarray(letterboxed[..., ::-1].transpose((2, 0, 1))[None]).astype(
            np.float32
        )
        / 255.0
    )

    scale = min(width / source_width, height / source_height)
    resized_width = int(round(source_width * scale))
    resized_height = int(round(source_height * scale))
    pad_x = width - resized_width
    pad_y = height - resized_height
    pads = (pad_x // 2, pad_y // 2, pad_x - pad_x // 2, pad_y - pad_y // 2)
    return tensor, (source_width, source_height), scale, (resized_width, resized_height), pads
