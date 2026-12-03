#!/bin/sh
# Download the ONNX models the integration tests, parity checks and examples
# use into tests/assets/models/, and verify them against SHA256SUMS there.
# Files that are already present and intact are not downloaded again.
#
# The models are exports of Ultralytics' pretrained yolov8n weights (AGPL-3.0)
# and are kept out of this repository:
# https://github.com/chiwei085/yolo_models_repo/releases
set -eu

release=https://github.com/chiwei085/yolo_models_repo/releases/download/yolov8n-8.4.21
cd "$(dirname "$0")/../tests/assets/models"

while read -r sum name; do
    if ! echo "$sum  $name" | sha256sum -c --status 2> /dev/null; then
        echo "Downloading $name"
        curl -fsSL --retry 3 -o "$name.part" "$release/$name"
        mv "$name.part" "$name"
        echo "$sum  $name" | sha256sum -c --status ||
            { echo "$name: checksum mismatch" >&2; exit 1; }
    fi
done < SHA256SUMS
echo "Models are in tests/assets/models/"
