#!/usr/bin/env bash
set -euo pipefail

TD_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "$TD_DIR/../../.." && pwd)"
DEPS_DIR="$TD_DIR/py311_deps"
HEAD_ASSETS_DIR="$TD_DIR/gnm_assets"
BODY_WEIGHTS_DIR="$TD_DIR/gnm_body_weights"
BODY_ASSETS_DIR="$TD_DIR/gnm_body_assets"
PYTHON_EXE="$REPO_ROOT/venvTD311/bin/python"

if [[ "$(uname -s)" != "Darwin" ]]; then
    echo "This script only works on macOS." >&2
    exit 1
fi

if [[ "$(uname -m)" != "arm64" ]]; then
    echo "macOS Apple Silicon (arm64) was expected; detected architecture: $(uname -m)." >&2
    exit 1
fi

if [[ ! -x "$PYTHON_EXE" ]]; then
    echo "Project Python not found: $PYTHON_EXE" >&2
    echo "Make sure venvTD311 exists at the repository root." >&2
    exit 1
fi

"$PYTHON_EXE" -c 'import sys; sys.exit(0 if sys.version_info[:2] == (3, 11) else 1)' || {
    echo "venvTD311 must use Python 3.11 to match TouchDesigner." >&2
    exit 1
}

"$PYTHON_EXE" -c 'import cv2, numpy' || {
    echo "venvTD311 needs numpy and opencv-python to generate body assets." >&2
    exit 1
}

echo "[1/5] Checking ONNX Runtime in $DEPS_DIR ..."
mkdir -p "$DEPS_DIR"
if ! "$PYTHON_EXE" - "$DEPS_DIR" <<'PY'
import sys

sys.path.insert(0, sys.argv[1])
import onnxruntime as ort

providers = ort.get_available_providers()
sys.exit(0 if "CoreMLExecutionProvider" in providers else 1)
PY
then
    echo "Installing ONNX Runtime for Apple Silicon ..."
    "$PYTHON_EXE" -m pip install \
        --disable-pip-version-check \
        --only-binary=:all: \
        --target "$DEPS_DIR" \
        --no-deps \
        onnxruntime protobuf flatbuffers sympy coloredlogs humanfriendly packaging mpmath
fi

"$PYTHON_EXE" - "$DEPS_DIR" <<'PY'
import sys

sys.path.insert(0, sys.argv[1])
import onnxruntime as ort

providers = ort.get_available_providers()
print(f"ONNX Runtime {ort.__version__}")
print("Available providers:", ", ".join(providers))
if "CoreMLExecutionProvider" not in providers:
    raise SystemExit("CoreMLExecutionProvider is not available; preparation will stop.")
PY

download_if_missing() {
    local url="$1"
    local destination="$2"
    local temporary="${destination}.part.$$"

    if [[ -s "$destination" ]]; then
        return
    fi

    echo "  Downloading $(basename "$destination") ..."
    if ! curl --fail --location --silent --show-error "$url" --output "$temporary"; then
        rm -f "$temporary"
        return 1
    fi
    mv "$temporary" "$destination"
}

echo "[2/5] Checking face detector and generating head/hair assets ..."
mkdir -p "$HEAD_ASSETS_DIR"
download_if_missing \
    "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx" \
    "$HEAD_ASSETS_DIR/yunet.onnx"

head_assets_missing=false
for asset in gnm_base.ply gnm_morphs.npy gnm_meta.npy gnm_solver_data.npz gnm_manifest.json; do
    if [[ ! -s "$HEAD_ASSETS_DIR/$asset" ]]; then
        head_assets_missing=true
    fi
done
if [[ "$head_assets_missing" == true ]]; then
    "$PYTHON_EXE" "$TD_DIR/build_gnm_assets.py"
fi

for asset in gnm_base.ply gnm_morphs.npy gnm_meta.npy gnm_solver_data.npz gnm_manifest.json yunet.onnx; do
    if [[ ! -s "$HEAD_ASSETS_DIR/$asset" ]]; then
        echo "Expected face asset not found: $HEAD_ASSETS_DIR/$asset" >&2
        exit 1
    fi
done

hair_assets_missing=false
for asset in gnm_hair_roots_a.npy gnm_hair_roots_b.npy gnm_hair_manifest.json; do
    if [[ ! -s "$HEAD_ASSETS_DIR/$asset" ]]; then
        hair_assets_missing=true
    fi
done
if [[ "$hair_assets_missing" == true ]]; then
    "$PYTHON_EXE" "$TD_DIR/build_hair_assets.py"
fi

for asset in gnm_hair_roots_a.npy gnm_hair_roots_b.npy gnm_hair_manifest.json; do
    if [[ ! -s "$HEAD_ASSETS_DIR/$asset" ]]; then
        echo "Expected hair asset not found: $HEAD_ASSETS_DIR/$asset" >&2
        exit 1
    fi
done

echo "[3/5] Downloading GNM Body v4 and BlazePose models ..."
mkdir -p "$BODY_WEIGHTS_DIR"
download_if_missing \
    "https://huggingface.co/google/gnm-v4/resolve/main/v4_0/gnm_body.npz" \
    "$BODY_WEIGHTS_DIR/gnm_body.npz"
download_if_missing \
    "https://huggingface.co/unity/inference-engine-blaze-pose/resolve/main/models/pose_detection.onnx" \
    "$BODY_WEIGHTS_DIR/pose_detection.onnx"
download_if_missing \
    "https://huggingface.co/unity/inference-engine-blaze-pose/resolve/main/models/pose_landmarks_detector_full.onnx" \
    "$BODY_WEIGHTS_DIR/pose_landmarks_detector_full.onnx"
download_if_missing \
    "https://huggingface.co/unity/inference-engine-blaze-pose/resolve/main/data/anchors.csv" \
    "$BODY_WEIGHTS_DIR/anchors.csv"

echo "[4/5] Checking/generating body assets ..."
body_assets_missing=false
for asset in gnm_body_base.ply gnm_body_rest.npy gnm_body_skin_j.npy gnm_body_skin_w.npy gnm_body_manifest.json; do
    if [[ ! -s "$TD_DIR/gnm_body_assets/$asset" ]]; then
        body_assets_missing=true
    fi
done
if [[ "$body_assets_missing" == true ]]; then
    "$PYTHON_EXE" "$TD_DIR/build_gnm_body_assets.py"
fi

echo "[5/5] Verifying body assets ..."
for asset in gnm_body_base.ply gnm_body_rest.npy gnm_body_skin_j.npy gnm_body_skin_w.npy gnm_body_manifest.json; do
    if [[ ! -s "$BODY_ASSETS_DIR/$asset" ]]; then
        echo "Expected asset was not generated: $BODY_ASSETS_DIR/$asset" >&2
        exit 1
    fi
done

echo "Preparation complete. Restart TouchDesigner and check the Textport."
