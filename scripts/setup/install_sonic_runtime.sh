#!/usr/bin/env bash
set -euo pipefail

PYTHON_BIN="${1:-python}"

echo "[sonic-runtime] using python: ${PYTHON_BIN}"
"${PYTHON_BIN}" --version

echo "[sonic-runtime] removing CPU-only onnxruntime if present"
"${PYTHON_BIN}" -m pip uninstall -y onnxruntime || true

echo "[sonic-runtime] installing Sonic runtime dependencies"
"${PYTHON_BIN}" -m pip install \
  PyYAML==6.0.3 \
  onnx==1.17.0 \
  onnxruntime-gpu==1.19.2 \
  nvidia-cudnn-cu12

echo "[sonic-runtime] verifying runtime"
"${PYTHON_BIN}" - <<'PY'
import sys
import onnxruntime as ort

print("python", sys.version)
print("onnxruntime", ort.__version__)
print("available_providers", ort.get_available_providers())
PY

echo "[sonic-runtime] done"
