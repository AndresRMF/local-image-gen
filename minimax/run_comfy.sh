#!/bin/bash
# ComfyUI sin interfaz para la prueba de MiniMax-H3-Image, sólo en la GPU 0 y sólo en 127.0.0.1.
# --fast-disk: pesos desde el NVMe (dynamic VRAM) en vez de retenerlos en RAM (30 GB, earlyoom).
R="$(cd "$(dirname "$0")/.." && pwd)"
cd "$R"/ComfyUI || exit 1
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
unset LD_LIBRARY_PATH CONDA_PREFIX
exec "$R"/.venv-comfy/bin/python -s -E main.py --listen 127.0.0.1 --port 8188 \
  --disable-auto-launch --cache-none --fast-disk --disable-pinned-memory \
  --extra-model-paths-config "$R"/minimax/extra_model_paths.yaml \
  --input-directory "$R"/minimax/input \
  --output-directory "$R"/out/h3 \
  --user-directory "$R"/minimax/comfy_user "$@"
