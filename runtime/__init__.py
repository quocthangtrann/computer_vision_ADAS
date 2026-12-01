"""Board-side runtime (KV260, A53): only NumPy and OpenCV, Python 3.10, no PyTorch.

Flow: camera frame -> preprocess -> infer (network) -> postprocess -> types.pack (perception_v0 packet).
Run:  python -m runtime.pipeline --config config/pipeline_b.json --root DIR_CONTAINING_THE_PACK --images 'images/*.jpg'
"""
