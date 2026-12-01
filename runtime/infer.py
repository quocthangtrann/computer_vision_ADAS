"""The network-running part. Every backend has the same interface:  run(x) -> types.Logits

  x:  (1, 3, H, W) int8, C-contiguous, NCHW, RGB channels, q = clip(floor(((RGB - mean) / std) / s_in + 0.5), -127, 127)
      (s_in = int8_meta.json["input"]["scale"]). Only OnnxBackend(input_kind="float") takes an already normalized (1, 3, H, W) float32.
  out: Logits(q = (4, h, w) int8, scale = int8_meta.json["output"]["scale"])  or  Logits(f = (4, h, w) float32) for ONNX.
      B: H x W = 320 x 640, h x w = 40 x 80, classes in the order of types.CLASSES.

Backends:
  onnx     onnxruntime on the pack's FP32 ONNX file (BN already folded). For cross-checking, not the INT8 path.
  int8ref  pure-NumPy integer reference (the pack's int8_ref.py, same as repo/int8_ref.py) with int8_model.npz, int8_meta.json.
           Slow (a few seconds per frame on the A53, not measured) but bit-identical to int8_sim.py: used to verify the IP.
  vart     DPU through VART (TV2, baseline): NOT DONE.
  ip       the custom CNN IP on the PL (TV2): NOT DONE.
"""
import importlib.util
import json
import os

import numpy as np

from runtime import types as T
from runtime.preprocess import load_json


class Backend:
    input_kind = 'int8'        # 'int8' or 'float'
    name = ''

    def run(self, x) -> T.Logits:
        raise NotImplementedError


class OnnxBackend(Backend):
    name = 'onnx'

    def __init__(self, onnx_path, input_scale=None, input_kind='float', threads=0):
        import onnxruntime as ort
        so = ort.SessionOptions()
        if threads:
            so.intra_op_num_threads = threads
        self.sess = ort.InferenceSession(onnx_path, so, providers=['CPUExecutionProvider'])
        self.inp = self.sess.get_inputs()[0].name
        self.input_kind = input_kind
        self.input_scale = input_scale
        assert input_kind in ('float', 'int8'), input_kind
        assert input_kind == 'float' or input_scale is not None, 'input_kind="int8" needs input_scale to dequantize the input'

    def run(self, x):
        if self.input_kind == 'int8':      # dequantize the input: the FP32 network sees exactly the image the IP sees
            assert x.dtype == np.int8, x.dtype
            x = x.astype(np.float32) * np.float32(self.input_scale)
        out = self.sess.run(None, {self.inp: np.ascontiguousarray(x, np.float32)})[0]
        return T.Logits(f=out[0].astype(np.float32))


def _load_module(path):
    spec = importlib.util.spec_from_file_location('int8_ref_runtime', path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class Int8RefBackend(Backend):
    name = 'int8ref'

    def __init__(self, pack_dir, int8_ref_py=None):
        py = int8_ref_py or os.path.join(pack_dir, 'int8_ref.py')
        if not os.path.exists(py):
            raise FileNotFoundError(f'{py} not found (the INT8 pack must contain int8_ref.py, or point "int8_ref_py" to repo/int8_ref.py)')
        self.ref = _load_module(py)
        z = np.load(os.path.join(pack_dir, 'int8_model.npz'))
        self.model = {k: z[k] for k in z.files}          # decompress once (NpzFile decompresses again on every access)
        self.meta = load_json(os.path.join(pack_dir, 'int8_meta.json'))
        self.in_shape = tuple(self.meta['input']['shape'])
        self.out_name = self.meta['output']['name']
        self.out_scale = float(self.meta['output']['scale'])

    def run(self, x):
        assert x.dtype == np.int8 and x.shape == self.in_shape, (x.dtype, x.shape, self.in_shape)
        Tm = self.ref.run(self.model, self.meta, x)
        return T.Logits(q=Tm[self.out_name][0].astype(np.int8), scale=self.out_scale)


class VartBackend(Backend):
    """DPU (Vitis AI, VART) on the KV260: TV2's baseline. NOT DONE.

    Needs: an .xmodel compiled from the same ONNX (the Vitis AI quantizer has its own scales, do NOT use int8_model.npz).
    The DPU input is usually NHWC int8 with a power-of-2 scale (fix_point): q_dpu = round(x * 2^fix_point), different from the pack's s_in.
    Output: NHWC int8 (1, 40, 80, 4) with its own fix_point -> convert to (4, 40, 80) and scale = 2^-fix_point.
    Memory: use the runner's buffers (get_inputs()/get_outputs()), no allocation per frame.
    """
    name = 'vart'

    def __init__(self, *a, **k):
        raise NotImplementedError('the vart backend is not done: waiting for TV2 (xmodel, input/output fix_point)')


class IpBackend(Backend):
    """The custom CNN IP on the PL (TV2). NOT DONE: waiting for the memory contract (E3, Y6).

    Assumed layout (NOT yet confirmed with TV2):
      in   DDR, int8, contiguous NCHW, (1, 3, 320, 640) = 614,400 bytes; RGB channels; scale s_in from int8_meta.json.
           The IP may need the channels padded from 3 to 16 (question 5 in the pack README) and 64-byte aligned addresses.
      out  DDR, int8, NCHW, (1, 4, 40, 80) = 12,800 bytes; logit = q * s_out (int8_meta.json["output"]["scale"]).
      control: write the in/out addresses to the AXI-Lite registers, set start, wait for the interrupt or poll the done flag (UIO or XRT driver).
    Verifying the IP: compare the output bit by bit with Int8RefBackend on the pack's golden_int8.npz.
    """
    name = 'ip'

    def __init__(self, *a, **k):
        raise NotImplementedError('the ip backend is not done: waiting for TV2 (driver, addresses, memory layout)')


def make_backend(cfg, pack_dir, input_scale):
    """cfg: the "backend" entry of config/pipeline_*.json (a name string or a dict with a "name" key)."""
    if isinstance(cfg, str):
        cfg = {'name': cfg}
    name = cfg['name']
    if name == 'onnx':
        return OnnxBackend(os.path.join(pack_dir, cfg['onnx_file']), input_scale, cfg.get('onnx_input', 'float'), cfg.get('threads', 0))
    if name == 'int8ref':
        return Int8RefBackend(pack_dir, cfg.get('int8_ref_py'))
    if name == 'vart':
        return VartBackend(cfg)
    if name == 'ip':
        return IpBackend(cfg)
    raise ValueError(f'unknown backend: {name}')
