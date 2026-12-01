"""The 4 output tiers of the perception layer and the perception_v0 binary packet (full description: docs/interfaces/perception_v0.md).

Tier 0  Logits      INT8 logits on the network output grid (1/8 of the input image for B: 4 x 40 x 80) plus a scale (logit = q * scale).
Tier 1  Mask        uint8 mask on the network input grid (B: 320 x 640): 0 not road, 1 road not ours, 2 ego lane, 3 adjacent lane.
Tier 2  Tier2       CAMERA FRAME pixel coordinates (origin at the top-left corner, x to the right, y downwards; pixel centers at integers, as in OpenCV):
                    N columns: the farthest row still drivable, counted continuously from the bottom up; M sample rows: left edge, right edge, center of the ego lane.
Tier 3  Tier3       vehicle frame, units cm. NO webcam calibration yet (S4): every value is NaN and every validity flag is 0.

Every invalid value is NaN and has its flag set to 0: always read the flag before using the value.
Uses only the standard library and NumPy.
"""
import struct
import zlib
from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple

import numpy as np

CLASSES = ('not road', 'road not ours', 'ego lane', 'adjacent lane')
NOT_ROAD, ROAD_NOT_OURS, EGO_LANE, ADJ_LANE = 0, 1, 2, 3

# per-column flags (tiers 2 and 3)
COL_VALID = 1          # the bottom pixel of the column is drivable, the y value is meaningful
COL_REACHES_TOP = 2    # drivable up to the top row of the grid: the real free space may extend farther (y is a bound)
# per-sample-row flags (tiers 2 and 3)
ROW_LEFT = 1           # left edge of the ego lane seen (does not touch the left image border)
ROW_RIGHT = 2          # right edge seen (does not touch the right image border)
ROW_CENTER = 4         # center valid (both edges seen)
ROW_OBSTACLE = 8       # inside the lane, a "not road" region is sandwiched between two ego-lane segments (obstacle in the lane)
ROW_FOUND = 16         # the row has ego-lane pixels (even if an edge touches the border)

# packet flags (the flags field in the header)
PKT_HAS_LOGITS = 1
PKT_HAS_MASK = 2
PKT_TIER3_CALIBRATED = 4
PKT_DRIVABLE_CLASS1 = 8    # the tier-2 "drivable" also counts class 1 (road not ours)
PKT_FAST_POST = 16         # post-processing is not the standard one (fast, half or quarter): tier 2 is computed on a grid coarser than the input image

MAGIC = b'PERC'
VERSION = 0
#        magic ver hsz seq  t_cap t_pub flags fw  fh  gw  gh  ncol nrow model plsz t_pre t_inf t_post t_t2
HEADER = struct.Struct('<4sHHIQQIHHHHHH16sIIIII')
STAGES = ('pre', 'infer', 'post', 'tier2')     # time of each stage (microseconds) stored in the header
LOGITS_HDR = struct.Struct('<fHHHH6f')        # scale, c, h, w, reserved, affine 2x3 (logit grid -> frame)
MASK_HDR = struct.Struct('<HH6f')             # h, w, affine 2x3 (mask grid -> frame)
CRC = struct.Struct('<I')


@dataclass
class Logits:
    """Tier 0. q: int8 (C, h, w) with a scale; or f: float32 (C, h, w) when the backend returns floats (ONNX)."""
    q: Optional[np.ndarray] = None
    scale: Optional[float] = None
    f: Optional[np.ndarray] = None

    def as_float(self) -> np.ndarray:
        """Convert to floats exactly as int8_sim.logits_of does: q.astype(float32) * float32(scale)."""
        if self.f is not None:
            return self.f
        return self.q.astype(np.float32) * np.float32(self.scale)

    @property
    def shape(self):
        return (self.q if self.q is not None else self.f).shape


@dataclass
class Mask:
    """Tier 1. m: uint8 (h, w), values 0..3. grid_to_frame: 3x3 matrix mapping (x, y, 1) on this grid to frame pixels."""
    m: np.ndarray
    grid_to_frame: np.ndarray


@dataclass
class Tier2:
    """Tier 2, in camera-frame pixels (float32). Column i: col_x[i] is the x of the column, col_y[i] is the top edge of the drivable segment
    that runs continuously from the bottom of the grid (the boundary between the last drivable pixel and the non-drivable pixel above it).
    Row k (k = 0 is the row nearest the vehicle): row_y[k], left edge row_left[k], right edge row_right[k], center row_center[k] of the ego lane."""
    col_x: np.ndarray
    col_y: np.ndarray
    col_flags: np.ndarray
    row_y: np.ndarray
    row_left: np.ndarray
    row_right: np.ndarray
    row_center: np.ndarray
    row_flags: np.ndarray

    @property
    def n_cols(self):
        return len(self.col_x)

    @property
    def n_rows(self):
        return len(self.row_y)


@dataclass
class Tier3:
    """Tier 3, vehicle frame, cm (float32). Axes: fwd forward from the front bumper, lat positive to the left. NOT calibrated: NaN, flags 0."""
    col_lat_cm: np.ndarray
    col_fwd_cm: np.ndarray
    col_flags: np.ndarray
    row_fwd_cm: np.ndarray
    row_left_cm: np.ndarray
    row_right_cm: np.ndarray
    row_center_cm: np.ndarray
    row_flags: np.ndarray

    @classmethod
    def empty(cls, n_cols, n_rows):
        nan = lambda n: np.full(n, np.nan, np.float32)
        return cls(nan(n_cols), nan(n_cols), np.zeros(n_cols, np.uint8),
                   nan(n_rows), nan(n_rows), nan(n_rows), nan(n_rows), np.zeros(n_rows, np.uint8))


@dataclass
class PerceptionResult:
    seq: int
    t_capture_ns: int
    frame_wh: Tuple[int, int]
    grid_wh: Tuple[int, int]          # grid used to compute tier 2 (the network input grid, or the logit grid in the fast variants)
    tier2: Tier2
    tier3: Tier3
    model: str = ''
    logits: Optional[Logits] = None
    mask: Optional[Mask] = None
    timings_us: Dict[str, int] = field(default_factory=dict)
    drivable_class1: bool = False
    fast: bool = False
    tier3_calibrated: bool = False
    t_publish_ns: int = 0
    logits_grid_to_frame: Optional[np.ndarray] = None


def _pad4(n):
    return (-n) % 4


def _affine6(M):
    M = np.asarray(M, np.float64)
    return [float(v) for v in M[:2, :].ravel()]


def _from6(v):
    M = np.eye(3)
    M[:2, :] = np.asarray(v, np.float64).reshape(2, 3)
    return M


def _f32(a, n):
    a = np.ascontiguousarray(a, dtype='<f4')
    assert a.shape == (n,), (a.shape, n)
    return a.tobytes()


def _u8(a, n):
    a = np.ascontiguousarray(a, dtype=np.uint8)
    assert a.shape == (n,), (a.shape, n)
    return a.tobytes()


def payload_size(n_cols, n_rows, logits_chw=None, mask_hw=None):
    """Size in bytes of the body (excluding the header and the CRC)."""
    n = 2 * 4 * (2 * n_cols + 4 * n_rows)             # tiers 2 and 3: floats
    fl = 2 * (n_cols + n_rows)
    n += fl + _pad4(fl)                                  # uint8 flags, padded to a multiple of 4
    if logits_chw is not None:
        c, h, w = logits_chw
        n += LOGITS_HDR.size + c * h * w + _pad4(c * h * w)
    if mask_hw is not None:
        h, w = mask_hw
        n += MASK_HDR.size + h * w + _pad4(h * w)
    return n


def packet_size(n_cols, n_rows, logits_chw=None, mask_hw=None):
    return HEADER.size + payload_size(n_cols, n_rows, logits_chw, mask_hw) + CRC.size


def pack(r: PerceptionResult, include_logits=False, include_mask=False, t_publish_ns=None) -> bytes:
    """PerceptionResult -> bytes (little-endian). Tiers 0 and 1 are packed only when requested and present in r."""
    t2, t3 = r.tier2, r.tier3
    N, M = t2.n_cols, t2.n_rows
    assert t3.col_flags.shape == (N,) and t3.row_flags.shape == (M,), 'tier 3 must have the same number of columns and rows as tier 2'
    inc_l = include_logits and r.logits is not None and r.logits.q is not None
    inc_m = include_mask and r.mask is not None
    flags = ((PKT_HAS_LOGITS if inc_l else 0) | (PKT_HAS_MASK if inc_m else 0) | (PKT_TIER3_CALIBRATED if r.tier3_calibrated else 0)
             | (PKT_DRIVABLE_CLASS1 if r.drivable_class1 else 0) | (PKT_FAST_POST if r.fast else 0))
    body = [_f32(t2.col_x, N), _f32(t2.col_y, N), _f32(t2.row_y, M), _f32(t2.row_left, M), _f32(t2.row_right, M), _f32(t2.row_center, M),
            _f32(t3.col_lat_cm, N), _f32(t3.col_fwd_cm, N), _f32(t3.row_fwd_cm, M), _f32(t3.row_left_cm, M), _f32(t3.row_right_cm, M),
            _f32(t3.row_center_cm, M),
            _u8(t2.col_flags, N), _u8(t2.row_flags, M), _u8(t3.col_flags, N), _u8(t3.row_flags, M), b'\0' * _pad4(2 * (N + M))]
    lchw = mhw = None
    if inc_l:
        q = np.ascontiguousarray(r.logits.q, np.int8)
        q = q[0] if q.ndim == 4 else q
        lchw = q.shape
        A = r.logits_grid_to_frame if r.logits_grid_to_frame is not None else np.eye(3)
        body += [LOGITS_HDR.pack(float(r.logits.scale), *lchw, 0, *_affine6(A)), q.tobytes(), b'\0' * _pad4(q.size)]
    if inc_m:
        m = np.ascontiguousarray(r.mask.m, np.uint8)
        mhw = m.shape
        body += [MASK_HDR.pack(*mhw, *_affine6(r.mask.grid_to_frame)), m.tobytes(), b'\0' * _pad4(m.size)]
    body = b''.join(body)
    assert len(body) == payload_size(N, M, lchw, mhw)
    tp = int(t_publish_ns if t_publish_ns is not None else r.t_publish_ns)
    model = r.model.encode('ascii', 'replace')[:16].ljust(16, b'\0')
    tu = [min(int(r.timings_us.get(s, 0)), 0xFFFFFFFF) for s in STAGES]
    hdr = HEADER.pack(MAGIC, VERSION, HEADER.size, r.seq & 0xFFFFFFFF, int(r.t_capture_ns), tp, flags, *r.frame_wh, *r.grid_wh,
                      N, M, model, len(body), *tu)
    buf = hdr + body
    return buf + CRC.pack(zlib.crc32(buf) & 0xFFFFFFFF)


class PacketError(ValueError):
    pass


def unpack(buf: bytes) -> PerceptionResult:
    """bytes -> PerceptionResult. Checks the magic, the version, the length and the CRC32; raises PacketError on any mismatch."""
    if len(buf) < HEADER.size + CRC.size:
        raise PacketError(f'packet too short: {len(buf)} bytes')
    (magic, ver, hsz, seq, tc, tp, flags, fw, fh, gw, gh, N, M, model, plsz, *tu) = HEADER.unpack_from(buf, 0)
    if magic != MAGIC:
        raise PacketError(f'wrong magic: {magic!r}')
    if ver != VERSION:
        raise PacketError(f'version {ver}, this decoder is version {VERSION}')
    if hsz != HEADER.size or len(buf) != hsz + plsz + CRC.size:
        raise PacketError(f'wrong length: header {hsz}, body {plsz}, packet {len(buf)}')
    (crc,) = CRC.unpack_from(buf, len(buf) - CRC.size)
    if zlib.crc32(buf[:-CRC.size]) & 0xFFFFFFFF != crc:
        raise PacketError('CRC32 mismatch')
    o = hsz

    def f32(n):
        nonlocal o
        a = np.frombuffer(buf, '<f4', n, o).astype(np.float32)
        o += 4 * n
        return a

    def u8(n):
        nonlocal o
        a = np.frombuffer(buf, np.uint8, n, o).copy()
        o += n
        return a

    cx, cy, ry, rl, rr, rc = f32(N), f32(N), f32(M), f32(M), f32(M), f32(M)
    a3 = [f32(N), f32(N), f32(M), f32(M), f32(M), f32(M)]
    cf2, rf2, cf3, rf3 = u8(N), u8(M), u8(N), u8(M)
    o += _pad4(2 * (N + M))
    logits = mask = A_l = None
    if flags & PKT_HAS_LOGITS:
        scale, c, h, w, _, *aff = LOGITS_HDR.unpack_from(buf, o)
        o += LOGITS_HDR.size
        q = np.frombuffer(buf, np.int8, c * h * w, o).reshape(c, h, w).copy()
        o += c * h * w + _pad4(c * h * w)
        logits, A_l = Logits(q=q, scale=float(scale)), _from6(aff)
    if flags & PKT_HAS_MASK:
        h, w, *aff = MASK_HDR.unpack_from(buf, o)
        o += MASK_HDR.size
        mask = Mask(np.frombuffer(buf, np.uint8, h * w, o).reshape(h, w).copy(), _from6(aff))
        o += h * w + _pad4(h * w)
    if o != hsz + plsz:
        raise PacketError(f'packet body is {plsz} bytes but {o - hsz} were read')
    return PerceptionResult(
        seq=seq, t_capture_ns=tc, frame_wh=(fw, fh), grid_wh=(gw, gh),
        tier2=Tier2(cx, cy, cf2, ry, rl, rr, rc, rf2),
        tier3=Tier3(a3[0], a3[1], cf3, a3[2], a3[3], a3[4], a3[5], rf3),
        model=model.rstrip(b'\0').decode('ascii', 'replace'), logits=logits, mask=mask,
        timings_us=dict(zip(STAGES, tu)), drivable_class1=bool(flags & PKT_DRIVABLE_CLASS1), fast=bool(flags & PKT_FAST_POST),
        tier3_calibrated=bool(flags & PKT_TIER3_CALIBRATED), t_publish_ns=tp, logits_grid_to_frame=A_l)
