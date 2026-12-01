"""Board-side post-processing: logits (INT8 with a scale, or floats) -> 4-class mask -> tier 2 (camera-frame pixel coordinates).

Standard variant (mode "standard"), matching how train_v3.py / int8_sim.py evaluate:
  float32 logit = q * scale -> bilinear upsample (align_corners=False) to the network input grid (B: 320 x 640) -> per-pixel argmax over classes.
  upsample_bilinear() rewrites F.interpolate(mode='bilinear', align_corners=False) in NumPy float32, with the same order of operations
  (horizontal first: t = x0*w0 + x1*w1; then vertical: t0*h0 + t1*h1). The agreement with torch is measured in tests/test_postprocess.py.
Fast variant (mode "fast"): argmax directly on the logit grid (B: 40 x 80) with integers, no bilinear upsample; the mask is pixel-repeated
  (nearest) up to the input grid so that tier 2 samples the same rows and columns as the standard variant.
  fast_deviation() reports the deviation (mask pixels and tier-2 coordinates) from the standard variant.
Coarse-grid variants (modes "half", "quarter"): the same bilinear + argmax as the standard variant but only upsampled to the input grid divided by 2 (B: 160 x 320)
  or by 4 (B: 80 x 160): 4 or 16 times fewer pixels. Tier 2 is computed directly on the coarse grid with that grid's grid -> frame matrix,
  so coordinates are still frame pixels; the sampling error is at most one coarse-grid pixel (B: about 4 or 8 frame pixels horizontally).
  The deviation from the standard variant is measured with tier2_deviation(); the acceptable level is set by the user (see runtime/eval_dataset.py).

Tier 2 (compute_tier2):
  - N evenly spaced columns on the grid (the center of column i is at x = (i + 0.5) * W / N). For each column, count from the bottom row upwards the CONTINUOUS
    "drivable" pixels (class 2 or 3; optionally class 1 too). col_y = the top edge of that run. If the bottom pixel is not drivable -> validity flag 0.
  - M evenly spaced sample rows between row_bottom_frac and row_top_frac of the grid height (k = 0 is the row nearest the vehicle).
    For each row: the class-2 runs (ego lane). Two runs sandwiching a gap that is ALL class 0 (obstacle in the lane), where the gap is
    no wider than merge_max_gap_frac * W, are merged and the ROW_OBSTACLE flag is set. The run containing (or nearest to) the reference position is chosen:
    the first row uses the vehicle axis ego_x_frac * W, the following rows use the center of the row just below (following the lane from near to far).
    The left/right edges are the outer boundaries of the run; an edge touching the image border is not valid; the center is valid only when both edges are valid.
All default parameters are NOT yet tuned on real images (they need the webcam calibration S4).
"""
from dataclasses import dataclass

import numpy as np

from runtime import types as T
from runtime.preprocess import apply


def _lin(in_size, out_size):
    """Linear interpolation indices and weights like torch (align_corners=False), computed in float32."""
    scale = np.float32(in_size) / np.float32(out_size)
    d = np.arange(out_size, dtype=np.float32)
    src = scale * (d + np.float32(0.5)) - np.float32(0.5)
    src = np.maximum(src, np.float32(0))
    i0 = src.astype(np.int64)                      # src >= 0, so truncating the fraction = rounding down
    l1 = np.clip(src - i0.astype(np.float32), np.float32(0), np.float32(1)).astype(np.float32)
    l0 = (np.float32(1) - l1).astype(np.float32)
    i1 = np.where(i0 < in_size - 1, i0 + 1, i0)
    return i0, i1, l0, l1


_LIN_CACHE = {}


def upsample_bilinear(x, out_h, out_w):
    """x: (C, h, w) float32 -> (C, out_h, out_w) float32, like F.interpolate(bilinear, align_corners=False)."""
    C, h, w = x.shape
    key = (h, w, out_h, out_w)
    if key not in _LIN_CACHE:
        _LIN_CACHE[key] = (_lin(h, out_h), _lin(w, out_w))
    (h0, h1, a0, a1), (w0, w1, b0, b1) = _LIN_CACHE[key]
    x = np.asarray(x, np.float32)
    t = x[:, :, w0] * b0 + x[:, :, w1] * b1                 # (C, h, out_w)
    return t[:, h0, :] * a0[None, :, None] + t[:, h1, :] * a1[None, :, None]


def argmax_classes(x):
    """(C, H, W) -> (H, W) uint8; on a tie take the smallest class (like torch.argmax and np.argmax)."""
    return np.argmax(x, axis=0).astype(np.uint8)


def mask_standard(logits: T.Logits, out_h, out_w):
    lg = logits.as_float()
    lg = lg[0] if lg.ndim == 4 else lg
    return argmax_classes(upsample_bilinear(lg, out_h, out_w))


def mask_fast(logits: T.Logits):
    """argmax on the logit grid. For INT8: compare q directly (one scale for every class, so the same result as q * scale)."""
    a = logits.q if logits.q is not None else logits.f
    a = a[0] if a.ndim == 4 else a
    return argmax_classes(a)


def nearest_resize(m, out_h, out_w):
    """Nearest down/up-scaling like F.interpolate(mode='nearest'): source = floor(destination * in / out)."""
    h, w = m.shape
    iy = np.minimum(np.floor(np.arange(out_h) * (h / out_h)).astype(np.int64), h - 1)
    ix = np.minimum(np.floor(np.arange(out_w) * (w / out_w)).astype(np.int64), w - 1)
    return m[iy][:, ix]


@dataclass
class Tier2Config:
    n_cols: int = 32
    n_rows: int = 8
    drivable_include_class1: bool = False
    row_top_frac: float = 0.6
    row_bottom_frac: float = 0.98
    ego_x_frac: float = 0.5
    merge_max_gap_frac: float = 0.5

    @classmethod
    def from_dict(cls, d):
        return cls(**{k: v for k, v in (d or {}).items() if k in cls.__dataclass_fields__})


def sample_rows(H, cfg: Tier2Config):
    """Indices of the sample rows on a grid of height H; element 0 is the row nearest the vehicle (bottom)."""
    yb, yt = cfg.row_bottom_frac * (H - 1), cfg.row_top_frac * (H - 1)
    if cfg.n_rows == 1:
        return np.array([int(round(yb))])
    return np.clip(np.round(np.linspace(yb, yt, cfg.n_rows)).astype(np.int64), 0, H - 1)


def sample_cols(W, cfg: Tier2Config):
    return np.minimum(np.floor((np.arange(cfg.n_cols) + 0.5) * W / cfg.n_cols).astype(np.int64), W - 1)


def _runs(b):
    """The continuous True runs of a 1-D bool array: a list of (start, end) with both ends included."""
    d = np.diff(np.concatenate([[0], b.astype(np.int8), [0]]))
    return list(zip(np.where(d == 1)[0], np.where(d == -1)[0] - 1))


def lane_row(row, ref_x, max_gap):
    """One mask row -> (left, right, flags) in grid coordinates (the outer boundaries of the run), or None if there is no class 2."""
    runs = _runs(row == T.EGO_LANE)
    if not runs:
        return None
    merged = []
    for a, b in runs:
        if merged:
            pa, pb, ob = merged[-1]
            gap = row[pb + 1:a]
            if len(gap) <= max_gap and np.all(gap == T.NOT_ROAD):
                merged[-1] = (pa, b, True)
                continue
        merged.append((a, b, False))
    dist = [0.0 if a - 0.5 <= ref_x <= b + 0.5 else min(abs(a - 0.5 - ref_x), abs(b + 0.5 - ref_x)) for a, b, _ in merged]
    a, b, ob = merged[int(np.argmin(dist))]
    W = len(row)
    fl = T.ROW_FOUND | (T.ROW_OBSTACLE if ob else 0)
    if a > 0:
        fl |= T.ROW_LEFT
    if b < W - 1:
        fl |= T.ROW_RIGHT
    if (fl & T.ROW_LEFT) and (fl & T.ROW_RIGHT):
        fl |= T.ROW_CENTER
    return a - 0.5, b + 0.5, fl


def compute_tier2(mask, g2f, cfg: Tier2Config = None) -> T.Tier2:
    """mask (H, W) uint8 0..3 on one grid; g2f: 3x3 grid -> frame matrix. Returns a Tier2 in frame pixels."""
    cfg = cfg or Tier2Config()
    H, W = mask.shape
    classes = (1, 2, 3) if cfg.drivable_include_class1 else (2, 3)
    drv = np.isin(mask, classes)
    xs = sample_cols(W, cfg)
    col = drv[::-1, xs]                                   # from the bottom up
    bad = ~col
    n_free = np.where(bad.any(0), bad.argmax(0), H)        # number of rows continuously drivable from the bottom
    cf = np.where(n_free > 0, T.COL_VALID, 0) | np.where(n_free == H, T.COL_REACHES_TOP, 0)
    yg = (H - n_free).astype(np.float64) - 0.5             # top edge of the highest drivable pixel
    cx, cy = apply(g2f, xs.astype(np.float64), yg)
    cy = np.where(n_free > 0, cy, np.nan)

    ys = sample_rows(H, cfg)
    M = len(ys)
    rl, rr, rc = (np.full(M, np.nan) for _ in range(3))
    rf = np.zeros(M, np.uint8)
    ref = cfg.ego_x_frac * W - 0.5
    max_gap = cfg.merge_max_gap_frac * W
    for k, y in enumerate(ys):
        r = lane_row(mask[y], ref, max_gap)
        if r is None:
            continue
        a, b, fl = r
        rf[k] = fl
        rl[k] = a if fl & T.ROW_LEFT else np.nan
        rr[k] = b if fl & T.ROW_RIGHT else np.nan
        rc[k] = (a + b) / 2 if fl & T.ROW_CENTER else np.nan
        ref = (a + b) / 2
    yy = ys.astype(np.float64)
    _, ry = apply(g2f, np.zeros(M), yy)
    f = lambda v: apply(g2f, v, yy)[0]
    return T.Tier2(cx.astype(np.float32), cy.astype(np.float32), cf.astype(np.uint8),
                   ry.astype(np.float32), f(rl).astype(np.float32), f(rr).astype(np.float32), f(rc).astype(np.float32), rf)


GRID_DIV = {'half': 2, 'quarter': 4}          # coarse-grid mode -> divisor of the input grid
MODES = ('standard', 'fast') + tuple(GRID_DIV)


class Postprocessor:
    def __init__(self, cfg=None):
        cfg = dict(cfg or {})
        self.mode = cfg.pop('mode', 'standard')
        assert self.mode in MODES, self.mode
        self.t2 = Tier2Config.from_dict(cfg)

    def mask(self, logits, net_hw, g2f_net):
        """Returns (mask, matrix from the mask grid -> frame).
        standard: bilinear + argmax on the network input grid. fast: argmax on the logit grid then nearest upscale (pixel repeat) to the input grid,
        so tier 2 samples the same rows and columns as the standard variant. half, quarter: bilinear + argmax on the input grid divided by 2 or by 4."""
        H, W = net_hw
        if self.mode == 'standard':
            return mask_standard(logits, H, W), g2f_net
        if self.mode == 'fast':
            return nearest_resize(mask_fast(logits), H, W), g2f_net
        d = GRID_DIV[self.mode]
        assert H % d == 0 and W % d == 0, f'grid {W}x{H} is not divisible by {d}'
        h, w = H // d, W // d
        return mask_standard(logits, h, w), logit_grid_to_frame(g2f_net, net_hw, (h, w))

    def tier2(self, mask, g2f):
        return compute_tier2(mask, g2f, self.t2)


def logit_grid_to_frame(g2f_net, net_hw, logit_hw):
    """Matrix for any (h, w) grid covering the same crop region -> frame, derived from the input grid -> frame matrix. Used for the logit grid and the coarse grids."""
    H, W = net_hw
    h, w = logit_hw
    s_x, s_y = W / w, H / h
    # x_net = (x_l + 0.5) * s - 0.5
    A = np.array([[s_x, 0.0, 0.5 * s_x - 0.5], [0.0, s_y, 0.5 * s_y - 0.5], [0.0, 0.0, 1.0]])
    return g2f_net @ A


def fast_deviation(logits, net_hw, g2f_net, cfg: Tier2Config = None):
    """Compare the fast variant with the standard one on one frame: fraction of agreeing pixels (on the input grid, the fast variant upscaled by nearest) and
    the tier-2 deviation (frame pixels) over the elements valid on both sides."""
    cfg = cfg or Tier2Config()
    H, W = net_hw
    ms = mask_standard(logits, H, W)
    mf = nearest_resize(mask_fast(logits), H, W)
    agree = float((mf == ms).mean())
    out = dict(pixel_agree=agree)
    out.update(tier2_deviation(compute_tier2(ms, g2f_net, cfg), compute_tier2(mf, g2f_net, cfg)))
    return out


def tier2_deviation(a: T.Tier2, b: T.Tier2):
    """Tier-2 deviation between two results (frame pixels) over the elements valid on both sides, and the number of elements valid on one side but not the other."""
    out = {}
    v = (a.col_flags & T.COL_VALID) & (b.col_flags & T.COL_VALID) > 0
    out['col_y_absdiff_px'] = np.abs(a.col_y - b.col_y)[v].tolist()
    out['col_valid_mismatch'] = int(((a.col_flags & T.COL_VALID) != (b.col_flags & T.COL_VALID)).sum())
    v = (a.row_flags & T.ROW_CENTER) & (b.row_flags & T.ROW_CENTER) > 0
    out['row_center_absdiff_px'] = np.abs(a.row_center - b.row_center)[v].tolist()
    out['row_center_valid_mismatch'] = int(((a.row_flags & T.ROW_CENTER) != (b.row_flags & T.ROW_CENTER)).sum())
    return out
