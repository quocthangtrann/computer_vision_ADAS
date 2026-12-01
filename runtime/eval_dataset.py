"""Evaluate the runtime on the 408 labeled test images (run on Colab: needs the original images in data/bdd100k_seg.tar and the real INT8 pack).

For each test image (order of the rows with split_v2 == test in data/v2/pilot_drv_manifest.csv, as in int8_sim.py):
  1280x720 JPEG in the tar -> PIL decode (as when the cache was built) -> runtime.pipeline (NumPy preprocessing, network, NumPy post-processing).
Checks:
  1. The preprocessed image is byte-identical to the cache pilot_drv_x_{W}x{H}.npy (same rule as training).
  2. IoU on the 320x160 grid (mask downscaled by nearest, compared with pilot_drv_y_320x160.npy), computed like iou_320 in int8_sim.py:
     int8ref against "pct" (or the pack's method), onnx against "fp32" in the pack's int8_sim_summary.json. A deviation above --tol is a FAIL.
  3. The NumPy mask equals the torch mask (F.interpolate bilinear + argmax, as in int8_sim.pred_at) if torch is available.
  4. The int8ref logits are bit-identical to the pack's test_int8_logits_quarter.npy on the images in data/v2/hd_test_{W}x{H}/ (the images int8_pack.py used).
  5. Lane-center deviation on the row nearest the vehicle against the labels (the runtime's own definition, see the end of the file); time of each stage.
  Printed section 5. Comparison of the post-processing modes (standard, fast, half = 1/2 grid, quarter = 1/4 grid): IoU, lane-center deviation, time (--modes).
     Criterion set BEFORE running: a mode that makes the fraction of images with a lane-center deviation > 100 px (counting predictions with no center) worse than standard by more than --max_gt100_worse is REJECTED.
  Printed section 6. Comparison of the preprocessing resize methods (--resizes; default pil_bilinear and cv2_linear) on the backend --cmp_backend (default onnx):
     pixels differing from the cache, IoU, time. Criterion set BEFORE running: if IoU (4 classes or road IoU) drops by more than --max_iou_drop against the default resize, KEEP the default resize.
  Printed sections 7 and 8. Two-thread overlapped run (Pipeline.run_stream) against sequential on the first --overlap_n frames: throughput and whether the results are identical; the pre + post + tier2 table against --target_ms.
Usage (root directory of the code):  python -m runtime.eval_dataset --root /content/drive/MyDrive/capstone_ai [--n 408] [--backends int8ref,onnx]
"""
import argparse
import csv
import io
import json
import os
import sys
import time

import numpy as np

from runtime import types as T
from runtime.pipeline import Pipeline, summarize
from runtime.postprocess import MODES, Postprocessor, compute_tier2, mask_standard, nearest_resize, tier2_deviation
from runtime.preprocess import Preprocessor, load_json

try:
    import torch
    import torch.nn.functional as F
except ImportError:
    torch = None


def iou_from_conf(c):
    """Like int8_sim.iou_from_conf: 4-class IoU and road IoU (classes 1..3 merged)."""
    c = np.asarray(c, float).reshape(4, 4)
    iou = [c[k, k] / (c[k].sum() + c[:, k].sum() - c[k, k]) for k in range(4)]
    road = c[1:, 1:].sum() / (c[1:, 1:].sum() + c[0, 1:].sum() + c[1:, 0].sum())
    return [float(v) for v in iou], float(road)


def tar_reader(root, seg_tar, scratch):
    """Return a function that reads JPEG bytes by (split, id), using the tar index of repo/make_hd_pilot.py (a local copy if present)."""
    sys.path.insert(0, os.path.join(root, 'repo'))
    import make_hd_pilot as mhp
    src = os.path.join(root, seg_tar)
    loc = os.path.join(scratch, os.path.basename(src)) if scratch else None
    path = loc if loc and os.path.exists(loc) and os.path.getsize(loc) == os.path.getsize(src) else src
    print('reading original images from', path, flush=True)
    imgs, _ = mhp.index_tar(path)
    fh = open(path, 'rb')

    def read(key):
        off, size = imgs[key]
        fh.seek(off)
        return fh.read(size)
    return read, fh


def decode(b, how):
    if how == 'cv2':
        import cv2
        return np.ascontiguousarray(cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR)[:, :, ::-1])
    from PIL import Image
    return np.asarray(Image.open(io.BytesIO(b)).convert('RGB'))


def fmt(v, d=1):
    return 'n/a' if v is None else f'{v:.{d}f}'


def lane_gt(y_hd, g2f, cfg):
    """Tier 2 computed on the labels (255 counts as not lane)."""
    y = np.where(y_hd == 255, 0, y_hd).astype(np.uint8)
    return compute_tier2(y, g2f, cfg)


def lane_add(L, t2, gt):
    """Add one image to the lane-center deviation statistics on the row nearest the vehicle (row 0). gt: tier 2 computed on the labels (or None)."""
    if gt is None:
        return
    a_ok, g_ok = bool(t2.row_flags[0] & T.ROW_CENTER), bool(gt.row_flags[0] & T.ROW_CENTER)
    if a_ok and g_ok:
        L['both'] += 1
        L['err'].append(float(abs(t2.row_center[0] - gt.row_center[0])))
    elif g_ok:
        L['gt_only'] += 1
    elif a_ok:
        L['pred_only'] += 1


def lane_summary(L):
    """frac_gt100: fraction > 100 px counting only images where both sides have a center (the old definition, which can look falsely good if a mode loses the center).
    frac_gt100_strict: an image whose label has a center but whose prediction has none counts as an error > 100 px (used for the post-processing mode criterion)."""
    e = np.array(L['err'])
    n_gt = L['both'] + L['gt_only']
    if not n_gt:
        return None
    return dict(both=L['both'], gt_only=L['gt_only'], pred_only=L['pred_only'], mean_px=float(e.mean()) if len(e) else None,
                p90_px=float(np.percentile(e, 90)) if len(e) else None, frac_gt100=float((e > 100).mean()) if len(e) else None,
                frac_gt100_strict=float(((e > 100).sum() + L['gt_only']) / n_gt))


def new_lane():
    return dict(err=[], both=0, gt_only=0, pred_only=0)


def iou_drop(ref, cur):
    """Largest drop (positive = cur is worse than ref) among the 4 class IoUs and the road IoU."""
    (ri, rr), (ci, cr) = ref, cur
    return max(max(r - c for r, c in zip(ri, ci)), rr - cr)


def mode_verdict(lc, base_lc, max_worse, min_images):
    """Pre-registered criterion for the post-processing mode: if the fraction of images with a lane-center deviation > 100 px (counting images with no center) is worse than standard by more than max_worse, REJECT.
    Below min_images images with a valid center on either side there is no conclusion (if the model does not find the lane the number is meaningless)."""
    if not (lc and base_lc and min(lc['both'], base_lc['both']) >= min_images):
        return f'inconclusive (no HD labels or fewer than {min_images} images with a lane center)'
    worse = lc['frac_gt100_strict'] - base_lc['frac_gt100_strict']
    return f'REJECT (worse by {worse:+.3f})' if worse > max_worse else f'ACCEPT (difference {worse:+.3f})'


def resize_verdict(drop, max_drop, ref):
    """Pre-registered criterion for the resize: if IoU drops by more than max_drop against the baseline, KEEP the baseline."""
    return f'KEEP {ref} (IoU drops {drop:.4f})' if drop > max_drop else f'PASS the IoU criterion (drop {drop:.4f}): can become the default'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default=os.environ.get('CAPSTONE_ROOT', '/content/drive/MyDrive/capstone_ai'))
    ap.add_argument('--config', default=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'config', 'pipeline_b.json'))
    ap.add_argument('--backends', default='int8ref,onnx')
    ap.add_argument('--n', type=int, default=0, help='0 = all 408 test images; fewer cannot be compared with int8_sim')
    ap.add_argument('--tol', type=float, default=0.001)
    ap.add_argument('--seg_tar', default='data/bdd100k_seg.tar')
    ap.add_argument('--scratch', default=os.environ.get('HD_SCRATCH', '/content/hd_scratch'))
    ap.add_argument('--decoder', default='pil', help='pil (as when the cache was built) or cv2')
    ap.add_argument('--n_gold', type=int, default=20, help='number of pack images used for the bit-by-bit logit comparison (at most 100)')
    ap.add_argument('--out', default='eval_runtime')
    ap.add_argument('--modes', default='standard,fast,half,quarter', help='post-processing modes to compare (standard is always included, as the baseline)')
    ap.add_argument('--resizes', default='pil_bilinear,cv2_linear', help='preprocessing resize methods to compare (the baseline is the one in the configuration)')
    ap.add_argument('--cmp_backend', default='onnx', help='backend for the resize and overlap comparisons (int8ref is very slow)')
    ap.add_argument('--max_iou_drop', type=float, default=0.001, help='if a resize drops IoU by more than this, keep the default resize')
    ap.add_argument('--max_gt100_worse', type=float, default=0.01, help='if a post-processing mode makes the > 100 px fraction worse than standard by more than this, do not use it')
    ap.add_argument('--min_lane_images', type=int, default=30, help='minimum number of images with a valid lane center on both sides before concluding on a post-processing mode')
    ap.add_argument('--target_ms', type=float, default=10.0, help='target for pre + post + tier2 (ms)')
    ap.add_argument('--overlap_n', type=int, default=60, help='number of frames for the overlapped-run measurement (0 = skip)')
    a = ap.parse_args()
    R = a.root
    bes = [b for b in a.backends.split(',') if b]
    pls = {b: Pipeline(a.config, R, backend=b) for b in bes}
    pl0 = pls[bes[0]]
    H, W = pl0.net_hw
    pack = pl0.pack_dir
    meta = load_json(os.path.join(pack, 'int8_meta.json'))
    summ = load_json(os.path.join(pack, 'int8_sim_summary.json'))
    method = meta.get('calibration', 'pct').split()[0]
    ref_key = {'int8ref': method, 'onnx': 'fp32'}
    t2cfg = pl0.post.t2
    print(f'pack {pack} | input grid {W}x{H} | backend {bes} | post-processing {pl0.post.mode} | input scale {pl0.pre.input_scale:.6g}', flush=True)

    modes = ['standard'] + [m for m in a.modes.split(',') if m and m != 'standard']
    for m in modes:
        assert m in MODES, f'unknown post-processing mode: {m}'
    posts = {m: Postprocessor({**pl0.cfg.get('postprocess', {}), 'mode': m}) for m in modes}
    cb = a.cmp_backend if a.cmp_backend in bes else bes[0]
    ref_rz = pl0.pre.method
    alt = {v: Preprocessor(dict(pl0.pre.cfg, resize=v), R) for v in a.resizes.split(',') if v and v != ref_rz}

    with open(os.path.join(R, 'data/v2/pilot_drv_manifest.csv'), newline='', encoding='utf-8') as f:
        man = list(csv.DictReader(f))
    te = [i for i, r in enumerate(man) if r['split_v2'] == 'test']
    n = min(a.n or len(te), len(te))
    V2 = os.path.join(R, 'data/v2')
    X = np.load(f'{V2}/pilot_drv_x_{W}x{H}.npy', mmap_mode='r') if os.path.exists(f'{V2}/pilot_drv_x_{W}x{H}.npy') else None
    Y320 = np.load(f'{V2}/pilot_drv_y_320x160.npy', mmap_mode='r')
    YHD = np.load(f'{V2}/pilot_drv_y_{W}x{H}.npy', mmap_mode='r') if os.path.exists(f'{V2}/pilot_drv_y_{W}x{H}.npy') else None
    read, fh = tar_reader(R, a.seg_tar, a.scratch)
    print(f'{len(te)} test images in the manifest, evaluating {n}', flush=True)

    conf = {b: np.zeros(16) for b in bes}
    torch_agree = {b: [0, 0] for b in bes}
    lane = {b: new_lane() for b in bes}
    # post-processing modes: one set of statistics per (backend, mode)
    MS = {b: {m: dict(conf=np.zeros(16), agree=[], dc=[], dy=[], vmis=0, post=[], t2=[], lane=new_lane(), shape=None) for m in modes} for b in bes}
    # resize methods: the baseline (configuration) comes from the main loop on backend cb, the other methods are run additionally on cb
    RZ = {v: dict(pre=[], pix_bad=0, pix_n=0, absdiff=0.0, conf=np.zeros(16), lane=new_lane()) for v in alt}
    pre_ms = []
    bench = []
    times = {b: [] for b in bes}
    pix_bad = pix_n = 0
    dec_diff = []
    masks_cmp = [0, 0]
    T0 = time.time()
    for j in range(n):
        i = te[j]
        r = man[i]
        b = read((r['v1_split'], r['id']))
        frame = decode(b, a.decoder)
        if j < 10 and a.decoder == 'pil':
            try:
                dec_diff.append(int((decode(b, 'cv2') != frame).any(-1).sum()))
            except Exception:
                pass
        t0 = time.perf_counter_ns()
        p = pl0.pre(frame)
        t_pre = time.perf_counter_ns() - t0
        pre_ms.append(t_pre / 1e6)
        if a.overlap_n and j < a.overlap_n:
            bench.append(frame)
        if X is not None:
            pix_bad += int((p.image != np.asarray(X[i])).any(-1).sum())
            pix_n += H * W
        y3 = np.asarray(Y320[i])
        v = y3 < 4
        gt = lane_gt(np.asarray(YHD[i]), p.grid_to_frame, t2cfg) if YHD is not None else None
        mk = {}
        for be in bes:
            t1 = time.perf_counter_ns()
            res = pls[be].process_prepared(p, keep=True, t0=t1)
            res.timings_us['pre'] = t_pre // 1000
            times[be].append(dict(res.timings_us))
            m = res.mask.m
            mk[be] = m
            P3 = nearest_resize(m, 160, 320)
            conf[be] += np.bincount(y3[v].astype(np.int64) * 4 + P3[v], minlength=16)
            if torch is not None and m.shape == (H, W):
                lg = res.logits.as_float()
                ref = F.interpolate(torch.from_numpy(lg[None]), size=(H, W), mode='bilinear', align_corners=False).argmax(1)[0].numpy()
                torch_agree[be][0] += int((ref == m).sum())
                torch_agree[be][1] += m.size
            lane_add(lane[be], res.tier2, gt)
            std_P3 = std_t2 = None
            for md in modes:         # same logits, each post-processing mode (standard goes first, as the baseline)
                ps, S = posts[md], MS[be][md]
                tq = time.perf_counter_ns()
                m2, g2 = ps.mask(res.logits, (H, W), p.grid_to_frame)
                tr = time.perf_counter_ns()
                t2r = ps.tier2(m2, g2)
                te_ = time.perf_counter_ns()
                S['post'].append((tr - tq) / 1e6)
                S['t2'].append((te_ - tr) / 1e6)
                S['shape'] = m2.shape
                P3m = nearest_resize(m2, 160, 320) if m2.shape != (160, 320) else m2
                S['conf'] += np.bincount(y3[v].astype(np.int64) * 4 + P3m[v], minlength=16)
                if md == 'standard':
                    std_P3, std_t2 = P3m, t2r
                S['agree'].append(float((P3m == std_P3).mean()))
                d = tier2_deviation(t2r, std_t2)
                S['dc'] += d['row_center_absdiff_px']
                S['dy'] += d['col_y_absdiff_px']
                S['vmis'] += d['col_valid_mismatch'] + d['row_center_valid_mismatch']
                lane_add(S['lane'], t2r, gt)
        for rv, pv in alt.items():       # other resize methods, run on backend cb with standard post-processing
            Z = RZ[rv]
            tq = time.perf_counter_ns()
            pr = pv(frame)
            Z['pre'].append((time.perf_counter_ns() - tq) / 1e6)
            if X is not None:
                dd = np.abs(pr.image.astype(np.int16) - np.asarray(X[i]).astype(np.int16))
                Z['pix_bad'] += int((dd > 0).any(-1).sum())
                Z['pix_n'] += H * W
                Z['absdiff'] += float(dd.mean())
            xin = pr.x_int8 if pls[cb].backend.input_kind == 'int8' else pv.to_float(pr.chw)
            mv = mask_standard(pls[cb].backend.run(xin), H, W)
            Pv = nearest_resize(mv, 160, 320)
            Z['conf'] += np.bincount(y3[v].astype(np.int64) * 4 + Pv[v], minlength=16)
            lane_add(Z['lane'], compute_tier2(mv, pr.grid_to_frame, t2cfg), gt)
        if len(bes) > 1:
            masks_cmp[0] += int((mk[bes[0]] == mk[bes[1]]).sum())
            masks_cmp[1] += mk[bes[0]].size
        if (j + 1) % 50 == 0 or j + 1 == n:
            print(f'  {j + 1}/{n} images | {time.time() - T0:.0f}s', flush=True)
    fh.close()

    out = dict(pack=pack, n=n, n_test=len(te), backends={}, net_wh=[W, H], mode=pl0.post.mode)
    print('\n=== 1) preprocessed image against the cache', f'pilot_drv_x_{W}x{H}.npy:',
          f'{pix_bad} / {pix_n} pixels differ' if X is not None else 'NO cache, skipped')
    out['preprocess_pixel_mismatch'] = pix_bad if X is not None else None
    if dec_diff:
        print(f'    (for reference) decoding the JPEG with cv2 differs from PIL in {dec_diff} pixels over the first 10 images: the board receives raw camera frames so this does not matter')
    print('=== 2) IoU on the 320x160 grid against int8_sim_summary.json (class order: ' + ', '.join(T.CLASSES) + ')')
    full = n == len(te)
    all_ok = pix_bad == 0 or X is None
    for be in bes:
        iou, road = iou_from_conf(conf[be])
        k = ref_key.get(be)
        ref = summ.get(k) if k else None
        o = dict(iou=iou, road=road, ref_key=k)
        line = f'  {be:8s} {[round(x, 4) for x in iou]} | road IoU {road:.4f}'
        if ref is not None:
            dev = max(max(abs(x - y) for x, y in zip(iou, ref['iou'])), abs(road - ref['road']))
            o.update(ref_iou=ref['iou'], ref_road=ref['road'], max_dev=dev)
            ok = full and dev <= a.tol
            all_ok &= ok
            o['pass'] = ok
            line += f' | int8_sim {k}: {[round(x, 4) for x in ref["iou"]]} road {ref["road"]:.4f} | largest deviation {dev:.5f} -> ' + \
                    ('PASS' if ok else ('FAIL' if full else f'cannot compare yet (only {n}/{len(te)} images)'))
        print(line)
        if torch is not None:
            o['torch_mask_agree'] = torch_agree[be][0] / max(torch_agree[be][1], 1)
            print(f'           NumPy mask equals the torch mask (int8_sim.pred_at): {o["torch_mask_agree"]:.6f}')
        lc = lane_summary(lane[be])
        if lc:
            o['lane_center_near'] = lc
            print(f'           lane-center deviation on the row nearest the vehicle (frame pixels, against the labels): {lc["both"]} images with a center on both sides | mean {fmt(lc["mean_px"])} | '
                  f'p90 {fmt(lc["p90_px"])} | fraction > 100 px: {fmt(lc["frac_gt100"], 3)} (counting missing centers: {fmt(lc["frac_gt100_strict"], 3)}) | '
                  f'label has one but prediction does not: {lc["gt_only"]} | the reverse: {lc["pred_only"]}')
        o['timing'] = summarize(times[be])
        out['backends'][be] = o
    if len(bes) > 1:
        out['mask_agree_between_backends'] = masks_cmp[0] / max(masks_cmp[1], 1)
        print(f'  pixel agreement {bes[0]} vs {bes[1]}: {out["mask_agree_between_backends"]:.4f}')

    print('=== 3) logits against the pack reference file (images in data/v2/hd_test_*)')
    tdir = os.path.join(V2, f'hd_test_{W}x{H}') if (W, H) != (320, 160) else os.path.join(R, 'handoff_s3a_v2/test')
    gq, gf = os.path.join(pack, 'test_int8_logits_quarter.npy'), os.path.join(pack, 'test_fp32_logits_quarter.npy')
    if os.path.isdir(tdir) and os.path.exists(gq):
        from PIL import Image
        lq, lf = np.load(gq), (np.load(gf) if os.path.exists(gf) else None)
        ng = min(a.n_gold, len(lq))
        for be in bes:
            bad, mx = 0, 0.0
            for k in range(ng):
                img = np.asarray(Image.open(f'{tdir}/test_{k:03d}.png').convert('RGB'))
                xq = pls[be].pre.quantize(img)
                x = xq if pls[be].backend.input_kind == 'int8' else pls[be].pre.to_float(img)
                lg = pls[be].backend.run(x)
                if lg.q is not None:
                    bad += int((lg.q != lq[k]).sum())
                elif lf is not None:
                    mx = max(mx, float(np.abs(lg.f - lf[k]).max()))
            if be == 'int8ref':
                print(f'  {be}: {ng} images, {bad} INT8 logit values differ -> ' + ('PASS (bit-identical)' if bad == 0 else 'FAIL'))
                all_ok &= bad == 0
                out['backends'][be]['gold_mismatch'] = bad
            else:
                print(f'  {be}: {ng} images, largest FP32 logit deviation {mx:.2e}')
                out['backends'][be]['gold_fp32_maxabs'] = mx
    else:
        print(f'  skipped: {tdir} or {gq} not found')

    print('=== 4) time of each stage (ms, CPU of the machine running this; NOT a measurement on the board)')
    for be in bes:
        print(f'  {be}:')
        for k, v in out['backends'][be]['timing'].items():
            print(f'    {k:6s} mean {v["mean_ms"]:8.1f} | p50 {v["p50_ms"]:8.1f} | p95 {v["p95_ms"]:8.1f}')
    mean = lambda v: float(np.mean(v)) if len(v) else None
    p95 = lambda v: float(np.percentile(v, 95)) if len(v) else None

    print(f'\n=== 5) post-processing modes, same logits (IoU on the 320x160 grid; lane-center deviation on the row nearest the vehicle against the labels, frame pixels; mean ms on the CPU running this)')
    print(f'    Pre-registered criterion: fraction > 100 px (counting images with no center) worse than standard by more than {a.max_gt100_worse} -> REJECT')
    out['modes'] = {}
    for be in bes:
        base = MS[be]['standard']
        base_iou, base_lc = iou_from_conf(base['conf']), lane_summary(base['lane'])
        print(f'  {be}:')
        print(f'    {"mode":8s} {"grid":8s} {"4-class IoU":28s} {"road":6s} {"ΔIoU*":7s} {"px agree":8s} {"p95|Δctr|":9s} {"mean":7s} {"p90":6s} {">100px":6s} {"strict":6s} {"post+t2 ms":10s} verdict')
        out['modes'][be] = {}
        for md in modes:
            S = MS[be][md]
            iou, road = iou_from_conf(S['conf'])
            lc = lane_summary(S['lane'])
            drop = iou_drop(base_iou, (iou, road))
            ms_ = (mean(S['post']) or 0) + (mean(S['t2']) or 0)
            verdict = 'baseline' if md == 'standard' else mode_verdict(lc, base_lc, a.max_gt100_worse, a.min_lane_images)
            out['modes'][be][md] = dict(grid_wh=[S['shape'][1], S['shape'][0]], iou=iou, road=road, iou_drop_vs_standard=drop, pixel_agree_vs_standard=mean(S['agree']),
                                        center_dev_p95_px=p95(S['dc']), col_y_dev_p95_px=p95(S['dy']), valid_mismatch=S['vmis'], lane_center_near=lc,
                                        post_ms=mean(S['post']), tier2_ms=mean(S['t2']), post_tier2_ms=ms_, verdict=verdict)
            print(f'    {md:8s} {S["shape"][1]}x{S["shape"][0]:<4d} {str([round(x, 4) for x in iou]):28s} {road:.4f} {drop:+.4f} {mean(S["agree"]):.4f}   '
                  f'{fmt(p95(S["dc"])):>9s} {fmt(lc and lc["mean_px"]):>7s} {fmt(lc and lc["p90_px"]):>6s} {fmt(lc and lc["frac_gt100"], 3):>6s} {fmt(lc and lc["frac_gt100_strict"], 3):>6s} '
                  f'{ms_:10.2f} {verdict}')
    print('    * ΔIoU = largest drop (4 classes and road IoU) against standard, positive = worse. "px agree" against standard on the 320x160 grid. '
          '">100px" counts only images where both sides have a center, "strict" counts an image with no predicted center as an error.')

    print(f'\n=== 6) preprocessing resize methods (backend {cb}, standard post-processing; baseline = {ref_rz} in the configuration)')
    print(f'    Pre-registered criterion: IoU (4 classes or road IoU) dropping by more than {a.max_iou_drop} against the baseline -> KEEP the baseline as the default')
    ref_iou = iou_from_conf(MS[cb]['standard']['conf'])
    ref_lc = lane_summary(MS[cb]['standard']['lane'])
    out['resize'] = {}
    print(f'    {"resize":12s} {"pixels off cache":22s} {"mean|Δ|":7s} {"pre ms (mean / p50 / p95)":26s} {"4-class IoU":28s} {"road":6s} {"ΔIoU*":7s} {"strict":6s} verdict')
    for rv in [ref_rz] + list(alt):
        Z = RZ.get(rv)
        if Z is None:
            pre, iou, road, lc = pre_ms, ref_iou[0], ref_iou[1], ref_lc
            pb, pn, ad = pix_bad, pix_n, 0.0
        else:
            pre, (iou, road), lc = Z['pre'], iou_from_conf(Z['conf']), lane_summary(Z['lane'])
            pb, pn, ad = Z['pix_bad'], Z['pix_n'], (Z['absdiff'] / n if X is not None else None)
        drop = 0.0 if Z is None else iou_drop(ref_iou, (iou, road))
        verdict = 'baseline' if Z is None else resize_verdict(drop, a.max_iou_drop, ref_rz)
        out['resize'][rv] = dict(pixel_mismatch=pb if X is not None else None, pixel_total=pn, mean_absdiff=ad, pre_ms=dict(mean=mean(pre), p50=float(np.percentile(pre, 50)), p95=p95(pre)),
                                 iou=iou, road=road, iou_drop_vs_ref=drop, lane_center_near=lc, verdict=verdict)
        pxs = f'{pb} / {pn} ({100 * pb / max(pn, 1):.1f}%)' if X is not None else 'no cache'
        print(f'    {rv:12s} {pxs:22s} {fmt(ad, 2):>7s} {mean(pre):7.2f} /{np.percentile(pre, 50):6.2f} /{p95(pre):6.2f}    {str([round(x, 4) for x in iou]):28s} {road:.4f} {drop:+.4f} '
              f'{fmt(lc and lc["frac_gt100_strict"], 3):>6s} {verdict}')
    print(f'    * Measured on the {cb} path: ' + ('normalized float image into the FP32 network, NOT through INT8 quantization' if pls[cb].backend.input_kind == 'float' else 'INT8-quantized image') +
          '. OpenCV of another version or platform (the board) may give a slightly different image; the NumPy version of PIL is deterministic, byte-identical.')

    ovl = None
    if bench and a.overlap_n:
        pb_ = pls[cb]
        pb_.process(bench[0])                           # warm up (the first onnxruntime run is slow)
        t0 = time.perf_counter()
        seq_r = [pb_.process(f) for f in bench]
        t_seq = (time.perf_counter() - t0) / len(bench)
        t0 = time.perf_counter()
        ovl_r = list(pb_.run_stream(bench))
        t_ovl = (time.perf_counter() - t0) / len(bench)
        same = all(np.array_equal(x.tier2.col_y, y.tier2.col_y, equal_nan=True) and np.array_equal(x.tier2.row_center, y.tier2.row_center, equal_nan=True) and
                   np.array_equal(x.tier2.row_flags, y.tier2.row_flags) and np.array_equal(x.tier2.col_flags, y.tier2.col_flags) for x, y in zip(seq_r, ovl_r))
        st = summarize([r.timings_us for r in seq_r])
        ideal = max(st['pre']['mean_ms'], st['infer']['mean_ms'] + st['post']['mean_ms'] + st['tier2']['mean_ms'])
        ovl = dict(backend=cb, n=len(bench), seq_ms_per_frame=1000 * t_seq, overlap_ms_per_frame=1000 * t_ovl, speedup=t_seq / t_ovl, identical=bool(same),
                   stage_mean_ms={k: v['mean_ms'] for k, v in st.items()}, ideal_ms_per_frame=ideal)
        out['overlap'] = ovl
        print(f'\n=== 7) two-thread overlapped run (backend {cb}, {len(bench)} frames, preprocessing {pb_.pre.method}, post-processing {pb_.post.mode})')
        print(f'    sequential {1000 * t_seq:.1f} ms/frame | overlapped {1000 * t_ovl:.1f} ms/frame | faster by {100 * (t_seq / t_ovl - 1):+.1f}% | results identical to sequential: ' + ('YES' if same else 'NO'))
        print('    stages (sequential, ms): ' + ' | '.join(f'{k} {v["mean_ms"]:.1f}' for k, v in st.items()) +
              f' | theoretical ceiling max(pre, infer+post+tier2) = {ideal:.1f} ms/frame')
        print('    On the board the network runs on the PL so the CPU is idle during infer: the benefit of overlapping depends on the IP infer time (not measured). The per-frame latency grows by about one frame.')

    print(f'\n=== 8) pre + post + tier2 (mean ms, backend {cb}; target <= {a.target_ms:g} ms; CPU running this, the A53 is slower)')
    pres = {rv: mean(RZ[rv]['pre'] if rv in RZ else pre_ms) for rv in [ref_rz] + list(alt)}
    print(f'    {"mode":8s} ' + ' '.join(f'pre={rv} ({pres[rv]:.1f})'.rjust(30) for rv in pres))
    out['target'] = dict(target_ms=a.target_ms, rows={})
    for md in modes:
        S = MS[cb][md]
        pt = (mean(S['post']) or 0) + (mean(S['t2']) or 0)
        out['target']['rows'][md] = {rv: pres[rv] + pt for rv in pres}
        print(f'    {md:8s} ' + ' '.join((f'{pres[rv] + pt:.1f} ms ' + ('PASS' if pres[rv] + pt <= a.target_ms else 'not yet')).rjust(30) for rv in pres))

    out['pass'] = bool(all_ok and full)
    os.makedirs(os.path.join(R, a.out), exist_ok=True)
    with open(os.path.join(R, a.out, 'runtime_eval_summary.json'), 'w', encoding='utf-8') as f:
        json.dump(out, f, indent=1, ensure_ascii=False)
    print('\nRESULT:', 'PASS' if out['pass'] else ('FAIL' if full else f'inconclusive (only {n}/{len(te)} images)'),
          '| written', os.path.join(a.out, 'runtime_eval_summary.json'))
    print('Note: "lane-center deviation on the row nearest the vehicle" = |predicted ego-lane center - center computed on the labels| on the sample row nearest the vehicle (row_bottom_frac),\n'
          '  measured in pixels of the 1280-wide frame, only on images where both sides have a valid center. The runtime\'s own definition, it may differ from how the earlier 16% figure was computed.')
    sys.exit(0 if out['pass'] or not full else 1)


if __name__ == '__main__':
    main()
