"""INT8 packaging for the FPGA. Run AFTER int8_sim.py (same --run or --weights, --arch, --w, --h and --out).
Usage:  python repo/int8_pack.py --run runs/NAME --out handoff_s3b [--method pct] [--zip handoff_s3b_v1]
       python repo/int8_pack.py --weights models_final/X_weights.pt --arch fsnet_m_p1s5 --w 640 --h 320 --out handoff_s3b_hd640
Needs repo/int8_ref.py (the NumPy reference): it is copied into the pack and then test-run.
For sizes other than 320x160: the calibration and test images are taken from data/v2/hd_calib_{w}x{h}/ and hd_test_{w}x{h}/ (built by repo/make_hd_calib.py)."""
import os, sys, json, shutil, hashlib, argparse, subprocess
import numpy as np, pandas as pd
import int8_sim as sim
from int8_sim import Net, calibrate, build, forward, ort

N_GOLD = 6


def sha(p):
    return hashlib.sha256(open(p, 'rb').read()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', default=None)
    ap.add_argument('--weights', default=None, help='instead of --run: a split-out state_dict (models_final/*_weights.pt); must match the int8_sim.py run')
    ap.add_argument('--arch', default='fsnet_m')
    ap.add_argument('--w', type=int, default=320)
    ap.add_argument('--h', type=int, default=160)
    ap.add_argument('--out', default='handoff_s3b')
    ap.add_argument('--method', default='pct')
    ap.add_argument('--calib', default=None, help='default by size (see int8_sim.default_dirs)')
    ap.add_argument('--test', default=None, help='default by size (see int8_sim.default_dirs)')
    ap.add_argument('--zip', default=None)
    a = ap.parse_args()
    if bool(a.run) == bool(a.weights):
        raise SystemExit('exactly one of --run and --weights is required')
    w, h = a.w, a.h
    src = a.run or a.weights
    a.calib = a.calib or sim.default_dirs(w, h)[0]
    a.test = a.test or sim.default_dirs(w, h)[1]
    here = os.path.dirname(os.path.abspath(__file__))
    os.chdir(sim.ROOT)
    out = a.out
    info = json.load(open(f'{out}/export_info.json'))
    sm = json.load(open(f'{out}/int8_sim_summary.json'))
    assert info['run'] == src, f'{out} was created from {info["run"]}, not {src}: run int8_sim.py first'
    assert info['arch'] == a.arch, f'{out} was created with --arch {info["arch"]}, not {a.arch}'
    assert (info.get('w', 320), info.get('h', 160)) == (w, h), f'{out} was created at size {info.get("w", 320)}x{info.get("h", 160)}, not {w}x{h}'
    path = f'{out}/{info["arch"]}_c4_{w}x{h}.onnx'
    net = Net(path)
    S, L = build(net, calibrate(net, a.calib, hw=(h, w)), a.method)
    sess = ort.InferenceSession(path, providers=['CPUExecutionProvider'])
    qshape = [int(v) for v in sess.run(None, {'image': np.zeros((1, 3, h, w), np.float32)})[0].shape]   # (1, 4, hq, wq): measured from the ONNX
    assert qshape == [1, 4] + list(info.get('logit_hw', qshape[2:])), (qshape, info.get('logit_hw'))

    ops, arrs, ci = [], {}, 0
    for n in net.nodes:
        o = n.output[0]
        if n.op_type == 'Conv':
            l = L[o]
            arrs[f'W{ci}'] = l['Wq'].astype(np.int8); arrs[f'B{ci}'] = l['Bq'].astype(np.int32)
            arrs[f'M0_{ci}'] = l['M0'].astype(np.int64); arrs[f'SH{ci}'] = l['sh'].astype(np.int16)
            ops.append({'op': 'conv', 'in': n.input[0], 'out': l['out'], 'k': int(l['k']), 'relu': bool(l['relu']), 'idx': ci,
                        'cin': int(l['cin']), 'cout': int(l['cout']), 's_in': float(l['s_x']), 's_out': float(l['s_y'])})
            ci += 1
        elif n.op_type == 'MaxPool':
            ops.append({'op': 'maxpool', 'in': n.input[0], 'out': o})
        elif n.op_type == 'Resize':
            ops.append({'op': 'resize', 'in': n.input[0], 'out': o})
        elif n.op_type == 'Concat':
            ops.append({'op': 'concat', 'ins': list(n.input), 'out': o})
    meta = dict(
        model=f'{info["arch"]} 4 classes, {info["run"]}, epoch {info["epoch"]} (FP32), {info["gmac"]} GMAC' + ('' if (w, h) == (320, 160) else f', input size {w}x{h}'),
        calibration=f'{a.method} on the images in {a.calib}',
        input=dict(name='image', scale=float(S('image')), shape=[1, 3, h, w], dtype='int8',
                   quantize='q = clip(floor(x/scale + 0.5), -127, 127), x = (RGB - mean) / std (see preprocess_spec.json)'),
        output=dict(name='logits_quarter', scale=float(S('logits_quarter')), shape=qshape, dtype='int8',
                    classes=sim.CLASSES, dequantize='logit = q * scale'),
        ops=ops,
        assumptions=['symmetric activations, zero-point 0; after ReLU they lie in [0, 127]', 'symmetric per-channel weights in [-127, 127]',
                     'INT32 bias, scale s_in * s_w[channel]',
                     'requantization: y = (acc * M0 + 2^(shift-1)) >> shift, M0 in [2^30, 2^31], clamped to [0,127] (after ReLU) or [-127,127]',
                     'accumulator wide enough (simulated with 64-bit integers)',
                     'MaxPool, nearest x2 Resize and Concat run directly on integers; the tensors involved share one scale',
                     'Y6 details NOT yet confirmed with TV2'])
    np.savez_compressed(f'{out}/int8_model.npz', **arrs)
    json.dump(meta, open(f'{out}/int8_meta.json', 'w'), indent=1, ensure_ascii=False)
    if (w, h) == (320, 160):
        shutil.copy('handoff_s3a_v2/preprocess_spec.json', f'{out}/preprocess_spec.json')
    else:     # same preprocessing, only the resize size changes; describes the 4-class output
        spec = json.load(open('handoff_s3a_v2/preprocess_spec.json'))
        spec['resize'].update(size_wh=[w, h], scale_x=1280 / w, scale_y=600 / h)
        spec['onnx_output'] = dict(name='logits_quarter', shape=qshape, classes={str(i): c for i, c in enumerate(sim.CLASSES)})
        spec['postprocess_reference'] = f'bilinear upsample align_corners=False to {h}x{w} (h x w), then argmax; IoU reported on the 320x160 grid after nearest downscaling (iou_320)'
        spec['checkpoint'] = f'{src} (epoch {info["epoch"]})'
        json.dump(spec, open(f'{out}/preprocess_spec.json', 'w'), indent=1, ensure_ascii=False)
    print(ci, 'conv layers |', len(ops), 'steps | input scale', meta['input']['scale'], '| output scale', meta['output']['scale'], flush=True)

    g, lgq, fp = {}, [], []
    for k in range(100):
        x = sim.preprocess(f'{a.test}/test_{k:03d}.png')
        T = forward(net, S, L, x)
        lgq.append(T['logits_quarter'][0].astype(np.int8))
        fp.append(sess.run(None, {'image': np.ascontiguousarray(x)})[0][0])
        if k < N_GOLD:
            g[f'x{k}'] = T['image'].astype(np.int8)
            for op in ops:
                if op['op'] == 'conv':
                    g[f'y{k}_{op["idx"]}'] = T[op['out']].astype(np.int8)
    np.save(f'{out}/test_int8_logits_quarter.npy', np.stack(lgq))
    np.save(f'{out}/test_fp32_logits_quarter.npy', np.stack(fp).astype(np.float32))
    np.savez_compressed(f'{out}/golden_int8.npz', **g)
    shutil.copy(os.path.join(here, 'int8_ref.py'), f'{out}/int8_ref.py')
    r = subprocess.run([sys.executable, 'int8_ref.py'], cwd=out, capture_output=True, text=True, env={**os.environ, 'PYTHONDONTWRITEBYTECODE': '1'})
    print(r.stdout, r.stderr[-1500:])

    nm = sim.CLASSES
    rows = '\n'.join(f'| {k} | ' + ' | '.join(f'{v:.4f}' for v in sm[k]['iou']) + f' | {sm[k]["road"]:.4f} |' for k in ['fp32', 'max', 'pct'])
    lt = pd.read_csv(f'{out}/layer_table.csv')
    t_max = max(int((lt.cout * lt.hout * lt.wout).max()), 3 * h * w)          # largest tensor (INT8, bytes)
    lb_max = int(lt.lb.max())
    kmax = lt.loc[(lt.cin * lt.k * lt.k).idxmax()]
    bound = int(np.ceil(np.log2(int(kmax.cin) * int(kmax.k) ** 2 * 127 * 127 + 1))) + 1   # upper bound on signed bits, bias not counted
    hd = (w, h) != (320, 160)
    agree = sm[a.method]['agree']; agree3 = sm[a.method].get('agree_320', agree)
    agree_txt = f', {agree3:.4f} on the 320x160 grid (after nearest downscaling)' if hd else ''
    ctx = (f'- Input size {w}x{h}: the IoU in the table is the IoU on the 320x160 grid (INT8 logits, bilinear up to {w}x{h}, argmax, nearest downscale), computed like `iou_320` in train_v3.py.\n' if hd else '')
    extra = (f'7. Does the IP accept a {w}x{h} input (E3)? Does the largest tensor, {t_max / 2**20:.2f} MiB (INT8), fit on chip, or does it go through DDR? Largest line buffer: {lb_max} bytes.\n'
             f'8. The pack uses crop (0, 0, 1280, 600) then resize to {w}x{h}; Y2 once asked for the full HD frame. If the IP must take the full frame, the AI side has to retrain.\n') if hd else ''
    readme = f"""# S3b hand-off pack (trial build): {info['arch']} 4 classes, INT8, AI -> FPGA

**Status: a trial build for hardware checking, NOT yet the final model.** The INT8 simulation relies on the default assumptions for Y6 (see `int8_meta.json`, the `assumptions` entry),
not yet confirmed in detail with the FPGA. The integer reference will be adjusted once there are answers.

## Contents
- `{info['arch']}_c4_{w}x{h}.onnx`, `layer_table.csv`: the FP32 model (BN folded) and the layer table ({info['gmac']} GMAC; {ci} conv, last layer cout=4). Source: `{info['run']}`, epoch {info['epoch']}.
- `int8_model.npz`, `int8_meta.json`: per-channel INT8 weights, INT32 bias, M0, shift, scales; the step-by-step program.
- `golden_int8.npz`, `test_int8_logits_quarter.npy`: integer reference values ({N_GOLD} images covering all classes; final logits of 100 test images, using the images in `{a.test}`).
- `int8_ref.py`: NumPy-only reference (reads the size from `int8_meta.json`). Run `python int8_ref.py`, expected result: `RESULT: PASS`.
- `int8_layers_{a.method}.csv`: scale, M0, shift and the accumulator bits needed for each layer (over the 408 test images).
- Preprocessing: `preprocess_spec.json`. Calibration images: `{a.calib}` (not in the pack).

## Accuracy (408 labeled test images, one model, calibration {a.method})
| | {' | '.join(nm)} | road IoU |
|---|---|---|---|---|---|
{rows}

{ctx}- INT8 pixel agreement with FP32 ({a.method}): {agree:.4f} on the {w}x{h} grid{agree_txt}.

## Input and output scales
- Input: `q = clip(floor(x/{meta['input']['scale']:.6g} + 0.5), -127, 127)`, x is the mean/std-normalized image; shape 1x3x{h}x{w}.
- Output: INT8 logits (1x4x{qshape[2]}x{qshape[3]}), `logit = q * {meta['output']['scale']:.6g}`. The A53 multiplies by this scale, then upsamples bilinearly to {w}x{h} (width x height) and picks the class.

## Questions for the FPGA (Y6 details)
1. Does the activation have a zero-point, signed or unsigned after ReLU, clamped to [0, 127] or [0, 255]?
2. How many accumulator bits, and what happens on overflow? (On real data {sm[a.method]['max_acc_bits']} signed bits are needed; the hand-computed upper bound for the layer with {int(kmax.cin)} input channels is {bound} signed bits, bias not counted.)
3. How many bits for the bias, and on which scale? How many bits for M0, what range for the shift, what exact half-up rounding formula?
4. How is the Concat scale matched? Do MaxPool and Resize run on integers without changing the scale?
5. Does the IP pad the last layer's channels (cout=4) and the first layer's (cin=3) up to a multiple of 16?
6. Is the IP output INT8 or INT32 before the final requantization step?
{extra}"""
    open(f'{out}/README.md', 'w', encoding='utf-8').write(readme)
    shutil.rmtree(f'{out}/__pycache__', ignore_errors=True)
    man = {}
    for d, _, fs in os.walk(out):
        for f in sorted(fs):
            if f != 'MANIFEST.json':
                p = os.path.join(d, f)
                man[os.path.relpath(p, out)] = {'bytes': os.path.getsize(p), 'sha256': sha(p)}
    json.dump(man, open(f'{out}/MANIFEST.json', 'w'), indent=1)
    zp = shutil.make_archive(a.zip or out + '_v1', 'zip', out)
    print(len(man), 'files | zip', zp, round(os.path.getsize(zp) / 1e6, 1), 'MB')


if __name__ == '__main__':
    main()