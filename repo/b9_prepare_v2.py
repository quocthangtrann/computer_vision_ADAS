"""B9a: shard by shard, download the images + masks of the same shard, build the cache (default 320x160), save it to Drive (on a rerun, shards already done are skipped).

--w --h: cache size. If different from 320x160 it is written to data/v2/b9_chunks_{w}x{h}/ and needs pilot_drv_y_{w}x{h}.npy to exist
(built by repo/make_hd_pilot.py) so that the pilot images keep their full 4-class labels at the same size.
Writes straight into a local memmap (the whole shard is not gathered in RAM): 1 shard at 640x320 is about 4.5 GB of images + 1.5 GB of labels.
"""
import os, time, glob, shutil, argparse, numpy as np, pandas as pd
from PIL import Image
from multiprocessing import Pool
os.environ['HF_HUB_DISABLE_PROGRESS_BARS'] = '1'
from huggingface_hub import snapshot_download, HfApi
ap = argparse.ArgumentParser(); ap.add_argument('--shards', type=int, default=0, help='0 = all')
ap.add_argument('--w', type=int, default=320); ap.add_argument('--h', type=int, default=160); a = ap.parse_args()
W, H = a.w, a.h; TAG = f'{W}x{H}'
DRV = os.environ.get('CAPSTONE_ROOT', '/content/drive/MyDrive/capstone_ai'); V2 = f'{DRV}/data/v2'
CH = f'{V2}/b9_chunks' if (W, H) == (320, 160) else f'{V2}/b9_chunks_{TAG}'; os.makedirs(CH, exist_ok=True)
REPO = 'dronefreak/BDD100K-Drivable-Area-Segmentation'; TOK = os.environ.get('HF_TOKEN') or None
LR = os.environ.get('B9_LOCAL', '/content')                 # local disk for temporary files
LD, LOC = f'{LR}/b9_lab_dl', f'{LR}/b9_img'
T0 = time.time()
def log(*m): print(f'[{(time.time() - T0) / 60:6.1f} min]', *m, flush=True)
def dl(pat, local):
    for k in range(20):
        try: snapshot_download(REPO, repo_type='dataset', local_dir=local, max_workers=16, token=TOK, allow_patterns=pat); return
        except Exception as ex: log('download error, retrying in 60 s:', repr(ex)[:150]); time.sleep(60)
    raise RuntimeError('download failed')
log('token:', 'yes' if TOK else 'NO', '| cache size', TAG, '->', CH)

man = pd.read_csv(f'{V2}/manifest_v2_in100k.csv')
bad = set(man[man.split_v2.isin(['val', 'test', 'dropped_overlap'])].prefix)
pm = pd.read_csv(f'{V2}/pilot_drv_manifest.csv')
if not os.path.exists(f'{V2}/pilot_drv_y_{TAG}.npy'): raise SystemExit(f'{V2}/pilot_drv_y_{TAG}.npy not found: build it with repo/make_hd_pilot.py --w {W} --h {H}')
PY = np.load(f'{V2}/pilot_drv_y_{TAG}.npy', mmap_mode='r')
assert len(PY) == len(pm), f'pilot_drv_y_{TAG}.npy has {len(PY)} rows, the manifest has {len(pm)}'
full = {r.id: k for k, r in enumerate(pm.itertuples()) if r.split_v2 == 'train'}
shards = sorted({p.split('/')[4] for p in HfApi().list_repo_files(REPO, repo_type='dataset', token=TOK)
                 if p.startswith('data/images_100k/100k/train/shard_')})
if a.shards: shards = shards[:a.shards]
todo = [s for s in shards if not os.path.exists(f'{CH}/{s}_ids.csv')]
log(f'selected {len(shards)} shards, {len(shards) - len(todo)} already on Drive, {len(todo)} to go')

CROP, SZ = (0, 0, 1280, 600), (W, H)
def one(x):
    i, ip, lp = x
    try:
        im = Image.open(ip).convert('RGB'); dm = Image.open(lp)
        if im.size != (1280, 720) or dm.size != (1280, 720): return None
        d = np.asarray(dm.crop(CROP).resize(SZ, Image.NEAREST))
        y = np.full(d.shape, 254, np.uint8); y[d == 1] = 2; y[d == 2] = 3
        if i in full: y = np.asarray(PY[full[i]])
        return i, np.asarray(im.crop(CROP).resize(SZ, Image.BILINEAR)), y
    except Exception: return None

times = []
for n, s in enumerate(todo, 1):
    t0 = time.time(); shutil.rmtree(LOC, ignore_errors=True)
    log(f'shard {n}/{len(todo)} ({s}): downloading images (Terminal: find {LOC} -name "*.jpg" | wc -l)')
    dl([f'data/images_100k/100k/train/{s}/*'], LOC)
    log(f'  downloading masks of the same shard (Terminal: find {LD} -name "*.png" | wc -l)')
    dl([f'data/drivable_maps/labels/train/{s}/*'], LD)
    lab = {os.path.basename(p)[:-16]: p for p in glob.glob(f'{LD}/**/*_drivable_id.png', recursive=True)}
    imgs = [(os.path.basename(p)[:-4], p) for p in glob.glob(f'{LOC}/data/images_100k/100k/train/{s}/*.jpg')]
    miss = sum(i not in lab for i, _ in imgs)
    jobs = [(i, p, lab[i]) for i, p in sorted(imgs) if i in lab and i.split('-')[0] not in bad]
    log(f'  download finished after {(time.time() - t0) / 60:.1f} min | images {len(imgs)}, missing mask {miss}, used {len(jobs)}')
    xf, yf = f'{LR}/{s}_x.npy', f'{LR}/{s}_y.npy'
    X = np.lib.format.open_memmap(xf, 'w+', np.uint8, (len(jobs), H, W, 3))
    Y = np.lib.format.open_memmap(yf, 'w+', np.uint8, (len(jobs), H, W))
    ids, k_ok = [], 0
    with Pool(os.cpu_count()) as pool:
        for k, r in enumerate(pool.imap(one, jobs, chunksize=64), 1):
            if r is not None: ids.append(r[0]); X[k_ok] = r[1]; Y[k_ok] = r[2]; k_ok += 1
            if k % 2000 == 0: log(f'  building cache {k}/{len(jobs)}')
    X.flush(); Y.flush()
    if k_ok < len(jobs):       # some images are broken or have the wrong size: write back only the first k_ok rows
        for f, arr in ((xf, X), (yf, Y)):
            np.save(f + '.trim.npy', arr[:k_ok])
        del X, Y
        for f in (xf, yf): os.replace(f + '.trim.npy', f)
    else:
        del X, Y
    log(f'  copying to Drive ({(os.path.getsize(xf) + os.path.getsize(yf)) / 1e9:.1f} GB)')
    for nm, f in [('x', xf), ('y', yf)]:
        shutil.copyfile(f, f'{CH}/{s}_{nm}.npy.tmp'); os.replace(f'{CH}/{s}_{nm}.npy.tmp', f'{CH}/{s}_{nm}.npy')
        os.remove(f)
    pd.DataFrame(dict(id=ids, full_label=[i in full for i in ids])).to_csv(f'{CH}/{s}_ids.csv', index=False)
    shutil.rmtree(LOC, ignore_errors=True)
    times.append(time.time() - t0)
    log(f'  DONE shard {n}/{len(todo)}: {len(ids)} images, {times[-1] / 60:.1f} min | estimated remaining {(len(todo) - n) * np.mean(times) / 60:.0f} min')
log('ALL DONE:', len(glob.glob(f'{CH}/*_ids.csv')), 'shards on Drive')
