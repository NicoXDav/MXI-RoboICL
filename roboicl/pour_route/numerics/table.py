"""Calibrated horizontal-plane matching with an episode-scoped result cache.

Each height is projected explicitly in homogeneous coordinates. Full-frame
window masks replace the historical per-pixel height-interval/cropped warp.
Sweep grids, NCC thresholds and consensus rules preserve the R contract.
"""
from contextlib import contextmanager
import time
import cv2
import numpy as np

SOURCE = 'rgb plane sweep (head/wrist pairs)'
CAMERAS = {'cam_head': 'head', 'cam_left_wrist': 'wrist_l', 'cam_right_wrist': 'wrist_r'}
PAIRS = [('head', 'wrist_l'), ('head', 'wrist_r'), ('wrist_l', 'wrist_r')]


def views_from_observation(observation):
    result = {}
    for source, name in CAMERAS.items():
        data = (observation.get('png') or {}).get(source)
        camera = (observation.get('cameras') or {}).get(source)
        if data is None or camera is None:
            continue
        image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_GRAYSCALE)
        k = np.asarray(camera.get('intrinsics'), dtype=float)
        t = np.asarray(camera.get('extrinsics_world'), dtype=float)
        if image is None or image.ndim != 2 or min(image.shape) < 32:
            continue
        if k.shape != (3, 3) or t.shape != (4, 4) or not np.isfinite(k).all() or not np.isfinite(t).all():
            continue
        if min(k[0, 0], k[1, 1]) <= 0 or abs(np.linalg.det(t[:3, :3])-1.) > .01:
            continue
        result[name] = dict(img=image.astype('float32'), K=k, T=t)
    return result


class PlanePair:
    """Precompute affine world rays; evaluate a masked NCC image at each z."""
    def __init__(self, reference, source):
        self.reference = reference['img']
        self.source = source['img']
        k, transform = reference['K'], reference['T']
        row, col = np.indices(self.reference.shape, dtype=float)
        local = np.stack(((col-k[0, 2])/k[0, 0], (row-k[1, 2])/k[1, 1], np.ones_like(row)), axis=-1)
        direction = local @ transform[:3, :3].T
        self.down = direction[..., 2] < -.001
        dz = np.where(self.down, direction[..., 2], -1.)
        self.slope = direction[..., :2]/dz[..., None]
        self.intercept = transform[:2, 3]-transform[2, 3]*self.slope
        self.camera_height = float(transform[2, 3])
        base = np.concatenate((self.intercept, np.zeros_like(row)[..., None]), axis=-1)
        delta = np.concatenate((self.slope, np.ones_like(row)[..., None]), axis=-1)
        rotation, origin = source['T'][:3, :3], source['T'][:3, 3]
        self.source_base = (base-origin) @ rotation
        self.source_delta = delta @ rotation
        self.pixel_base = (self.source_base @ source['K'].T).astype('float32')
        self.pixel_delta = (self.source_delta @ source['K'].T).astype('float32')
        self.mean = cv2.blur(self.reference, (9, 9))
        self.variance = cv2.blur(self.reference**2, (9, 9))-self.mean**2

    def score(self, height):
        if height >= self.camera_height:
            return float('nan'), 0
        z = np.float32(height)
        xy = self.intercept+z*self.slope
        depth = self.source_base[..., 2]+z*self.source_delta[..., 2]
        p = self.pixel_base+z*self.pixel_delta
        with np.errstate(divide='ignore', invalid='ignore'):
            uv = p[..., :2]/p[..., 2, None]
        h, w = self.source.shape
        valid = self.down & (xy[..., 0]>-.75) & (xy[..., 0]<.75) & (xy[..., 1]>-.75) & (xy[..., 1]<.60)
        valid &= (depth>.05) & (uv[..., 0]>0) & (uv[..., 0]<w-1) & (uv[..., 1]>0) & (uv[..., 1]<h-1)
        window = cv2.erode(valid.astype('uint8'), np.ones((9, 9), np.uint8)).astype(bool)
        mask = window & (self.variance>4.)
        if np.count_nonzero(mask)<3000:
            return float('nan'), 0
        uv = np.where(valid[..., None], uv, 0).astype('float32')
        warped = cv2.remap(self.source, uv[..., 0], uv[..., 1], cv2.INTER_LINEAR)
        mean = cv2.blur(warped, (9, 9))
        variance = cv2.blur(warped**2, (9, 9))-mean**2
        mask &= variance>4.
        count = int(np.count_nonzero(mask))
        if count<3000:
            return float('nan'), count
        covariance = cv2.blur(self.reference*warped, (9, 9))-self.mean*mean
        ncc = covariance[mask]/np.sqrt(np.maximum(self.variance[mask]*variance[mask], 1e-6))
        return float(np.mean(ncc, dtype=np.float64)), count


def sweep_pair(reference, source):
    matcher = PlanePair(reference, source)
    grid = np.arange(.50, 1.05, .004)
    coarse = np.array([matcher.score(z)[0] for z in grid])
    if not np.isfinite(coarse).any():
        return None
    peak = grid[np.nanargmax(coarse)]
    fine_grid = np.arange(peak-.006, peak+.006, .0005)
    values = np.array([matcher.score(z) for z in fine_grid])
    if not np.isfinite(values[:, 0]).any():
        return None
    i = int(np.nanargmax(values[:, 0])); height = float(fine_grid[i])
    if 0<i<len(fine_grid)-1:
        left, middle, right = values[i-1:i+2, 0]
        curvature = left-2*middle+right
        if np.isfinite([left,middle,right]).all() and curvature<0:
            height += .00025*(left-right)/curvature
    baseline = float(np.nanmedian(coarse)); maximum = float(values[i, 0])
    return dict(z=height, peak=maximum, base=baseline, contrast=maximum-baseline, px=int(values[i, 1]))


def consensus(pairs):
    eligible = [name for name,p in pairs.items() if p is not None and p['contrast']>.08 and p['px']>5000]
    if not eligible:
        return None, []
    groups = [[name for name in eligible if abs(pairs[name]['z']-pairs[anchor]['z'])<=.004] for anchor in eligible]
    winner = max(groups, key=lambda group:(len(group),sum(pairs[name]['contrast'] for name in group)))
    if len(winner)>1:
        return float(np.median([pairs[name]['z'] for name in winner])), winner
    sharpest = max(eligible, key=lambda name:pairs[name]['contrast'])
    return (float(pairs[sharpest]['z']), [sharpest]) if pairs[sharpest]['contrast']>.30 else (None, [])


@contextmanager
def single_thread():
    previous = cv2.getNumThreads()
    cv2.setNumThreads(1)
    try:
        yield
    finally:
        cv2.setNumThreads(previous)


def measure_views(views):
    start = time.thread_time()
    with single_thread():
        pairs = {f'{a}<-{b}':sweep_pair(views[a], views[b]) for a,b in PAIRS if a in views and b in views}
    height, used = consensus(pairs)
    result = dict(table_z=None if height is None else round(height,4),
                  conf=round(min(1.,sum(pairs[n]['contrast'] for n in used)/1.5),2), n_agree=len(used),
                  pairs={name:dict(z=None if value is None else round(value['z'],4),
                                   contrast=None if value is None else round(value['contrast'],3),used=name in used)
                         for name,value in pairs.items()}, source=SOURCE,cpu_s=round(time.thread_time()-start,2))
    if height is None:
        result['reason'] = ('fewer than two camera images' if len(views)<2 else
                            'no two camera pairs agree within 4 mm and no single pair has a sharp peak (too little table texture in view)')
    return result


def table_plane(api, refresh=False):
    arms = getattr(api,'arms',{})
    owner = next(iter(arms.values()),None)
    saved = getattr(owner,'table_plane_cache',None)
    try:
        poses = tuple(np.round(np.asarray(arm.tcp(),float),3).tobytes() for arm in arms.values()) if arms else None
    except Exception:
        poses = None
    if saved is not None and not refresh:
        if saved['receipt']['table_z'] is not None or (poses is not None and poses==saved['poses']):
            return dict(saved['receipt'],cached=True)
    measured = dict(measure_views(views_from_observation(api.observe())),cached=False)
    if measured['table_z'] is None and saved is not None and saved['receipt']['table_z'] is not None:
        return dict(saved['receipt'],cached=True,note='the new measurement from the current images was inconclusive; the earlier value is kept')
    if owner is not None:
        try:
            owner.table_plane_cache = dict(receipt=dict(measured),poses=poses)
        except (AttributeError,TypeError):
            pass
    return measured


def measure_table_z(api, refresh=False):
    return table_plane(api,refresh)['table_z']


def run(api,command,args):
    try:
        return table_plane(api,bool(args.get('refresh') or 0)),0
    except Exception as error:
        return dict(table_z=None,conf=0.,n_agree=0,source=SOURCE,
                    reason=f'measurement failed: {type(error).__name__}: {error}'),2
