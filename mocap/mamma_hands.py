"""Fingers for MAMMA: HaMeR on every camera, fused into one hand pose.

MAMMA fits the fingers from surface landmarks and tends to leave them half
curled. HaMeR reads each hand from its own image crop instead. One pass per
camera runs in the existing ExMR runtime; the cameras are then averaged, the
sharper and better visible views counting more. Body, wrists and trajectory
stay MAMMA's own. Inference is kept beside MAMMA's, which it never changes.
"""
from pathlib import Path
import json
import os
import subprocess
import uuid
import zipfile
import numpy as np
from .paths import ROOT

VERSION = 1
DEFAULT_ENABLED = True
LABEL = 'HaMeR Finger Refinement'
HELP = ('Read the fingers with HaMeR in every camera and combine the views, the sharper ones counting more. '
        'Keeps MAMMA body, wrists and trajectory. Slower and uses additional VRAM. '
        'Needs the HaMeR models also used by ExMR and FlowHMR; without them MAMMA keeps its own fingers. '
        'Applies on Reconstruct 3D.')
MARKER = '@@MAMMA_HAND@@'
SIDES = ('left_hand', 'right_hand')
FINGERS = (slice(75, 120), slice(120, 165))
BOX_SCALE = 1.5  # Landmarks end at the skin; HaMeR expects the looser box of a hand detector.
SMOOTHING = 2.  # Frames, Gaussian sigma.
OWN_WEIGHT = .02  # MAMMA's own fingers against one ordinary view; they take over where no camera sees the hand.


def enabled(options):
    value = options.get('hamer', DEFAULT_ENABLED)
    if type(value) is not bool:
        raise ValueError('Invalid MAMMA HaMeR setting; expected on or off.')
    return value


def missing():
    from .flow_hamer import MODEL_KEYS
    from .models import BY_KEY, ready
    return [BY_KEY[key].name for key in MODEL_KEYS if not ready(BY_KEY[key])]


def visibility_weight(visibility):
    """MAMMA's own soft limit between an occluded and a visible view."""
    value = np.clip((np.asarray(visibility, np.float64)-.03)/.12, 0, 1)
    return value*value*(3-2*value)


def hand_boxes(landmarks, visibility, parts, scale):
    """Square boxes (n, person, side, 4) in source pixels and each hand's visibility weight."""
    boxes, weights = [], []
    for side in SIDES:
        points = np.asarray(landmarks[:, :, parts[side], :2], np.float64)*scale
        low, high = points.min(2), points.max(2)
        half = (high-low).max(-1, keepdims=True)/2*BOX_SCALE
        middle = (low+high)/2
        boxes.append(np.concatenate([middle-half, middle+half], -1))
        weights.append(visibility_weight(np.asarray(visibility[:, :, parts[side]]).mean(2)))
    return np.stack(boxes, 2), np.stack(weights, 2)


def usable(boxes, size):
    """Boxes with enough picture in them to be worth reading."""
    with np.errstate(invalid='ignore'):
        extent = boxes[..., 2:]-boxes[..., :2]
        inside = np.maximum(0, np.minimum(boxes[..., 2:], size)-np.maximum(boxes[..., :2], 0))
        return (np.isfinite(boxes).all(-1) & (extent.min(-1) > 2) & (inside.min(-1) >= 4)
                & (inside.prod(-1) >= .1*np.maximum(extent.prod(-1), 1)))


def fuse(rotations, weights, own):
    """Average (camera, n, side, 15, 3, 3) rotations over cameras and nearby frames.

    own is MAMMA's (n, side, 15, 3, 3) pose. Returns the fused pose and the share
    of it that came from the cameras, per frame and side.
    """
    from scipy.ndimage import gaussian_filter1d
    weights = np.asarray(weights, np.float64).copy()
    for side in range(weights.shape[2]):
        seen = weights[:, :, side][weights[:, :, side] > 0]
        if len(seen):
            weights[:, :, side] /= np.median(seen)
    def smooth(values):
        return gaussian_filter1d(values, SMOOTHING, axis=0, mode='constant', truncate=3.)
    total = smooth(weights.sum(0))
    mean = smooth(np.einsum('cns,cnsjxy->nsjxy', weights, rotations))+OWN_WEIGHT*own
    u, _, v = np.linalg.svd(mean)
    sign = np.ones(u.shape[:-1])
    sign[..., 2] = np.linalg.det(u@v)
    return (u*sign[..., None, :])@v, total/(total+OWN_WEIGHT)


def refine_pose(pose, hand_means, rotations, weights):
    """Replace the fingers of one person's raw SMPL-X (n, 165) pose.

    SMPL-X stores fingers relative to its mean hand; HaMeR's rotations are absolute.
    """
    from scipy.spatial.transform import Rotation
    n = len(pose)
    own = np.stack([Rotation.from_rotvec((pose[:, part]+mean).reshape(-1, 3)).as_matrix().reshape(n, 15, 3, 3)
                    for part, mean in zip(FINGERS, hand_means)], 1)
    fused, share = fuse(rotations, weights, own)
    result = np.array(pose, copy=True)
    for side, (part, mean) in enumerate(zip(FINGERS, hand_means)):
        seen = share[:, side] > 1e-3
        turned = Rotation.from_matrix(fused[:, side].reshape(-1, 3, 3)).as_rotvec().reshape(n, 45)-mean
        result[seen, part] = turned[seen]
    return result, share


def load_hands(path, cameras, n):
    with np.load(path, allow_pickle=False) as archive:
        rotations, weights = archive['rotations'].astype(np.float64), archive['weights'].astype(np.float64)
    people = rotations.shape[2] if rotations.ndim == 7 else 0
    if rotations.shape != (cameras, n, people, 2, 15, 3, 3) or weights.shape != (cameras, n, people, 2):
        raise ValueError('Invalid MAMMA finger cache.')
    if not np.isfinite(rotations).all() or not np.isfinite(weights).all() or (weights < 0).any():
        raise ValueError('Invalid MAMMA finger cache.')
    if np.abs(rotations.swapaxes(-1, -2)@rotations-np.eye(3)).max() > 2e-4 or np.linalg.det(rotations).min() < .999:
        raise ValueError('Invalid MAMMA finger rotations.')
    return rotations, weights


def camera_sources(job, entries):
    """Read hands from the original video where MAMMA's own copy was scaled down."""
    by_id = {entry['id']: entry for entry in job['inputs']}
    sources = []
    for entry in entries:
        original = by_id[entry['id']]
        source = dict(id=entry['id'], path=entry['path'], size=entry['size'], scale=[1., 1.], filter='')
        # Interpolated clips exist only as MAMMA's prepared copy.
        if not job.get('interpolation') and entry['original_size'][0] > entry['size'][0]:
            start = job['start']+job['clock_start']-original['metadata']['seek_offset']
            # The same sampling as mamma_pipeline.prepare, without its scaling.
            source.update(path=original['path'], size=entry['original_size'],
                          scale=[a/b for a, b in zip(entry['original_size'], entry['size'])],
                          filter=f'setpts=PTS-STARTPTS-{start:.9f}/TB,fps=30:start_time=0:eof_action=pass')
        sources.append(source)
    return sources


def identity_for(work, sources, n):
    from .flow_hamer import source_identity
    from .resource_cache import code_hash
    from .result_artifacts import file_stat
    files = [work/'model-data/smplx_512_body_parts.npz']
    files += [work/'landmarks/motion'/(source['id']+'.npz') for source in sources]
    return dict(version=VERSION, frames=n, cameras=sources, hamer=source_identity(),
                code={name: code_hash(ROOT/'mocap'/name) for name in ('mamma_hands.py', 'mamma_hands_entry.py')},
                inputs=[file_stat(path) for path in files+[source['path'] for source in sources]])


def prepare(job, work, entries, emit):
    """Return the verified hand cache, running HaMeR once when it is missing or stale."""
    from .result_artifacts import file_stat
    from .storage import atomic_json
    work = Path(work)
    n = job['frames']
    sources = camera_sources(job, entries)
    identity = identity_for(work, sources, n)
    folder = work/'hands'
    payload, receipt, request = folder/'hands.npz', folder/'receipt.json', folder/'request.json'
    try:
        value = json.loads(receipt.read_text(encoding='utf-8'))
        if value['identity'] == identity and value['output'] == file_stat(payload):
            load_hands(payload, len(sources), n)
            emit('info', message='MAMMA HaMeR: verified hand cache reused.')
            return payload
    except (OSError, ValueError, KeyError, TypeError, EOFError, zipfile.BadZipFile):
        pass
    folder.mkdir(exist_ok=True)
    atomic_json(request, dict(work=str(work), frames=n, cameras=sources))
    run_child(request, emit)
    load_hands(payload, len(sources), n)
    if identity_for(work, sources, n) != identity:
        raise RuntimeError('MAMMA inputs changed while reading the hands. Reconstruct 3D again.')
    atomic_json(receipt, dict(identity=identity, output=file_stat(payload)))
    return payload


def run_child(request, emit):
    from collections import deque
    python = ROOT/'runtime_exmr/python.exe'
    if not python.is_file():
        python = ROOT/'.venv-exmr/Scripts/python.exe'
    if not python.is_file():
        raise RuntimeError('HaMeR needs the base ExMR runtime. Run install.cmd to repair it.')
    emit('info', message='MAMMA HaMeR: read the fingers in every camera. Body, wrists and trajectory are retained.')
    command = [str(python), '-I', '-X', 'utf8', str(ROOT/'mocap/mamma_hands_entry.py'), str(request)]
    tail = deque(maxlen=20)
    with subprocess.Popen(command, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                          encoding='utf-8', errors='replace',
                          creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0)) as child:
        try:
            for line in child.stdout:
                if line.startswith(MARKER):
                    event = json.loads(line[len(MARKER):])
                    emit(event.pop('type'), **event)
                else:
                    tail.append(line[-1000:])
            if child.wait():
                raise RuntimeError('MAMMA HaMeR failed. Turn off HaMeR Finger Refinement to keep the '
                                   'fingers of MAMMA.\n'+''.join(tail)[-4000:])
        except BaseException:
            child.kill()
            child.wait()
            raise


def frames_of(source, n):
    """Decode exactly n BGR frames."""
    if not source['filter']:
        import cv2
        capture = cv2.VideoCapture(source['path'])
        try:
            for index in range(n):
                ok, image = capture.read()
                if not ok:
                    raise ValueError(f"Cannot decode frame {index+1} of camera {source['id']}.")
                yield image
        finally:
            capture.release()
        return
    from .video import executable
    width, height = source['size']
    command = [executable('ffmpeg'), '-v', 'error', '-i', source['path'], '-map', '0:v:0', '-an', '-vf', source['filter'],
               '-frames:v', str(n), '-fps_mode', 'cfr', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-']
    with subprocess.Popen(command, stdout=subprocess.PIPE, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0)) as child:
        try:
            for index in range(n):
                data = child.stdout.read(width*height*3)
                if len(data) != width*height*3:
                    raise ValueError(f"Cannot decode frame {index+1} of camera {source['id']}.")
                yield np.frombuffer(data, np.uint8).reshape(height, width, 3)
        finally:
            child.kill()


def sharpness(gray, box):
    """Edge strength of a hand crop against its contrast; motion blur lowers it."""
    import cv2
    middle, half = (box[:2]+box[2:])/2, (box[2:]-box[:2]).max()/2*1.1
    patch = cv2.getRectSubPix(gray, (max(2, int(2*half)),)*2, tuple(map(float, middle)))
    patch = cv2.resize(patch, (96, 96), interpolation=cv2.INTER_AREA).astype(np.float64)
    return np.sqrt(cv2.Laplacian(patch, cv2.CV_64F).var())/(patch.std()+5)


def run(request, emit):
    """Called only by the separate pinned ExMR runtime."""
    import cv2
    import gc
    import psutil
    import time
    import torch
    from scipy.spatial.transform import Rotation
    from .batch_prefetch import batch_source
    from .compute_policy import configure_worker_cpu
    from .exmr_backend import activate, prepare_mano
    from .memory_mode import run as memory_run
    from .model_session import set_memory_budget
    started = time.monotonic()
    job = json.loads(Path(request).read_text(encoding='utf-8'))
    work, n, sources = Path(job['work']), job['frames'], job['cameras']
    with np.load(work/'model-data/smplx_512_body_parts.npz', allow_pickle=False) as archive:
        parts = {side: archive[side] for side in SIDES}
    boxes, seen = [], []
    for source in sources:
        with np.load(work/'landmarks/motion'/(source['id']+'.npz'), allow_pickle=False) as archive:
            landmarks, visibility = archive['landmarks'], archive['visibilities']
        if len(landmarks) != n or landmarks.shape[2] != 512 or visibility.shape[:3] != landmarks.shape[:3]:
            raise ValueError('MAMMA landmarks do not match the motion.')
        visibility = visibility.reshape(*visibility.shape[:3], -1).mean(-1)
        box, weight = hand_boxes(landmarks, visibility, parts, np.asarray(source['scale']))
        boxes.append(box)
        seen.append(weight*usable(box, source['size']))
    boxes, seen = np.stack(boxes), np.stack(seen)
    rotations = np.tile(np.eye(3, dtype=np.float32), (*seen.shape, 15, 1, 1))
    weights = np.zeros(seen.shape)
    torch.set_num_threads(configure_worker_cpu('exmr_features'))
    if not torch.cuda.is_available():
        raise RuntimeError('HaMeR requires a compatible NVIDIA GPU')
    set_memory_budget(*torch.cuda.mem_get_info())
    root, assets = activate()
    prepare_mano(root, assets)
    from exmr.preprocessing.hand_features import HamerHandFeatures, _crop_hand, _expand_to_aspect_ratio
    total = n*len(sources)

    def infer(low):
        emit('progress', current=0, total=total, phase='hamer', message='Load HaMeR finger model')
        model = HamerHandFeatures(assets/'hamer', fp16=True, batch_size=4, num_workers=0, low_memory=low)
        batch_size = 1 if low else 8
        try:
            cfg = model.cfg
            mean, std = (255*np.asarray(v)[:, None, None] for v in (cfg.MODEL.IMAGE_MEAN, cfg.MODEL.IMAGE_STD))

            def batches():
                pending = []
                for camera, source in enumerate(sources):
                    for frame, image in enumerate(frames_of(source, n)):
                        hands = np.argwhere(seen[camera, frame] > 0)
                        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(hands) else None
                        for person, side in hands:
                            index = (camera, frame, person, side)
                            box = boxes[index]
                            weights[index] = seen[index]*sharpness(gray, box)**2
                            extent = _expand_to_aspect_ratio(2*(box[2:]-box[:2]), cfg.MODEL.BBOX_SHAPE).max()
                            crop = _crop_hand(image.copy(), *(box[2:]+box[:2])/2, extent, cfg.MODEL.IMAGE_SIZE, flip=side == 0)
                            crop = crop[:, :, ::-1].transpose(2, 0, 1)
                            pending.append((index, ((crop-mean)/std).astype(np.float32)))
                            if len(pending) == batch_size:
                                yield pending
                                pending = []
                if pending:
                    yield pending

            mirror = np.diag([-1., 1., 1.])
            with batch_source(batches(), batch_bytes=batch_size*3*256*256*4) as items, torch.inference_mode():
                for batch in items:
                    image = torch.from_numpy(np.stack([crop for _, crop in batch])).cuda()
                    with torch.autocast('cuda', dtype=torch.float16):
                        features = model.model.backbone(image[:, :, :, 32:-32])
                        params, _, _ = model.model.mano_head(features)
                    hands = params['hand_pose'].float().cpu().numpy()
                    for (index, _), hand in zip(batch, hands):
                        if index[3] == 0:  # HaMeR only knows right hands; the crop was mirrored.
                            hand = mirror@hand@mirror
                        rotations[index] = Rotation.from_matrix(hand).as_matrix()
                    model._tokens = None
                    camera, frame = batch[-1][0][:2]
                    emit('progress', current=int(camera*n+frame+1), total=total, phase='hamer',
                         message=f'HaMeR: read fingers, camera {camera+1}/{len(sources)}')
        finally:
            model.close()
            del model
            gc.collect()
            torch.cuda.empty_cache()

    if (seen > 0).any():
        memory_run('MAMMA HaMeR fingers', infer, 5.5, emit)
    target = work/'hands/hands.npz'
    temporary = target.with_name(target.name+'.'+uuid.uuid4().hex+'.partial')
    try:
        with temporary.open('wb') as file:
            np.savez(file, rotations=rotations, weights=weights)
        os.replace(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)
    emit('progress', current=total, total=total, phase='hamer', message='HaMeR finger pass complete')
    emit('info', message=f'MAMMA HaMeR: {int((seen > 0).sum())} hand views in {time.monotonic()-started:.1f} s; '
         f'peak allocated VRAM {torch.cuda.max_memory_allocated()/2**30:.2f} GiB; '
         f'peak worker RAM {psutil.Process().memory_info().peak_wset/2**30:.2f} GiB.')
