# ============================================================
# DIP library v2: degradation (smoke, blood), restoration (DCP,
# guided filter, CLAHE), quality measures, field-of-view (FOV)
# mask and quality-gated restoration.
# All images: RGB, float32 in [0, 1], shape HxWx3.
# ============================================================
import cv2
import numpy as np

# ---------------- helpers ----------------
def to_float(img_u8):
    return img_u8.astype(np.float32) / 255.0

def to_u8(img_f):
    return (np.clip(img_f, 0, 1) * 255 + 0.5).astype(np.uint8)

def smooth_noise(h, w, rng, scale=0.08, octaves=3):
    """Low-frequency random field in [0,1] (cheap Perlin-like texture)."""
    field = np.zeros((h, w), np.float32)
    amp, total = 1.0, 0.0
    for o in range(octaves):
        s = scale * (2 ** o)
        sh, sw = max(2, int(h * s)), max(2, int(w * s))
        small = rng.random((sh, sw)).astype(np.float32)
        field += amp * cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)
        total += amp
        amp *= 0.5
    field /= total
    field = cv2.GaussianBlur(field, (0, 0), sigmaX=max(h, w) * 0.02)
    field -= field.min()
    return field / (field.max() + 1e-6)

# ---------------- field of view ----------------
def fov_mask(J, thr=0.06):
    """Endoscope view = the bright circular area; the black border outside it is camera housing.
    Returns bool HxW. Computed from the CLEAN frame."""
    m = (J.max(axis=2) > thr).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    if n > 1:
        m = (lab == 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))).astype(np.uint8)
    # fill holes (dark tissue inside the view): background parts that do not touch the image edge
    nb, blab = cv2.connectedComponents((1 - m).astype(np.uint8), connectivity=4)
    edge = set(np.unique(np.concatenate([blab[0], blab[-1], blab[:, 0], blab[:, -1]])))
    holes = [i for i in range(1, nb) if i not in edge]
    if holes:
        m[np.isin(blab, holes)] = 1
    m = cv2.erode(m, np.ones((5, 5), np.uint8))
    return m.astype(bool)

def inside(out, src, fov):
    """Keep `out` inside the view, `src` outside it."""
    if fov is None:
        return out
    return np.where(fov[..., None], out, src).astype(np.float32)

# ---------------- degradation ----------------
# beta controls smoke thickness (v1 values 0.35/0.85/1.55 were much thicker than any real smoke in CholecSeg8k)
SMOKE_BETA = {1: 0.09, 2: 0.26, 3: 0.70}   # calibrated to real CholecSeg8k smoke (Exp 02 C1): L1 = typical real haze, L2 = strongest real smoke in the dataset, L3 = heavy smoke
BLOOD_COVER = {1: 0.10, 2: 0.25, 3: 0.45}   # fraction of tool area covered
BLOOD_ALPHA = {1: 0.60, 2: 0.75, 3: 0.90}

def airlight(rng):
    """Whitish smoke colour with a small random tint."""
    base = np.array([0.88, 0.88, 0.90], np.float32)
    return np.clip(base + rng.normal(0, 0.02, 3).astype(np.float32), 0.75, 1.0)

def scatter(J, t, A):
    """Atmospheric scattering model: I = J*t + A*(1-t)."""
    t3 = t[..., None]
    return J * t3 + A[None, None, :] * (1 - t3)

def ambient_smoke(J, level, rng):
    """Smoke spread over the whole view (low-frequency density)."""
    h, w = J.shape[:2]
    D = smooth_noise(h, w, rng)
    t = np.exp(-SMOKE_BETA[level] * (0.6 + 0.8 * D)).astype(np.float32)
    return scatter(J, t, airlight(rng)), t

def tool_tip(tool_mask):
    """Tool pixel farthest from the image border (approximate tip)."""
    h, w = tool_mask.shape
    ys, xs = np.nonzero(tool_mask)
    if len(ys) == 0:
        return h // 2, w // 2
    d = np.minimum.reduce([ys, xs, h - 1 - ys, w - 1 - xs])
    i = int(np.argmax(d))
    return int(ys[i]), int(xs[i])

def diffusion_smoke(J, level, tool_mask, rng):
    """Local plume rising from the tool tip (cautery smoke)."""
    h, w = J.shape[:2]
    cy, cx = tool_tip(tool_mask)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    sig = 0.18 * max(h, w)
    # plume is taller than wide and drifts upward
    g = np.exp(-(((xx - cx) / sig) ** 2 + ((yy - (cy - 0.5 * sig)) / (1.4 * sig)) ** 2))
    D = g * (0.5 + 0.5 * smooth_noise(h, w, rng, scale=0.12))
    D = D / (D.max() + 1e-6)
    t = np.exp(-2.2 * SMOKE_BETA[level] * D).astype(np.float32)
    return scatter(J, t, airlight(rng)), t

def blood_occlusion(J, level, tool_mask, rng):
    """Dark-red blobs over part of the tool. Ground-truth mask is NOT changed."""
    h, w = J.shape[:2]
    area = int(tool_mask.sum())
    out = J.copy()
    if area == 0:
        return out, np.zeros((h, w), np.float32)
    target = BLOOD_COVER[level] * area
    blob = np.zeros((h, w), np.uint8)
    ys, xs = np.nonzero(tool_mask)
    for _ in range(200):
        if (blob.astype(bool) & tool_mask).sum() >= target:
            break
        i = rng.integers(len(ys))
        r = max(3, int(np.sqrt(area) * rng.uniform(0.08, 0.2)))
        axes = (r, max(2, int(r * rng.uniform(0.5, 1.0))))
        cv2.ellipse(blob, (int(xs[i]), int(ys[i])), axes, float(rng.uniform(0, 180)), 0, 360, 1, -1)
    soft = cv2.GaussianBlur(blob.astype(np.float32), (0, 0), 2.0)
    alpha = (BLOOD_ALPHA[level] * soft)[..., None]
    red = np.array([0.42, 0.03, 0.04], np.float32) * (0.85 + 0.3 * smooth_noise(h, w, rng, 0.2))[..., None]
    out = J * (1 - alpha) + red * alpha
    return out, soft

MISMATCH_ALPHA = {1: 0.22, 2: 0.45, 3: 0.75}
MISMATCH_BLUR = {1: 1.5, 2: 3.0, 3: 5.0}

def mismatch_smoke(J, level, rng):
    """Smoke that does NOT follow the model DCP inverts: the smoke colour varies across the image
    (yellow-grey), the scene is blurred by scattering, and sensor noise is added.
    Used to check that DCP gains are not just 'inverting our own generator'."""
    h, w = J.shape[:2]
    D = smooth_noise(h, w, rng, scale=0.06)
    alpha = (MISMATCH_ALPHA[level] * (0.5 + 0.5 * D))[..., None]
    tint = np.stack([0.80 + 0.12 * smooth_noise(h, w, rng, 0.1), 0.78 + 0.10 * smooth_noise(h, w, rng, 0.1),
                     0.70 + 0.10 * smooth_noise(h, w, rng, 0.1)], axis=2).astype(np.float32)
    blurred = cv2.GaussianBlur(J, (0, 0), MISMATCH_BLUR[level])
    out = blurred * (1 - alpha) + tint * alpha
    out = out + rng.normal(0, 0.01 * level, out.shape).astype(np.float32)
    return np.clip(out, 0, 1).astype(np.float32)

def degrade(J, kind, level, tool_mask, seed, fov=None):
    """kind: 'clean' | 'ambient' | 'diffusion' | 'mismatch' | 'blood'. Same seed -> same result.
    With fov, smoke is added only inside the endoscope view (the border stays black)."""
    rng = np.random.default_rng(seed)
    if kind == 'clean' or level == 0:
        return J.copy()
    if kind == 'ambient':
        out = ambient_smoke(J, level, rng)[0]
    elif kind == 'diffusion':
        out = diffusion_smoke(J, level, tool_mask, rng)[0]
    elif kind == 'blood':
        out = blood_occlusion(J, level, tool_mask, rng)[0]
    elif kind == 'mismatch':
        out = mismatch_smoke(J, level, rng)
    else:
        raise ValueError(kind)
    return inside(out, J, fov)

# ---------------- restoration ----------------
def dark_channel(I, patch=15):
    dc = I.min(axis=2)
    return cv2.erode(dc, cv2.getStructuringElement(cv2.MORPH_RECT, (patch, patch)))

def highlight_mask(I, thr=0.95, sat_thr=0.15):
    """Specular highlights / shiny metal: very bright and almost colourless."""
    hsv = cv2.cvtColor(I, cv2.COLOR_RGB2HSV)  # float input: S in [0,1], V in [0,1]
    m = (hsv[..., 2] > thr) & (hsv[..., 1] < sat_thr)
    return cv2.dilate(m.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)

def estimate_airlight(I, dc, exclude=None, top=0.001):
    flat_dc = dc.reshape(-1).copy()
    if exclude is not None:
        flat_dc[exclude.reshape(-1)] = -1      # never pick highlight pixels
    n = max(1, int(flat_dc.size * top))
    idx = np.argpartition(flat_dc, -n)[-n:]
    cand = I.reshape(-1, 3)[idx]
    return cand[np.argmax(cand.sum(1))].astype(np.float32)

def guided_filter(guide, src, r=40, eps=1e-3):
    """He et al. guided filter with a grey guide (box filters only)."""
    def box(x):
        return cv2.boxFilter(x, -1, (2 * r + 1, 2 * r + 1), normalize=True, borderType=cv2.BORDER_REFLECT)
    mI, mp = box(guide), box(src)
    cov = box(guide * src) - mI * mp
    var = box(guide * guide) - mI * mI
    a = cov / (var + eps)
    b = mp - a * mI
    return box(a) * guide + box(b)

def dcp_restore(I, patch=15, omega=0.95, t0=0.1, use_guided=True, mask_highlights=True, A=None, fov=None):
    """Dark Channel Prior adapted for laparoscopy. Returns (J, t, A).
    With fov: airlight is searched only inside the view, and the border is left untouched."""
    dc = dark_channel(I, patch)
    excl = highlight_mask(I) if mask_highlights else np.zeros(I.shape[:2], bool)
    if fov is not None:
        excl = excl | ~fov
    if A is None:
        A = estimate_airlight(I, dc, excl)
    A = np.maximum(A, 1e-3)
    t = 1 - omega * dark_channel(I / A[None, None, :], patch)
    if use_guided:
        gray = cv2.cvtColor(I, cv2.COLOR_RGB2GRAY)
        t = guided_filter(gray, t.astype(np.float32))
    t = np.clip(t, t0, 1).astype(np.float32)
    J = (I - A[None, None, :]) / t[..., None] + A[None, None, :]
    J = inside(np.clip(J, 0, 1).astype(np.float32), I, fov)
    return J, t, A

def clahe(I, clip=2.0, tiles=8, fov=None):
    lab = cv2.cvtColor(to_u8(I), cv2.COLOR_RGB2LAB)
    lab[..., 0] = cv2.createCLAHE(clipLimit=clip, tileGridSize=(tiles, tiles)).apply(lab[..., 0])
    return inside(to_float(cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)), I, fov)

def dark_score(I, fov=None):
    """Mean dark channel inside the view = how much haze/smoke the frame looks to have."""
    dc = dark_channel(I)
    return float(dc[fov].mean()) if fov is not None and fov.any() else float(dc.mean())

def restore(I, method, fov=None, gate_thr=None):
    """method: 'none' | 'dcp' | 'clahe' | 'dcp+clahe' | 'gated' (DCP only if dark_score > gate_thr)."""
    if method == 'none':
        return I
    if method == 'dcp':
        return dcp_restore(I, fov=fov)[0]
    if method == 'clahe':
        return clahe(I, fov=fov)
    if method == 'dcp+clahe':
        return clahe(dcp_restore(I, fov=fov)[0], fov=fov)
    if method == 'gated':
        return dcp_restore(I, fov=fov)[0] if dark_score(I, fov) > gate_thr else I
    raise ValueError(method)

# ---------------- quality measures (RQ3) ----------------
def quality(I, fov=None):
    """Quality measures computed inside the view only (the black border would bias them)."""
    m = fov if fov is not None else np.ones(I.shape[:2], bool)
    gray = cv2.cvtColor(I, cv2.COLOR_RGB2GRAY)
    hsv = cv2.cvtColor(I, cv2.COLOR_RGB2HSV)
    lap = cv2.Laplacian(gray, cv2.CV_32F)
    return {
        'q_dark_channel': float(dark_channel(I)[m].mean()),
        'q_saturation': float(hsv[..., 1][m].mean()),
        'q_rms_contrast': float(gray[m].std()),
        'q_laplacian_var': float(lap[cv2.erode(m.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)].var()),
    }

# ---------------- metrics ----------------
def dice_iou(pred, gt):
    pred, gt = pred.astype(bool), gt.astype(bool)
    inter = np.logical_and(pred, gt).sum()
    s = pred.sum() + gt.sum()
    union = np.logical_or(pred, gt).sum()
    dice = 1.0 if s == 0 else 2 * inter / s
    iou = 1.0 if union == 0 else inter / union
    return float(dice), float(iou)


# ---------------- morphology (C4) ----------------
def refine_mask(m, open_k=5, close_k=7, min_frac=0.05):
    """Opening (remove specks) -> closing (fill small gaps) -> keep components >= min_frac of the largest."""
    m = m.astype(np.uint8)
    if m.sum() == 0:
        return m.astype(bool)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (open_k, open_k)))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_k, close_k)))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    if n <= 1:
        return m.astype(bool)
    areas = st[1:, cv2.CC_STAT_AREA]; keep = 1 + np.nonzero(areas >= min_frac * areas.max())[0]
    return np.isin(lab, keep)


# ---------------- Hugging Face token from Kaggle secrets ----------------
def hf_token(labels=('HF_TOKEN', 'dip1')):
    """Return the Hugging Face token from the first Kaggle secret label that exists."""
    from kaggle_secrets import UserSecretsClient
    last = None
    for lab in labels:
        try:
            return UserSecretsClient().get_secret(lab)
        except Exception as e:
            last = e
    raise RuntimeError(f'No Kaggle secret found with labels {labels}. Add-ons -> Secrets -> tick it. ({last})')
