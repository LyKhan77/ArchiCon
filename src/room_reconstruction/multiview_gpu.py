"""Multi-view depth evidence on a torch device, with a per-pair robust tolerance.

Same classes and sampling as filtering.view_evidence: project source depth into the target view, sample the
nearest target pixel, then support |delta| <= tol*sampled, occluded delta > tol*sampled, contradiction
delta < -tol*sampled, unknown otherwise. With tolerance=None the tolerance comes from the pair's own residuals.
"""
import numpy as np

from .filtering import _frame

MAD_TO_SIGMA = 1.4826
SIGMAS = 3


def adaptive_tolerance(relative_residuals, min_overlap=500):
    """3 robust sigma (1.4826 x MAD) of the pair's relative residuals; None when too few pixels overlap."""
    residuals = np.asarray(relative_residuals, float)
    residuals = residuals[np.isfinite(residuals)]
    if len(residuals) < min_overlap:
        return None
    spread = np.abs(residuals - np.median(residuals))
    mad = float(np.median(spread))
    if mad == 0:
        # Identical depths: fall back to the smallest observed nonzero deviation, never to zero.
        nonzero = spread[spread > 0]
        mad = float(nonzero.min()) if len(nonzero) else float(np.finfo(float).eps)
    return SIGMAS * MAD_TO_SIGMA * mad


def _classify(delta, sampled, observable, valid, shape, tolerance, min_overlap, overlap):
    """Shared final step for both backends (NumPy arrays in, NumPy masks out)."""
    if tolerance is None:
        tolerance = adaptive_tolerance(delta[observable] / sampled[observable], min_overlap)
    if tolerance is None:
        empty = np.zeros(shape, bool)
        return dict(support=empty, occluded=empty.copy(), contradiction=empty.copy(), unknown=valid.reshape(shape).copy(),
                    tolerance=None, overlap=overlap)
    threshold = tolerance * sampled
    support = observable & (np.abs(delta) <= threshold)
    occluded = observable & (delta > threshold)
    contradiction = observable & (delta < -threshold)
    unknown = valid & ~(support | occluded | contradiction)
    out = {name: array.reshape(shape) for name, array in
           dict(support=support, occluded=occluded, contradiction=contradiction, unknown=unknown).items()}
    return dict(out, tolerance=float(tolerance), overlap=overlap)


def _numpy_evidence(source, target, tolerance, min_overlap):
    """CPU fallback when torch is absent; identical sampling to filtering.view_evidence."""
    d, valid, K, E = _frame(source)
    td, tv, tK, tE = _frame(target)
    yy, xx = np.indices(d.shape)
    pixels = np.stack([xx.ravel(), yy.ravel(), np.ones(d.size)], axis=1)
    xyz = (pixels @ np.linalg.inv(K).T) * np.where(valid, d, 0).ravel()[:, None]
    transform = tE @ np.linalg.inv(E)
    projected = xyz @ transform[:3, :3].T + transform[:3, 3]
    z = projected[:, 2]
    homogeneous = projected @ tK.T
    positive = valid.ravel() & np.isfinite(projected).all(1) & (z > 0)
    uv = np.zeros((d.size, 2))
    np.divide(homogeneous[:, :2], z[:, None], out=uv, where=positive[:, None])
    ix, iy = np.rint(uv[:, 0]).astype(int), np.rint(uv[:, 1]).astype(int)
    h, w = td.shape
    inside = (positive & np.isfinite(uv).all(1) & (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)
              & (ix >= 0) & (ix < w) & (iy >= 0) & (iy < h))
    observable = np.zeros(d.size, bool)
    observable[inside] = tv[iy[inside], ix[inside]]
    sampled = np.zeros(d.size)
    sampled[observable] = td[iy[observable], ix[observable]]
    overlap = float(observable.sum()) / max(1, int(valid.sum()))
    return _classify(z - sampled, sampled, observable, valid.ravel(), d.shape, tolerance, min_overlap, overlap)


def pair_evidence(source, target, device='cpu', tolerance=None, min_overlap=500):
    """device 'cpu' uses NumPy (no torch import); any other device uses torch on that device."""
    if device == 'cpu':
        return _numpy_evidence(source, target, tolerance, min_overlap)
    import torch
    d, valid, K, E = _frame(source)
    td, tv, tK, tE = _frame(target)
    dev, f64 = torch.device(device), torch.float64
    depth = torch.as_tensor(d, dtype=f64, device=dev)
    valid_t = torch.as_tensor(valid, device=dev)
    target_depth = torch.as_tensor(td, dtype=f64, device=dev)
    target_valid = torch.as_tensor(tv, device=dev)
    h, w = d.shape
    th, tw = td.shape
    yy, xx = torch.meshgrid(torch.arange(h, device=dev, dtype=f64), torch.arange(w, device=dev, dtype=f64), indexing='ij')
    pixels = torch.stack([xx.reshape(-1), yy.reshape(-1), torch.ones(h * w, device=dev, dtype=f64)], 1)
    safe = torch.where(valid_t, depth, torch.zeros_like(depth)).reshape(-1)
    xyz = (pixels @ torch.as_tensor(np.linalg.inv(K).T, dtype=f64, device=dev)) * safe[:, None]
    transform = torch.as_tensor(tE @ np.linalg.inv(E), dtype=f64, device=dev)
    projected = xyz @ transform[:3, :3].T + transform[:3, 3]
    z = projected[:, 2]
    homogeneous = projected @ torch.as_tensor(tK.T, dtype=f64, device=dev)
    positive = valid_t.reshape(-1) & torch.isfinite(projected).all(1) & (z > 0)
    uv = torch.zeros((h * w, 2), dtype=f64, device=dev)
    uv[positive] = homogeneous[positive, :2] / z[positive, None]
    ix, iy = torch.round(uv[:, 0]).long(), torch.round(uv[:, 1]).long()
    inside = (positive & torch.isfinite(uv).all(1) & (uv[:, 0] >= 0) & (uv[:, 0] < tw) & (uv[:, 1] >= 0) & (uv[:, 1] < th)
              & (ix >= 0) & (ix < tw) & (iy >= 0) & (iy < th))
    observable = torch.zeros(h * w, dtype=torch.bool, device=dev)
    observable[inside] = target_valid[iy[inside], ix[inside]]
    sampled = torch.zeros(h * w, dtype=f64, device=dev)
    sampled[observable] = target_depth[iy[observable], ix[observable]]
    overlap = float(observable.sum()) / max(1, int(valid_t.sum()))
    # Projection and sampling run on the device; the per-pixel classification is cheap on the host.
    return _classify((z - sampled).cpu().numpy(), sampled.cpu().numpy(), observable.cpu().numpy(), valid.ravel(),
                     d.shape, tolerance, min_overlap, overlap)
