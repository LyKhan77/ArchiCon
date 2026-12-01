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


def pair_evidence(source, target, device='cpu', tolerance=None, min_overlap=500):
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
    delta = z - sampled
    flat_valid = valid_t.reshape(-1)
    overlap = float(observable.sum()) / max(1, int(flat_valid.sum()))
    if tolerance is None:
        tolerance = adaptive_tolerance((delta[observable] / sampled[observable]).cpu().numpy(), min_overlap)
    if tolerance is None:
        empty = np.zeros(d.shape, bool)
        return dict(support=empty, occluded=empty.copy(), contradiction=empty.copy(), unknown=valid.copy(),
                    tolerance=None, overlap=overlap)
    threshold = tolerance * sampled
    support = observable & (delta.abs() <= threshold)
    occluded = observable & (delta > threshold)
    contradiction = observable & (delta < -threshold)
    unknown = flat_valid & ~(support | occluded | contradiction)
    out = {name: array.reshape(h, w).cpu().numpy() for name, array in
           dict(support=support, occluded=occluded, contradiction=contradiction, unknown=unknown).items()}
    return dict(out, tolerance=float(tolerance), overlap=overlap)
