"""Red-edge evidence for the v5 correction of ambiguous roof labels."""

import numpy as np


ROOF, SPARSE = 7, 9
ROOF_QUANTILE = 0.995
CONFIDENCE_CODE = 140
ROOF_ENCODING = "bnuz_roof_veto_v1"


def red_edge_features(cube, wavelengths, rows, cols):
    """Extract NDVI, two normalized red-edge contrasts and red-valley depth."""
    def sample(wave):
        indices = np.flatnonzero(np.abs(wavelengths - wave) <= 5)
        if not len(indices):
            raise ValueError(f"No VNIR band within 5 nm of {wave} nm")
        return cube[indices[:, None], rows, cols].mean(axis=0, dtype=np.float32)

    r620, r675, r705, r750, r860 = (sample(w) for w in (620, 675, 705, 750, 860))
    continuum = r620 + (55 / 85) * (r705 - r620)

    def ratio(upper, lower):
        return (upper - lower) / np.maximum(upper + lower, 0.005)

    # Keep 4-column layout (NDVI, RE_750_705, RE_860_705, red-valley) matching e24_roi_replay.npz.
    return np.column_stack((ratio(r860, r675), ratio(r750, r705), ratio(r860, r705),
                            (continuum - r675) / np.maximum(continuum, 0.005)))


def roof_cutoff(red_edge, truth, roi, train, quantile=ROOF_QUANTILE):
    """Estimate the roof red-edge tail with equal total weight per training ROI."""
    mask = train & (truth == ROOF) & np.isfinite(red_edge)
    if not mask.any():
        return np.inf
    if not 0 < quantile <= 1:
        raise ValueError("quantile must lie in (0, 1]")
    values = red_edge[mask]
    _, inverse, counts = np.unique(roi[mask], return_inverse=True, return_counts=True)
    order = np.argsort(values, kind="stable")
    cumulative = np.cumsum((1.0 / counts[inverse])[order])
    idx = min(int(np.searchsorted(cumulative, quantile * cumulative[-1])), len(order) - 1)
    return float(values[order[idx]])


def spectral_support(features, cutoff):
    """Find a positive red valley and an anomalous red edge at moderate NDVI."""
    ndvi, red_edge, _, valley = features.T
    return (red_edge > cutoff) & (ndvi >= 0.20) & (ndvi <= 0.50) & (valley > 0)


def revise_roof(labels, support):
    """Apply the prepared, confidence-gated evidence to roof pixels only."""
    if labels.shape != support.shape:
        raise ValueError("Roof evidence and label grids must have the same shape")
    revised = labels.copy()
    revised[(labels == ROOF) & (support == 1)] = SPARSE
    return revised
