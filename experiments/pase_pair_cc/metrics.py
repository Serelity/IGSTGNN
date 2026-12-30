"""Output-space diagnostics on the same sites at all 12 leads in a window."""
import numpy as np


def diagnostic(history, target, prediction, assignment):
    """Region MAE weights window-regions equally. All other means weight site-times."""
    if (history.ndim != 3 or history.shape[1] != 12 or
            history.shape != target.shape or prediction.shape != target.shape or
            assignment.shape != (target.shape[2],)):
        raise ValueError('Expected aligned [windows, 12, sites] arrays and one region per site')
    if not np.isfinite(prediction).all():
        raise ValueError('Nonfinite prediction')
    valid = (np.isfinite(history) & (history > .001) &
             np.isfinite(target) & (target > .001)).all(axis=1)
    regions = window_regions = station_windows = 0
    absolute = np.zeros(3)
    squared = np.zeros(3)
    for region in np.unique(assignment):
        sites = assignment == region
        mask = valid[:, sites]
        counts = mask.sum(axis=1)
        keep = (counts >= 4) & (counts >= .8 * sites.sum())
        if not keep.any():
            continue
        regions += 1
        window_regions += int(keep.sum())
        station_windows += int(counts[keep].sum())
        n = counts[keep, None, None]
        selected = mask[keep, None, :]
        error = np.where(selected, prediction[:, :, sites][keep].astype(np.float64)
                         - target[:, :, sites][keep], 0.)
        common = error.sum(axis=2, keepdims=True) / n
        local = np.where(selected, error - common, 0.)
        absolute += [np.abs(error).sum(), np.abs(common).sum(), np.abs(local).sum()]
        squared += [(error**2).sum(), (n * common**2).sum(), (local**2).sum()]

    if not window_regions:
        raise ValueError('No eligible window-regions')
    absolute /= 12 * np.array([station_windows, window_regions, station_windows])
    squared /= 12 * station_windows
    if not np.isclose(squared[0], squared[1] + squared[2], rtol=1e-12, atol=1e-10):
        raise ValueError('Regional and local squared errors do not sum to station error')
    return dict(station_mae=float(absolute[0]), region_mae=float(absolute[1]),
                local_mae=float(absolute[2]), station_mse=float(squared[0]),
                region_mse=float(squared[1]), local_mse=float(squared[2]),
                window_regions=window_regions, station_windows=station_windows, regions=regions)
