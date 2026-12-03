"""
Single-target feature extraction for the v2 per-track classifier.

The v1 scene model consumed 72 features (17 per-target stats x 3 slots
+ 21 global scene stats) and produced ONE class per window. The v2
per-track model consumes ONLY the 17 per-target stats, computed on one
object's own 16-frame history, and produces that object's class.

The 17 features are the exact per-target block of
compute_features.py:window_to_features (same order, same math), so the
v1 feature code and this module never drift apart. The C firmware
mirrors this function in firmware/feature_extract.c:feature_extract_target
-- tests/cross_check_target_features.py enforces parity.

Feature order (must match the C implementation):
   1  d_mean                10  slope_v
   2  v_mean                11  max_abs_v
   3  x_mean                12  persistence
   4  y_mean                13  sign_changes
   5  d_std                 14  smoothness
   6  v_std                 15  extent_x
   7  x_std                 16  extent_y
   8  y_std                 17  dist_to_origin
   9  slope_d
"""

import numpy as np

TARGET_FEATS = 17


def series_to_target_features(series, mask, window_size=16):
    """Compute the 17 per-target features for ONE object.

    series : (T, 4) -- d, speed, x, y per frame (d may be 0; it is
             recomputed from x, y so it always matches the firmware,
             which derives d from x_cm/y_cm).
    mask   : (T,)   -- 1 if the object was detected that frame.
    window_size : denominator for the persistence feature (16).

    Returns a (17,) float32 vector. With no detections at all, returns
    zeros (same convention as the v1 per-target block).
    """
    series = np.asarray(series, dtype=np.float64)
    mask = np.asarray(mask)
    present = mask > 0.5

    if present.sum() < 1:
        return np.zeros(TARGET_FEATS, dtype=np.float32)

    # Recompute d from x, y exactly like the firmware does
    # (d_m = sqrt(x_m^2 + y_m^2)), rather than trusting column 0.
    x_all = series[:, 2]
    y_all = series[:, 3]
    d_all = np.sqrt(x_all ** 2 + y_all ** 2)
    v_all = series[:, 1]

    d = d_all[present]
    v = v_all[present]
    x = x_all[present]
    y = y_all[present]

    feats = []

    # 1-4. Means
    feats.append(float(d.mean()))
    feats.append(float(v.mean()))
    feats.append(float(x.mean()))
    feats.append(float(y.mean()))

    # 5-8. Standard deviations (0 when only one sample)
    if len(d) > 1:
        feats.append(float(d.std()))
        feats.append(float(v.std()))
        feats.append(float(x.std()))
        feats.append(float(y.std()))
    else:
        feats.extend([0.0, 0.0, 0.0, 0.0])

    # 9-10. Slope (linear trend) of range and speed over present frames.
    # Note: compacted time index (0..n-1 over present entries only),
    # matching compute_features.py and the C implementation.
    if len(d) > 1:
        t_idx = np.arange(len(d))
        feats.append(float(np.polyfit(t_idx, d, 1)[0]))
        feats.append(float(np.polyfit(t_idx, v, 1)[0]))
    else:
        feats.extend([0.0, 0.0])

    # 11. Max absolute speed
    feats.append(float(np.abs(v).max()))

    # 12. Persistence ratio (present frames / window length)
    feats.append(float(present.sum() / float(window_size)))

    # 13. Speed sign-change rate
    if len(v) > 1:
        sign_changes = float(np.sum(np.diff(np.sign(v)) != 0))
        feats.append(sign_changes / max(1, len(v) - 1))
    else:
        feats.append(0.0)

    # 14. Trajectory smoothness (mean squared speed delta)
    if len(v) > 2:
        accel = np.diff(v)
        feats.append(float(np.mean(accel ** 2)))
    else:
        feats.append(0.0)

    # 15-16. Spatial extent
    if len(x) > 1:
        feats.append(float(x.max() - x.min()))
        feats.append(float(y.max() - y.min()))
    else:
        feats.extend([0.0, 0.0])

    # 17. Mean distance to origin
    feats.append(float(np.sqrt(x.mean() ** 2 + y.mean() ** 2)))

    assert len(feats) == TARGET_FEATS, \
        f"Expected {TARGET_FEATS} features, got {len(feats)}"
    return np.array(feats, dtype=np.float32)
