"""
Parity test: C feature_extract_target (radar_parse.dll) vs the Python
reference in scripts/target_features.py.

Feeds 50 random single-target trajectories (16-frame series with random
presence masks, positions, speeds) through BOTH implementations and
compares, feature by feature:

  1. Raw features    -- C feature_extract_target vs
                        series_to_target_features()
  2. Normalized      -- C feature_normalize_v2 vs
                        (raw - mean) / std from norm_params_v2.npz
  3. Quantized       -- C feature_quantize_v2 vs the Python int8 math

Pass bar: max abs diff <= 1e-4 on raw and normalized features (float32
rounding), exact int8 match (quantization is a rounding operation, so
1e-4 float drift must not flip any int8 code; if it did, the drift is
bigger than expected and should be investigated).

Usage:
    python tests/cross_check_target_features.py
"""

import ctypes
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PHASE2 = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(PHASE2, "scripts"))

from target_features import series_to_target_features, TARGET_FEATS

HIST = 16
EPS = 1e-4
N_CASES = 50

# Mirrors tests/loopback_test.py
TRACKER_HIST_LEN = HIST


def load_dll():
    dll = os.environ.get("RADAR_PARSE_DLL", r"C:\tmp\radar_parse.dll")
    if not os.path.exists(dll):
        raise FileNotFoundError(
            "radar_parse.dll not found. Build with: scripts\\build_firmware.bat")
    return ctypes.CDLL(dll)


def setup(lib):
    lib.feature_extract_target.restype = ctypes.c_int
    lib.feature_extract_target.argtypes = [
        ctypes.POINTER(ctypes.c_float * HIST),
        ctypes.POINTER(ctypes.c_float * HIST),
        ctypes.POINTER(ctypes.c_float * HIST),
        ctypes.POINTER(ctypes.c_uint8 * HIST),
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_float * TARGET_FEATS),
    ]
    lib.feature_normalize_v2.argtypes = [
        ctypes.POINTER(ctypes.c_float * TARGET_FEATS)]
    lib.feature_quantize_v2.argtypes = [
        ctypes.POINTER(ctypes.c_float * TARGET_FEATS),
        ctypes.POINTER(ctypes.c_int8 * TARGET_FEATS),
        ctypes.c_size_t,
    ]


FEAT_NAMES = [
    "d_mean", "v_mean", "x_mean", "y_mean",
    "d_std", "v_std", "x_std", "y_std",
    "slope_d", "slope_v",
    "max_abs_v", "persistence",
    "sign_changes", "smoothness",
    "extent_x", "extent_y",
    "dist_to_origin",
]


def random_series(rng, case_idx):
    """A random 16-frame single-target trajectory + presence mask.

    Mixes regimes so every feature gets exercised: stationary, walking
    (slow, sign flips), driving (fast, one direction), plus jittery
    gaps in the mask.
    """
    regime = case_idx % 4
    t = np.arange(HIST)
    if regime == 0:      # stationary object, mostly present
        x = 2.0 + rng.normal(0, 0.05, HIST)
        y = 1.0 + rng.normal(0, 0.05, HIST)
        v = rng.normal(0, 0.05, HIST)
        mask = (rng.random(HIST) > 0.1).astype(np.float64)
    elif regime == 1:    # pedestrian: slow, direction changes
        x = 3.0 + 0.05 * t + rng.normal(0, 0.1, HIST)
        y = -1.0 + 0.03 * np.sin(t / 3.0) + rng.normal(0, 0.1, HIST)
        v = 0.6 + 0.3 * np.sign(np.sin(t / 2.5)) + rng.normal(0, 0.1, HIST)
        mask = (rng.random(HIST) > 0.3).astype(np.float64)
    elif regime == 2:    # vehicle: fast, consistent direction
        x = t * rng.uniform(1.0, 3.0) + rng.normal(0, 0.2, HIST)
        y = 2.0 + rng.normal(0, 0.2, HIST)
        v = rng.uniform(2.0, 6.0) + rng.normal(0, 0.2, HIST)
        mask = (rng.random(HIST) > 0.15).astype(np.float64)
    else:                # sparse ghost: rarely present, jumpy
        x = rng.uniform(-6, 6, HIST)
        y = rng.uniform(-6, 6, HIST)
        v = rng.uniform(-5, 5, HIST)
        mask = (rng.random(HIST) > 0.6).astype(np.float64)

    # d column is recomputed from x, y by both sides; store zeros to
    # prove neither side depends on it.
    if case_idx == N_CASES - 1:
        # one guaranteed fully-masked case (the zeros-return branch)
        mask = np.zeros(HIST)
    series = np.stack([np.zeros(HIST), v, x, y], axis=1)
    return series, mask


def read_input_quantization(header_path):
    """V2_INPUT_SCALE / V2_INPUT_ZP from model_v2_metadata.h, so this
    test needs no TensorFlow install."""
    import re
    with open(header_path) as f:
        text = f.read()
    scale = float(re.search(r"#define V2_INPUT_SCALE\s+([0-9.eE+-]+)f",
                            text).group(1))
    zp = int(re.search(r"#define V2_INPUT_ZP\s+(-?\d+)", text).group(1))
    return scale, zp


def main():
    print(f"== Cross-check: C feature_extract_target vs Python reference ==")
    lib = load_dll()
    setup(lib)

    norm = np.load(os.path.join(PHASE2, "models", "norm_params_v2.npz"))
    mean, std = norm["mean"].astype(np.float64), norm["std"].astype(np.float64)
    in_scale, in_zp = read_input_quantization(
        os.path.join(PHASE2, "models", "model_v2_metadata.h"))
    print(f"   input quantization from metadata.h: scale={in_scale:.6f} zp={in_zp}")

    rng = np.random.default_rng(7)
    xb = (ctypes.c_float * HIST)()
    yb = (ctypes.c_float * HIST)()
    vb = (ctypes.c_float * HIST)()
    mb = (ctypes.c_uint8 * HIST)()
    feats = (ctypes.c_float * TARGET_FEATS)()
    qbuf = (ctypes.c_int8 * TARGET_FEATS)()

    n_series = 0        # series that had >=1 present frame
    n_empty = 0         # fully-masked series (zeros convention)
    max_raw_diff = 0.0
    max_norm_diff = 0.0
    worst_feat = ""
    q_mismatches = 0

    for case in range(N_CASES):
        series, mask = random_series(rng, case)
        py_feats = series_to_target_features(series, mask, window_size=HIST)

        # Fill the C buffers (x, y, v exported per frame slot; d is
        # recomputed inside feature_extract_target)
        x_col = series[:, 2]
        y_col = series[:, 3]
        v_col = series[:, 1]
        for t in range(HIST):
            xb[t] = np.float32(x_col[t])
            yb[t] = np.float32(y_col[t])
            vb[t] = np.float32(v_col[t])
            mb[t] = 1 if mask[t] > 0.5 else 0

        rc = lib.feature_extract_target(xb, yb, vb, mb, HIST, feats)
        assert rc == TARGET_FEATS, f"case {case}: rc={rc}"
        c_raw = np.array(feats[:], dtype=np.float32)

        if mask.sum() < 1:
            n_empty += 1
            expected = np.zeros(TARGET_FEATS, dtype=np.float32)
        else:
            n_series += 1
            expected = py_feats

        raw_diff = np.abs(c_raw.astype(np.float64) -
                          expected.astype(np.float64))
        if float(raw_diff.max()) > max_raw_diff:
            max_raw_diff = float(raw_diff.max())
            worst_feat = FEAT_NAMES[int(raw_diff.argmax())]

        # Normalized comparison: C in place vs Python from the raw ref
        lib.feature_normalize_v2(feats)
        c_norm = np.array(feats[:], dtype=np.float32)
        ref_norm = (expected.astype(np.float32) - mean.astype(np.float32)) / \
                   std.astype(np.float32)
        norm_diff = np.abs(c_norm.astype(np.float64) -
                           ref_norm.astype(np.float64))
        max_norm_diff = max(max_norm_diff, float(norm_diff.max()))

        # Quantized comparison (on the C-normalized vector).
        # NOTE: firmware quantization TRUNCATES toward zero --
        # (int8_t)q in C, matching the .astype(np.int8) convention the
        # TFLite-side references use. It is deliberately NOT np.round.
        lib.feature_quantize_v2(feats, qbuf, TARGET_FEATS)
        c_q = np.frombuffer(qbuf, dtype=np.int8).copy()
        ref_qf = ref_norm.astype(np.float32) / np.float32(in_scale) + \
            np.float32(in_zp)
        ref_q = np.clip(np.trunc(ref_qf), -128, 127).astype(np.int8)
        q_mismatches += int(np.sum(c_q != ref_q))

    print(f"   cases: {N_CASES} ({n_series} non-empty, {n_empty} fully masked)")
    print(f"   max |raw diff|:        {max_raw_diff:.2e}  (bar {EPS:.0e})"
          + (f"  worst={worst_feat}" if worst_feat else ""))
    print(f"   max |normalized diff|: {max_norm_diff:.2e}  (bar {EPS:.0e})")
    print(f"   int8 mismatches:       {q_mismatches}")

    ok = max_raw_diff <= EPS and max_norm_diff <= EPS and q_mismatches == 0
    print()
    if ok:
        print("PASS: C and Python per-target features agree.")
        return 0
    print("FAIL: implementations disagree beyond tolerance.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
