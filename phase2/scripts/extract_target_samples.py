"""
Extract single-target training samples from the windowed dataset.

Each window in the combined dataset carries ONE cleanly-labelled object
in slot 0 (the subject: the largest RadHAR cluster for humans, the
simulated vehicle/unknown for synthetics). Slots 1-2 hold reflections
or ghosts and are excluded -- labelling them would poison the human
class (they are physically echoes of the human, but with clutter-like
fragmentary features).

SEGMENTATION (v2, second extraction pass): the raw recording contains
mid-window slot swaps -- the identity of the object sitting in input
slot 0 changes between frames, producing >3 m position jumps inside a
single 16-frame series (93% of vehicle windows, ~100% of unknown
windows). The v1 scene model tolerated this because it learned the
*composite* statistics of each class, but per-target classification
never sees those composites: the C tracker's 2 m gate correctly refuses
the jump and splits the series into one track per continuous segment.

Training must therefore match what the tracker produces. This script
splits each slot-0 series into maximal continuous segments -- breaking
ONLY where consecutive present frames move more than MAX_STEP_M (the
same discontinuity the tracker gate rejects; brief dropped frames whose
positions still connect stay inside the segment, exactly like a gappy
track) -- and emits each segment as its own sample, masked to the
segment's frames. Short fragments (< MIN_SEG present entries) are
dropped: a track publishes at 3 hits and is never classified before
that, so 1-2 point blips have no deployed counterpart.

Outputs (v2 model artifacts -- v1 files are never touched):
    data/target_samples.npz   series (N,16,4), mask (N,16), classes (N,),
                              window_idx (N,) -- one continuous slot-0
                              segment per sample, zeroed outside the
                              segment; used by the mixed-scene test and
                              parity fixtures
    data/target_features.npz  X (N,17), y (N,) -- training matrix

Usage:
    python scripts/extract_target_samples.py
"""

import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from target_features import series_to_target_features, TARGET_FEATS

MAX_STEP_M = 1.5   # frame-to-frame displacement that indicates a slot
                   # swap (a different object appeared in slot 0);
                   # comfortably above real motion (vehicle 12 m/s *
                   # 0.05 s = 0.6 m per frame) and below the tracker's
                   # 2 m association gate
MIN_SEG = 3        # minimum present entries per segment (a track
                   # publishes at 3 hits and is never classified
                   # before that)


def split_segments(s, m):
    """Split a slot-0 series into continuous segments.

    s: (16,4) series, m: (16,) present mask (>0 = present).
    Returns a list of boolean masks (16,) -- one per segment, True at
    that segment's present frames. A break happens only between two
    CONSECUTIVE PRESENT frames whose positions differ by more than
    MAX_STEP_M; absent frames never break a segment (the object was
    merely undetected for those frames).
    """
    frames = [f for f in range(16) if m[f] > 0]
    segments = []
    cur = []
    prev = None
    for f in frames:
        if prev is not None:
            dx = s[f, 2] - s[prev, 2]
            dy = s[f, 3] - s[prev, 3]
            if (dx * dx + dy * dy) ** 0.5 > MAX_STEP_M:
                segments.append(cur)
                cur = []
        cur.append(f)
        prev = f
    if cur:
        segments.append(cur)
    out = []
    for seg in segments:
        if len(seg) < MIN_SEG:
            continue
        mk = np.zeros(16, dtype=np.float32)
        mk[seg] = 1.0
        out.append(mk)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--in", dest="inp", default="data/combined_windows.npz")
    p.add_argument("--out-samples", default="data/target_samples.npz")
    p.add_argument("--out-features", default="data/target_features.npz")
    args = p.parse_args()

    data = np.load(args.inp)
    tensors = data["tensors"]   # (N, 16, 3, 4)
    masks = data["masks"]       # (N, 16, 3)
    classes = data["classes"]   # (N,)
    n = len(tensors)
    print(f"Loaded {n} windows from {args.inp}")

    series_all = tensors[:, :, 0, :].astype(np.float32)   # (N, 16, 4)
    mask_all = masks[:, :, 0].astype(np.float32)          # (N, 16)

    out_series = []
    out_mask = []
    out_classes = []
    out_window_idx = []
    n_frag = 0
    seg_len_hist = {}

    for wi in range(n):
        s = series_all[wi]
        m = mask_all[wi]
        segs = split_segments(s, m)
        if len(segs) > 1:
            n_frag += 1
        for mk in segs:
            keep = mk > 0
            seg_s = np.where(keep[:, None], s, 0.0).astype(np.float32)
            out_series.append(seg_s)
            out_mask.append(mk)
            out_classes.append(classes[wi])
            out_window_idx.append(wi)
            L = int(mk.sum())
            seg_len_hist[L] = seg_len_hist.get(L, 0) + 1

    series = np.stack(out_series)
    mask = np.stack(out_mask)
    classes = np.array(out_classes)
    window_idx = np.array(out_window_idx, dtype=np.int32)

    print(f"Windows with >1 segment kept: {n_frag}/{n}")
    print(f"Samples (segments): {len(series)}")
    lens = sorted(seg_len_hist)
    print("Segment length hist: " +
          " ".join(f"{L}:{seg_len_hist[L]}" for L in lens))

    # Feature matrix
    X = np.stack([series_to_target_features(series[i], mask[i])
                  for i in range(len(series))])
    y = classes

    np.savez_compressed(args.out_samples, series=series, mask=mask,
                        classes=classes, window_idx=window_idx)
    np.savez_compressed(args.out_features, X=X, y=y)

    print(f"\nSamples : {series.shape} -> {args.out_samples}")
    print(f"Features: {X.shape} (dim={TARGET_FEATS}) -> {args.out_features}")
    labels, counts = np.unique(classes, return_counts=True)
    print(f"Class distribution: {dict(zip(labels.tolist(), counts.tolist()))}")

    persist = mask.sum(axis=1) / 16.0
    print(f"Segment persistence: mean={persist.mean():.3f}  "
          f"min={persist.min():.3f}  max={persist.max():.3f}")
    for lab in labels:
        sel = classes == lab
        print(f"  {lab:>8}: persistence mean={persist[sel].mean():.3f}  "
              f"n={int(sel.sum())}")


if __name__ == "__main__":
    main()
