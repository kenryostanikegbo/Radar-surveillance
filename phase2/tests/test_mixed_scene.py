"""
Mixed-scene acceptance test for the v2 per-target classifier.

The whole point of v2: a scene containing a human AND a vehicle must
classify each object independently. The v1 scene model produced one
label for the whole window and could not.

Per trial:
  - draw a human sample and a vehicle sample from data/target_samples.npz
    (one object's 16-frame series + presence mask each);
  - require the two trajectories to stay > 2.5 m apart in every shared
    frame so the C tracker keeps them as separate tracks;
  - feed both streams as simultaneous detections into the C tracker for
    32 frames (the 16-frame window twice, so every track reaches a full
    16-sample history); fed order is randomized to prove slot order is
    irrelevant;
  - each mature track is classified via the C path (export -> 17
    features -> normalize -> quantize -> v2 model);
  - truth is per-stream, mapped by tracker src_slot, so the assertion is
    about OBJECTS, not scene labels.

Pass: every track prediction equals its own stream label.

Usage:
    python tests/test_mixed_scene.py [--pairs 10]
"""
import argparse
import ctypes
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PHASE2 = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(PHASE2, "scripts"))
sys.path.insert(0, os.path.join(PHASE2, "tests"))

from loopback_test import (
    load_dll, setup_dll_args, load_v2_inference_model, classify_track,
    DetectionT, TrackInfoT, CLASS_NAMES, HIST, V2_DIM, TRACKER_BUF_SIZE,
)

SEP_REQ = 2.5      # required min separation between the two streams (m)
MAX_STEP_M = 1.5   # max allowed frame-to-frame displacement within a
                   # stream: some dataset samples contain >3 m jumps
                   # (slot swaps in the raw recording) that fragment a
                   # track at the 2 m tracker gate; the test premise is
                   # one continuous track per stream, so such samples
                   # are excluded here (the loopback test covers them)
MIN_PRESENT = 4    # a track publishes at 3 hits + the spawn append, so
                   # a stream needs >= 4 present frames per replay pass
                   # to ever be classified
N_FRAMES = 32      # the 16-frame window fed twice: guarantees every
                   # track reaches a full 16-append history even with
                   # single-frame mask gaps or a track respawn, and the
                   # trailing-16-frame export then covers exactly one
                   # pass over the sample (the training window verbatim)
PERIOD_S = 0.05


def stream_is_classifiable(s, m):
    """Sample-level preconditions for a replayable stream.

    Samples in target_samples.npz are continuous SEGMENTS with partial
    masks. For a stream to produce a classified track under the
    double-pass replay it must (a) be continuous (no >MAX_STEP_M jumps
    that the 2 m tracker gate would reject), (b) start at frame 0 --
    the second-pass replay then re-spawns its track no later than t=16,
    so it is mature (age >= 0.75 s) by t=31, and (c) have enough
    present frames to publish. Shorter/later segments are perfectly
    valid training samples and fine live (a real object keeps moving
    across the window boundary); they just cannot be replayed into a
    classified track inside one doubled window.
    """
    if not m[0] or int(m.sum()) < MIN_PRESENT:
        return False
    return stream_is_continuous(s, m)


def stream_is_continuous(s, m):
    """True if every consecutive present-frame pair moves < MAX_STEP_M."""
    for t in range(15):
        if m[t] and m[t + 1]:
            dx = s[t + 1, 2] - s[t, 2]
            dy = s[t + 1, 3] - s[t, 3]
            if float(np.sqrt(dx * dx + dy * dy)) > MAX_STEP_M:
                return False
    return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pairs", type=int, default=10)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    print("== Mixed-scene test: human + vehicle in one scene (v2 per-target) ==")

    lib = load_dll()
    setup_dll_args(lib)
    backend, predict = load_v2_inference_model()
    if predict is None:
        print("   FATAL: no usable v2 model found.")
        return 1
    print(f"   backend: {backend}")

    data = np.load(os.path.join(PHASE2, "data", "target_samples.npz"))
    series = np.asarray(data["series"], dtype=np.float64)
    masks = np.asarray(data["mask"], dtype=np.float64)
    classes = np.asarray(data["classes"])
    print(f"   samples: {series.shape}")

    rng = np.random.default_rng(args.seed)
    human_idx = np.where(classes == "human")[0]
    vehicle_idx = np.where(classes == "vehicle")[0]
    print(f"   pool: {len(human_idx)} human, {len(vehicle_idx)} vehicle")

    tracker_buf = (ctypes.c_uint8 * TRACKER_BUF_SIZE)()
    xb = (ctypes.c_float * HIST)()
    yb = (ctypes.c_float * HIST)()
    vb = (ctypes.c_float * HIST)()
    mb = (ctypes.c_uint8 * HIST)()
    feats = (ctypes.c_float * V2_DIM)()
    qbuf = (ctypes.c_int8 * V2_DIM)()
    info = TrackInfoT()

    # ---- Select spatially separated pairs ----
    chosen = []
    tries = 0
    while len(chosen) < args.pairs and tries < 5000:
        hi = int(rng.choice(human_idx))
        vi = int(rng.choice(vehicle_idx))
        hs = series[hi]
        vs = series[vi]
        hm = masks[hi] > 0.5
        vm = masks[vi] > 0.5
        if not stream_is_classifiable(hs, hm):
            tries += 1
            continue
        if not stream_is_classifiable(vs, vm):
            tries += 1
            continue
        both = hm & vm
        if not both.any():
            tries += 1
            continue
        dx = hs[:, 2] - vs[:, 2]
        dy = hs[:, 3] - vs[:, 3]
        dist = np.sqrt(dx * dx + dy * dy)
        if float(dist[both].min()) > SEP_REQ:
            chosen.append((hi, vi))
        tries += 1

    print(f"   {len(chosen)} pairs passed the separation filter "
          f"(req > {SEP_REQ} m)")

    n_total = 0
    n_correct = 0
    n_streams_scored = 0
    failures = []
    pending_violations = 0

    for pi, (hi, vi) in enumerate(chosen):
        lib.tracker_init(tracker_buf)

        hs = series[hi]
        hm = masks[hi] > 0.5
        vs = series[vi]
        vm = masks[vi] > 0.5

        order = int(rng.integers(0, 2))
        first = (hs, hm, "human")
        second = (vs, vm, "vehicle")
        if order == 1:
            first, second = second, first

        # src_slot carries the STREAM identity (0/1), not this frame's
        # detection order: the two objects are present in different
        # frame subsets (samples are continuous segments with partial
        # masks), so a per-frame index would scramble the mapping.
        for t in range(N_FRAMES):
            dets = (DetectionT * 2)()
            n_d = 0
            for si, (s, m, _lab) in enumerate((first, second)):
                tp = t % 16   # second pass replays the same window
                if not m[tp]:
                    continue
                det = dets[n_d]
                det.x = np.float32(s[tp, 2])
                det.y = np.float32(s[tp, 3])
                det.speed_mps = np.float32(s[tp, 1])
                det.class_id = -1
                det.class_conf = 0.0
                det.src_slot = si
                n_d += 1
            lib.tracker_step(tracker_buf, PERIOD_S, dets, n_d)

            # Pending checks: at frame 8 and at the end of the first
            # pass (frame 16) no track may carry a class yet -- history
            # has not spanned a full window, so everything is pending.
            if t == 7 or t == 15:
                for slot in range(16):
                    if lib.tracker_get_track_info(tracker_buf, slot,
                                                  ctypes.byref(info)):
                        if info.published and info.class_id != -1:
                            pending_violations += 1

        # ---- Classify every mature published track via the C path ----
        # Multiple tracks may carry the same src_slot (e.g. a moving
        # stream wraps around on the second pass and the tracker spawns
        # a fresh track). Every one of them is the same physical object,
        # so every one must predict the stream's label. A mature track
        # whose export is empty (classify_track returns None -- its
        # ring entries all fall outside the trailing 16-frame window)
        # stays pending and is simply not scored.
        scored_by_stream = {0: [], 1: []}
        for slot in range(16):
            if not lib.tracker_get_track_info(tracker_buf, slot,
                                              ctypes.byref(info)):
                continue
            if not info.published:
                continue
            full_span = (info.hist_count >= HIST) or (info.age_s >= (HIST - 1) * PERIOD_S)
            if not full_span:
                continue
            result = classify_track(lib, slot, tracker_buf, xb, yb, vb, mb,
                                    feats, qbuf, backend, predict)
            if result is None:
                continue
            cls, conf, _ = result
            lib.tracker_set_class(tracker_buf, slot, cls, conf)
            src = int(info.src_slot)
            if src in scored_by_stream:
                scored_by_stream[src].append((int(info.id), cls, conf))

        # ---- Score per stream ----
        labels = {0: first[2], 1: second[2]}
        pair_ok = True
        pair_lines = []
        for src in (0, 1):
            got = scored_by_stream[src]
            if not got:
                pair_ok = False
                failures.append(f"pair {pi}: src_slot {src} has no "
                                f"classified track")
                pair_lines.append(f"src_slot {src}: MISSING")
                continue
            n_streams_scored += 1
            want = CLASS_NAMES.index(labels[src])
            for (tid, cls, conf) in got:
                n_total += 1
                if cls == want:
                    n_correct += 1
                else:
                    pair_ok = False
                    failures.append(f"pair {pi}: src_slot={src} track #{tid} "
                                    f"pred={CLASS_NAMES[cls] if cls >= 0 else 'pending'} "
                                    f"want={labels[src]} conf={conf:.3f}")
            pair_lines.append(f"src_slot {src} x{len(got)} "
                              f"pred={CLASS_NAMES[got[0][1]]} "
                              f"({got[0][2]:.3f}) want={labels[src]}")

        status = "ok" if pair_ok else "FAIL"
        print(f"   pair {pi}: " + " | ".join(pair_lines) + f"  [{status}]")

    print()
    print(f"   trials: {len(chosen)} pairs, {n_streams_scored} streams "
          f"scored, {n_total} track predictions")
    for msg in failures:
        print("   " + msg)
    if pending_violations:
        print(f"   pending violations: {pending_violations} "
              f"(tracks classified before history matured)")

    both_streams_scored = (n_streams_scored == 2 * len(chosen))
    all_correct = (n_correct == n_total and n_total > 0)
    no_pending_leak = (pending_violations == 0)
    if both_streams_scored and all_correct and no_pending_leak:
        print("PASS: both objects classified independently and correctly.")
        return 0
    print("FAIL")
    return 1


if __name__ == "__main__":
    sys.exit(main())
