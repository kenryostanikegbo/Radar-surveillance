"""
End-to-end firmware pipeline test (host-side, no ESP32-S3 hardware).

v2 PER-TARGET pipeline:

    pc_radar_sim.py   ->  RD-03D wire bytes  ->  C parser (radar_parse.dll)
                      ->  C tracker_step (per frame; detections are classless)
                      ->  per-track history ring inside the C tracker
                      ->  C tracker_export_history (last 16 frame slots + mask)
                      ->  C feature_extract_target (17 features per track)
                      ->  C feature_normalize_v2 / feature_quantize_v2
                      ->  Python inference on model_v2_int8.tflite
                      ->  C tracker_set_class (class stamped on THAT track)

Every track is classified independently from its own history, so a scene
with a human AND a vehicle gets both labels (the v1 scene model could
only produce one label for the whole window). The tracker itself lives in
the DLL -- the same code the ESP32-S3 firmware runs -- so this test
validates the exact deployed algorithm.

Accuracy accounting: each replayed window carries a scene label. The
subject object is the one spawned from input slot 0 (the simulator's
primary target); tracks with src_slot == 0 are scored against the
window's label. Ghost tracks (slots 1-2, reflections) are classified too
-- that is the point of per-target inference -- but they have no ground
truth, so their results are reported informationally only.

Usage:
    python tests/loopback_test.py --frames 16000 --data data/combined_windows.npz --shuffle
"""

import argparse
import ctypes
import json
import math
import os
import struct
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PHASE2 = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(PHASE2, "scripts"))

from protocol_encode import encode_frame, decode_frame, Frame, Target
from pc_radar_sim import load_windows

HIST = 16          # TRACKER_HIST -- per-track history ring length
V2_DIM = 17        # V2_FEATURE_DIM
NUM_CLASSES = 3
CLASS_NAMES = ["human", "vehicle", "unknown"]
CLASS_LABEL_TO_IDX = {"human": 0, "vehicle": 1, "unknown": 2}

TRACKER_BUF_SIZE = 65536   # tracker_t is opaque to Python; be generous


# ---- ctypes mirrors of firmware structs (tracker.h) ----

class DetectionT(ctypes.Structure):
    _fields_ = [
        ("x", ctypes.c_float),
        ("y", ctypes.c_float),
        ("speed_mps", ctypes.c_float),
        ("class_id", ctypes.c_int),
        ("class_conf", ctypes.c_float),
        ("src_slot", ctypes.c_int),
    ]


class TrackInfoT(ctypes.Structure):
    _fields_ = [
        ("id", ctypes.c_int),
        ("active", ctypes.c_int),
        ("published", ctypes.c_int),
        ("x", ctypes.c_float),
        ("y", ctypes.c_float),
        ("speed_mps", ctypes.c_float),
        ("class_id", ctypes.c_int),
        ("class_conf", ctypes.c_float),
        ("age_s", ctypes.c_float),
        ("hit_count", ctypes.c_int),
        ("hist_count", ctypes.c_int),
        ("src_slot", ctypes.c_int),
    ]


def load_dll():
    dll = os.environ.get("RADAR_PARSE_DLL", r"C:\tmp\radar_parse.dll")
    if not os.path.exists(dll):
        raise FileNotFoundError(
            f"radar_parse.dll not found. Build with: scripts\\build_firmware.bat"
        )
    return ctypes.CDLL(dll)


def setup_dll_args(lib):
    """Bind argtypes/restype for the C functions exposed via radar_parse.def."""
    lib.radar_frame_size.restype = ctypes.c_int
    lib.radar_frame_size.argtypes = []

    lib.radar_parse_frame.restype = ctypes.c_int
    lib.radar_parse_frame.argtypes = [
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint32),
    ]

    # v1 scene-model path (kept exported; not used by this test)
    lib.feature_extract_window.restype = ctypes.c_int
    lib.feature_extract_window.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_float * 72),
    ]
    lib.feature_normalize.argtypes = [ctypes.POINTER(ctypes.c_float * 72)]
    lib.feature_quantize.argtypes = [
        ctypes.POINTER(ctypes.c_float * 72),
        ctypes.POINTER(ctypes.c_int8 * 72),
        ctypes.c_size_t,
    ]

    # v2 per-target path
    lib.feature_extract_target.restype = ctypes.c_int
    lib.feature_extract_target.argtypes = [
        ctypes.POINTER(ctypes.c_float * HIST),
        ctypes.POINTER(ctypes.c_float * HIST),
        ctypes.POINTER(ctypes.c_float * HIST),
        ctypes.POINTER(ctypes.c_uint8 * HIST),
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_float * V2_DIM),
    ]
    lib.feature_normalize_v2.argtypes = [ctypes.POINTER(ctypes.c_float * V2_DIM)]
    lib.feature_quantize_v2.argtypes = [
        ctypes.POINTER(ctypes.c_float * V2_DIM),
        ctypes.POINTER(ctypes.c_int8 * V2_DIM),
        ctypes.c_size_t,
    ]

    # tracker (opaque buffer)
    lib.tracker_init.argtypes = [ctypes.c_void_p]
    lib.tracker_step.argtypes = [
        ctypes.c_void_p,
        ctypes.c_float,
        ctypes.POINTER(DetectionT),
        ctypes.c_int,
    ]
    lib.tracker_get_track_info.restype = ctypes.c_int
    lib.tracker_get_track_info.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.POINTER(TrackInfoT),
    ]
    lib.tracker_export_history.restype = ctypes.c_int
    lib.tracker_export_history.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_float * HIST),
        ctypes.POINTER(ctypes.c_float * HIST),
        ctypes.POINTER(ctypes.c_float * HIST),
        ctypes.POINTER(ctypes.c_uint8 * HIST),
    ]
    lib.tracker_set_class.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_float,
    ]


def load_v2_inference_model():
    """Load the v2 per-target MLP.

    Preferred: TFLite INT8 interpreter on model_v2_int8.tflite -- the
    firmware consumes the C-quantized int8 vector directly, so this is
    bit-identical to the deployed path.
    Fallback: pure-NumPy float32 forward pass from model_v2.keras.

    Returns (backend_name, predict_fn).
      TFLite : predict_fn(int8_q) -> (class_id, probs, confidence)
      NumPy  : predict_fn(norm_f32) -> same (caller normalizes in Python)
    """
    # TFLite (true INT8 parity)
    try:
        try:
            import tflite_runtime.interpreter as tflite  # type: ignore
        except ImportError:
            import tensorflow.lite as tflite  # type: ignore
    except ImportError:
        tflite = None

    if tflite is not None:
        model_path = os.path.join(PHASE2, "models", "model_v2_int8.tflite")
        if not os.path.exists(model_path):
            tflite = None
        else:
            interp = tflite.Interpreter(model_path=model_path)
            interp.allocate_tensors()
            in_det = interp.get_input_details()[0]
            out_det = interp.get_output_details()[0]
            iscale, izp = in_det.get("quantization", (1.0, 0))
            oscale, ozp = out_det.get("quantization", (1.0, 0))

            def predict_q(q_int8):
                interp.set_tensor(in_det["index"],
                                  q_int8.reshape(1, V2_DIM))
                interp.invoke()
                out_q = interp.get_tensor(out_det["index"]).flatten()
                out_f = (out_q.astype(np.float32) - ozp) * oscale
                exps = np.exp(out_f - out_f.max())
                probs = exps / exps.sum()
                cls = int(probs.argmax())
                return cls, probs, float(probs[cls])

            return "tflite", predict_q

    # Fallback: NumPy MLP from the keras file
    try:
        import zipfile, h5py  # noqa
    except ImportError:
        return "no_model", None

    keras_path = os.path.join(PHASE2, "models", "model_v2.keras")
    if not os.path.exists(keras_path):
        return "no_model", None

    norm = np.load(os.path.join(PHASE2, "models", "norm_params_v2.npz"))
    v2_mean, v2_std = norm["mean"], norm["std"]

    with zipfile.ZipFile(keras_path) as z:
        with z.open("model.weights.h5") as f:
            with h5py.File(f, "r") as g:
                W1 = np.array(g["layers/dense/vars/0"])
                b1 = np.array(g["layers/dense/vars/1"])
                W2 = np.array(g["layers/dense_1/vars/0"])
                b2 = np.array(g["layers/dense_1/vars/1"])
                W3 = np.array(g["layers/dense_2/vars/0"])
                b3 = np.array(g["layers/dense_2/vars/1"])

    def relu(x):
        return np.maximum(x, 0)

    def predict_norm(feats_f32):
        z = (feats_f32 - v2_mean) / v2_std
        h1 = relu(z @ W1 + b1)
        h2 = relu(h1 @ W2 + b2)
        logits = h2 @ W3 + b3
        exps = np.exp(logits - logits.max())
        probs = exps / exps.sum()
        cls = int(probs.argmax())
        return cls, probs, float(probs[cls])

    return "numpy_mlp", predict_norm


def classify_track(lib, slot, tracker_buf, xb, yb, vb, mb, feats, qbuf,
                   backend, predict):
    """Export one track's history through the C path and run inference.

    Returns (class_id, confidence, n_present) or None on failure.
    """
    n_present = lib.tracker_export_history(tracker_buf, slot, xb, yb, vb, mb)
    if n_present < 1:
        return None
    rc = lib.feature_extract_target(xb, yb, vb, mb, HIST, feats)
    if rc != V2_DIM:
        return None

    if backend == "tflite":
        # Firmware-identical: C normalize + C quantize, then int8 invoke
        lib.feature_normalize_v2(feats)
        lib.feature_quantize_v2(feats, qbuf, V2_DIM)
        q = np.frombuffer(qbuf, dtype=np.int8)
        cls, probs, conf = predict(q)
    else:
        cls, probs, conf = predict(np.array(feats[:], dtype=np.float32))
    return cls, conf, n_present


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--frames", type=int, default=16000,
                        help="Total frames to process (default 16000 = "
                             "1000 windows x 16)")
    parser.add_argument("--fps", type=float, default=20.0,
                        help="Simulator frame rate (default 20 Hz)")
    parser.add_argument("--data", default="data/combined_windows.npz",
                        help="Window dataset to replay")
    parser.add_argument("--shuffle", action="store_true",
                        help="Shuffle the window order so all classes "
                             "are exercised even when the first windows "
                             "are all one class")
    parser.add_argument("--shuffle-seed", type=int, default=42)
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    print("== Loopback test (v2 per-target pipeline) ==")
    print(f"   frames={args.frames}  fps={args.fps}  data={args.data}")

    # ---- Load C DLL ----
    lib = load_dll()
    setup_dll_args(lib)
    frame_size = lib.radar_frame_size()
    print(f"   radar_parse.dll frame_size={frame_size} (expected 66)")
    assert frame_size == 66, "frame size mismatch"

    # ---- Load Python dataset ----
    tensors, classes = load_windows(args.data)
    print(f"   dataset: {tensors.shape}, classes={set(classes) if classes is not None else None}")
    n_windows = len(tensors)
    max_windows = max(1, args.frames // 16)
    if max_windows < n_windows:
        n_windows = max_windows

    if args.shuffle and classes is not None:
        rng = np.random.default_rng(args.shuffle_seed)
        order = rng.permutation(len(tensors))
        tensors = tensors[order]
        classes = classes[order]
        print(f"   shuffled (seed={args.shuffle_seed})")

    # ---- Load the v2 model ----
    backend, predict = load_v2_inference_model()
    if predict is None:
        print("   FATAL: no usable v2 model found.")
        print("          Expected tflite_runtime/tensorflow, or h5py for the "
              "NumPy fallback.")
        return 1
    print(f"   inference backend: {backend} (model_v2_int8.tflite / per-track)")

    # ---- Reusable C buffers ----
    tracker_buf = (ctypes.c_uint8 * TRACKER_BUF_SIZE)()
    xb = (ctypes.c_float * HIST)()
    yb = (ctypes.c_float * HIST)()
    vb = (ctypes.c_float * HIST)()
    mb = (ctypes.c_uint8 * HIST)()
    feats = (ctypes.c_float * V2_DIM)()
    qbuf = (ctypes.c_int8 * V2_DIM)()
    info = TrackInfoT()

    period_s = 1.0 / args.fps

    parsed_ok = 0
    parse_fail = 0
    features_ok = 0
    features_fail = 0
    subj_match = 0
    subj_mismatch = 0
    ghost_classifications = 0
    ghost_class_hist = [0] * NUM_CLASSES
    inf_ms_sum = 0.0
    inf_count = 0
    total_frames = 0
    last_tracks_json = []

    confusion = [[0] * NUM_CLASSES for _ in range(NUM_CLASSES)]

    while total_frames < max_windows * 16:
        for wi in range(n_windows):
            if total_frames >= max_windows * 16:
                break
            win = tensors[wi]
            cur_class_label = classes[wi] if classes is not None else None
            expected = CLASS_LABEL_TO_IDX.get(cur_class_label, -1)

            # Fresh tracker per window: each replayed window is an
            # independent 16-frame scene, matching how the training
            # samples were cut.
            lib.tracker_init(tracker_buf)

            for t in range(16):
                frame_targets = []
                for k in range(3):
                    d, sp, x, y = win[t, k]
                    if d == 0.0 and sp == 0.0 and x == 0.0 and y == 0.0:
                        continue
                    r_cm = int(round(d * 100.0))
                    v_cs = int(round(sp * 100.0))
                    x_cm = int(round(x * 100.0))
                    y_cm = int(round(y * 100.0))
                    angle_cdeg = int(round(math.degrees(math.atan2(y_cm, x_cm)) * 100)) if r_cm > 0 else 0
                    # Clamp only at the protocol field limits (int16/u16),
                    # NOT at an artificial detection envelope -- the
                    # training data contains trajectories well beyond
                    # 8 m, and clamping would distort the very features
                    # (extent, distance trend) the v2 model uses.
                    frame_targets.append(Target(
                        range_cm=max(0, min(65535, r_cm)),
                        speed_cm_s=max(-32767, min(32767, v_cs)),
                        angle_cdeg=max(-32767, min(32767, angle_cdeg)),
                        rcs=50,
                        flags=0x03 if abs(v_cs) > 5 else 0x01,
                        x_cm=max(-32767, min(32767, x_cm)),
                        y_cm=max(-32767, min(32767, y_cm)),
                    ))
                f = Frame(timestamp_ms=t * 50, targets=frame_targets)
                raw = encode_frame(f)

                out_targets = (ctypes.c_uint8 * (16 * 3))()
                out_ts = ctypes.c_uint32(0)
                n = lib.radar_parse_frame(raw, len(raw), out_targets,
                                          ctypes.byref(out_ts))
                if n < 0:
                    parse_fail += 1
                    if args.verbose:
                        print(f"  parse FAILED window={wi} frame={t}")
                    continue
                parsed_ok += 1

                # Build classless detections from the parsed bytes.
                # radar_target_t (packed): range u16@0, speed i16@2,
                # angle i16@4, rcs u8@6, flags u8@7, x i16@8, y i16@10.
                # Speed keeps its SIGN -- the v2 features use it
                # (sign_changes, slopes).
                raw_buf = bytes(out_targets[: n * 16])
                dets = (DetectionT * n)()
                for k in range(n):
                    speed, = struct.unpack_from("<h", raw_buf, k * 16 + 2)
                    x_cm, y_cm = struct.unpack_from("<hh", raw_buf,
                                                    k * 16 + 8)
                    dets[k].x = x_cm / 100.0
                    dets[k].y = y_cm / 100.0
                    dets[k].speed_mps = speed / 100.0
                    dets[k].class_id = -1
                    dets[k].class_conf = 0.0
                    dets[k].src_slot = k

                lib.tracker_step(tracker_buf, period_s, dets, n)
                total_frames += 1

            # ---- End of window: classify every published track ----
            # (The track's exported history now spans exactly this
            # window's 16 frame slots -- same shape as its training
            # samples. Deployment re-runs this every frame; once per
            # window keeps the accounting 1:1 with the labels.)
            for slot in range(16):
                if not lib.tracker_get_track_info(tracker_buf, slot,
                                                  ctypes.byref(info)):
                    continue
                if not info.published or info.hist_count < 1:
                    continue

                t0 = time.perf_counter()
                result = classify_track(lib, slot, tracker_buf,
                                        xb, yb, vb, mb, feats, qbuf,
                                        backend, predict)
                t1 = time.perf_counter()
                if result is None:
                    features_fail += 1
                    continue
                features_ok += 1
                inf_ms_sum += (t1 - t0) * 1000.0
                inf_count += 1

                cls, conf, n_present = result
                lib.tracker_set_class(tracker_buf, slot, cls, conf)

                if info.src_slot == 0 and expected >= 0:
                    # Subject track -- score against the window label
                    if cls == expected:
                        subj_match += 1
                    else:
                        subj_mismatch += 1
                        if args.verbose:
                            print(f"  mismatch window={wi} track={info.id}: "
                                  f"pred={CLASS_NAMES[cls]} ({conf:.2f}) "
                                  f"truth={cur_class_label} "
                                  f"present={n_present}/16")
                    confusion[expected][cls] += 1
                else:
                    # Ghost/reflection track -- informational only
                    ghost_classifications += 1
                    ghost_class_hist[cls] += 1

            # Snapshot published tracks for the /api/state sample
            snapshot = []
            for slot in range(16):
                if not lib.tracker_get_track_info(tracker_buf, slot,
                                                  ctypes.byref(info)):
                    continue
                if not info.published:
                    continue
                snapshot.append({
                    "id": int(info.id),
                    "src_slot": int(info.src_slot),
                    "class": CLASS_NAMES[info.class_id]
                             if info.class_id >= 0 else "pending",
                    "confidence": round(float(info.class_conf), 3),
                    "x": round(float(info.x), 2),
                    "y": round(float(info.y), 2),
                    "speed": round(float(info.speed_mps), 2),
                    "history": int(info.hist_count),
                })
            last_tracks_json = snapshot

    # ---- Summary ----
    print()
    print("== Loopback test summary (v2 per-target) ==")
    print(f"   frames parsed:        {parsed_ok} ok, {parse_fail} fail")
    print(f"   track inferences:     {features_ok} ok, {features_fail} fail")
    if inf_count > 0:
        print(f"   inference latency:    {inf_ms_sum / inf_count:.2f} ms avg "
              f"per track")
    n_subj = subj_match + subj_mismatch
    if n_subj > 0:
        print(f"   subject-track acc:    {subj_match}/{n_subj} "
              f"= {100.0 * subj_match / n_subj:.1f}%  "
              f"(src_slot==0 tracks vs window labels)")
    if ghost_classifications > 0:
        dist = ", ".join(f"{CLASS_NAMES[i]}={c}"
                         for i, c in enumerate(ghost_class_hist))
        print(f"   ghost-track preds:    {ghost_classifications} "
              f"(informational: {dist})")

    print()
    print("Subject-track confusion (rows=true, cols=pred):")
    print(f"          {' '.join(f'{n:>10}' for n in CLASS_NAMES)}")
    for i, n in enumerate(CLASS_NAMES):
        row = confusion[i]
        total = sum(row)
        if total == 0:
            print(f"  {n:>8} (no samples)")
            continue
        cells = " ".join(f"{c:>10}" for c in row)
        acc = 100.0 * row[i] / total
        print(f"  {n:>8} {cells}   acc={acc:.1f}% (n={total})")

    # ---- Sample /api/state JSON ----
    api_state = {
        "frame_count": parsed_ok,
        "infer_ms": inf_ms_sum / max(inf_count, 1),
        "free_heap": 0,
        "tracks": last_tracks_json[:5],
    }
    print()
    print("Sample /api/state (last window):")
    print(json.dumps(api_state, indent=2))

    ok = (parse_fail == 0 and features_fail == 0 and parsed_ok == total_frames)
    print()
    if ok:
        print("PASS: v2 per-target loopback pipeline successful.")
        return 0
    print("FAIL: see counts above.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
