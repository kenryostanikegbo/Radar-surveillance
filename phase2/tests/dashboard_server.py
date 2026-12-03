"""
Local-PC dashboard. Runs the firmware dashboard HTML/JS/CSS at
http://127.0.0.1:8080 with live /api/state JSON powered by the same
v2 per-target pipeline as tests/loopback_test.py.

What you get:
    - The exact browser view the ESP32-S3 will serve over its softAP.
    - Open http://127.0.0.1:8080 in any browser (the script opens it
      for you on Windows).
    - PER-TARGET classification: every track is classified
      independently from its own 16-frame history by the C tracker in
      radar_parse.dll + the v2 INT8 model. A scene can therefore show
      a human AND a vehicle at the same time. Unclassified tracks
      (history still filling) show class "pending".
    - All C firmware logic (parser, tracker, feature extractor,
      normalization, quantization) is exercised via the DLL -- the
      same code the ESP32-S3 runs.

What it doesn't test:
    - The TFLite Micro inference on hardware (we use the tflite
      interpreter, or the NumPy MLP if TF is absent).
    - The actual Wi-Fi softAP network stack.

Usage:
    python tests/dashboard_server.py [--frames N] [--data FILE] [--shuffle]

The loop runs until --frames is reached, then idles with the final
state visible. Hit Ctrl-C to exit.
"""

import argparse
import ctypes
import json
import math
import os
import struct
import sys
import threading
import time
import webbrowser
from http.server import HTTPServer, BaseHTTPRequestHandler

HERE = os.path.dirname(os.path.abspath(__file__))
PHASE2 = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(PHASE2, "scripts"))
sys.path.insert(0, os.path.join(PHASE2, "tests"))

# Reuse the loopback harness's v2 pipeline pieces.
from loopback_test import (
    load_dll, setup_dll_args, load_v2_inference_model, classify_track,
    load_windows, DetectionT, TrackInfoT,
    CLASS_NAMES, CLASS_LABEL_TO_IDX, HIST, V2_DIM, TRACKER_BUF_SIZE,
)
from protocol_encode import Target, Frame, encode_frame
import numpy as np

DASHBOARD_DIR = os.path.join(PHASE2, "firmware", "main", "dashboard")


# ---- Shared state written by the loopback thread, read by the
# ---- HTTP handler. Single-element box with a lock.
class SharedState:
    def __init__(self):
        self.lock = threading.Lock()
        self.state = {
            "frame_count": 0,
            "infer_ms": 0.0,
            "free_heap": 0,
            "uptime_s": 0.0,
            "fps": 0.0,
            "tracks": [],
        }

    def update(self, **kwargs):
        with self.lock:
            self.state.update(kwargs)

    def snapshot(self):
        with self.lock:
            return dict(self.state)


def make_handler(state: SharedState):
    """Factory so the HTTP handler closes over the SharedState."""

    class Handler(BaseHTTPRequestHandler):
        # Quieter logging
        def log_message(self, fmt, *args):
            pass

        def do_GET(self):
            if self.path == "/" or self.path == "/index.html":
                self._serve_file("index.html", "text/html")
            elif self.path == "/app.js":
                self._serve_file("app.js", "application/javascript")
            elif self.path == "/style.css":
                self._serve_file("style.css", "text/css")
            elif self.path == "/api/state":
                body = json.dumps(state.snapshot()).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)
            elif self.path == "/api/health":
                s = state.snapshot()
                body = json.dumps({
                    "uptime_s": s["uptime_s"],
                    "fps": s["fps"],
                }).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)
            else:
                self.send_response(404)
                self.end_headers()

        def _serve_file(self, name, mime):
            path = os.path.join(DASHBOARD_DIR, name)
            try:
                with open(path, "rb") as f:
                    body = f.read()
            except FileNotFoundError:
                self.send_response(404)
                self.end_headers()
                return
            self.send_response(200)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

    return Handler


def run_loopback(state: SharedState, args):
    """Background loopback pipeline (v2 per-target). Updates `state`.

    Flow, per frame (this is the deployed firmware algorithm):
      1. encode -> C parse -> classless detections
      2. C tracker_step (appends each track's own history)
      3. every published track whose history spans a full 16-frame
         window (hist_count == 16, or age >= 16 frames for gappy
         tracks) is re-classified EVERY frame:
             tracker_export_history -> feature_extract_target ->
             feature_normalize_v2 -> feature_quantize_v2 -> v2 model
             -> tracker_set_class
      4. state is refreshed every frame; the dashboard shows "pending"
         for tracks still accumulating history.

    Accuracy is scored once per 16-frame window on the subject track
    (src_slot == 0), mirroring the loopback test's accounting.
    """
    lib = load_dll()
    setup_dll_args(lib)
    backend, predict = load_v2_inference_model()
    if predict is None:
        raise RuntimeError("no usable v2 model found")

    tensors, classes = load_windows(args.data)
    n_windows = len(tensors)
    if args.shuffle:
        rng = np.random.default_rng(args.shuffle_seed)
        order = rng.permutation(n_windows)
        tensors = tensors[order]
        classes = classes[order]

    tracker_buf = (ctypes.c_uint8 * TRACKER_BUF_SIZE)()
    lib.tracker_init(tracker_buf)

    xb = (ctypes.c_float * HIST)()
    yb = (ctypes.c_float * HIST)()
    vb = (ctypes.c_float * HIST)()
    mb = (ctypes.c_uint8 * HIST)()
    feats = (ctypes.c_float * V2_DIM)()
    qbuf = (ctypes.c_int8 * V2_DIM)()
    info = TrackInfoT()

    period_s = 1.0 / args.fps
    # A track may be classified once its history spans a full window:
    # either 16 recorded samples, or 16 frame-times since spawn
    # ((HIST-1)*dt -- a track spawned at step 1 is this old at step 16).
    # The age rule covers gappy tracks (e.g. unknown scenes where the
    # subject is only present ~60% of frames) whose ring never fills.
    classify_after_s = (HIST - 1) * period_s

    total_frames = 0
    window_iter = 0
    frames_in_window = 0
    parsed_ok = 0
    inferences = 0
    inf_ms_recent = 0.0
    scored = 0
    correct = 0
    pending_skipped = 0
    t_start = time.perf_counter()
    frames_recent = 0
    fps_window_start = t_start
    fps_recent = 0.0

    print(f"[loopback] backend={backend} (v2 per-track), dataset={args.data}, "
          f"frames={args.frames}, shuffle={args.shuffle}")
    print(f"[loopback] serving dashboard at http://127.0.0.1:{args.port}/")

    while True:
        if 0 < args.frames <= total_frames:
            break
        if window_iter >= n_windows:
            if args.frames > 0:
                break
            window_iter = 0
        win = tensors[window_iter]
        cur_class_label = classes[window_iter]
        expected = CLASS_LABEL_TO_IDX.get(cur_class_label, -1)
        window_iter += 1

        for t in range(16):
            if 0 < args.frames <= total_frames:
                break

            # ---- encode this frame ----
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
                # Clamp only at the protocol field limits (int16/u16) --
                # same rationale as tests/loopback_test.py: the training
                # data has trajectories beyond 8 m, and an artificial
                # envelope would distort the v2 features.
                frame_targets.append(Target(
                    range_cm=max(0, min(65535, r_cm)),
                    speed_cm_s=max(-32767, min(32767, v_cs)),
                    angle_cdeg=max(-32767, min(32767, angle_cdeg)),
                    rcs=50,
                    flags=0x03 if abs(v_cs) > 5 else 0x01,
                    x_cm=max(-32767, min(32767, x_cm)),
                    y_cm=max(-32767, min(32767, y_cm)),
                ))
            fr = Frame(timestamp_ms=t * 50, targets=frame_targets)
            raw = encode_frame(fr)

            # ---- C parse ----
            out_targets = (ctypes.c_uint8 * (16 * 3))()
            out_ts = ctypes.c_uint32(0)
            n = lib.radar_parse_frame(raw, len(raw), out_targets,
                                      ctypes.byref(out_ts))
            if n < 0:
                continue
            parsed_ok += 1

            # ---- classless detections (signed speed!) ----
            # radar_target_t (packed): range u16@0, speed i16@2,
            # angle i16@4, rcs u8@6, flags u8@7, x i16@8, y i16@10.
            raw_buf = bytes(out_targets[: n * 16])
            dets = (DetectionT * n)()
            for k in range(n):
                speed, = struct.unpack_from("<h", raw_buf, k * 16 + 2)
                x_cm, y_cm = struct.unpack_from("<hh", raw_buf, k * 16 + 8)
                dets[k].x = x_cm / 100.0
                dets[k].y = y_cm / 100.0
                dets[k].speed_mps = speed / 100.0
                dets[k].class_id = -1
                dets[k].class_conf = 0.0
                dets[k].src_slot = k

            # ---- C tracker step (histories appended inside) ----
            lib.tracker_step(tracker_buf, period_s, dets, n)
            total_frames += 1
            frames_in_window += 1
            frames_recent += 1

            # ---- per-track v2 classification ----
            for slot in range(16):
                if not lib.tracker_get_track_info(tracker_buf, slot,
                                                  ctypes.byref(info)):
                    continue
                if not info.published:
                    continue
                full_span = (info.hist_count >= HIST or
                             info.age_s >= classify_after_s)
                if not full_span:
                    continue

                t0 = time.perf_counter()
                result = classify_track(lib, slot, tracker_buf,
                                        xb, yb, vb, mb, feats, qbuf,
                                        backend, predict)
                dt_ms = (time.perf_counter() - t0) * 1000.0
                if result is None:
                    continue
                cls, conf, _ = result
                lib.tracker_set_class(tracker_buf, slot, cls, conf)
                inf_ms_recent = (inf_ms_recent * inferences + dt_ms) / \
                    (inferences + 1)
                inferences += 1

            # ---- end-of-window accuracy scoring ----
            if frames_in_window >= 16 and expected >= 0:
                frames_in_window = 0
                for slot in range(16):
                    if not lib.tracker_get_track_info(tracker_buf, slot,
                                                      ctypes.byref(info)):
                        continue
                    if not info.published or info.src_slot != 0:
                        continue
                    if info.class_id < 0:
                        pending_skipped += 1
                        continue
                    scored += 1
                    if info.class_id == expected:
                        correct += 1

            # ---- refresh shared state (every frame) ----
            now = time.perf_counter()
            if now - fps_window_start >= 1.0:
                fps_recent = frames_recent / (now - fps_window_start)
                fps_window_start = now
                frames_recent = 0

            tracks = []
            for slot in range(16):
                if not lib.tracker_get_track_info(tracker_buf, slot,
                                                  ctypes.byref(info)):
                    continue
                if not info.published:
                    continue
                tracks.append({
                    "id": int(info.id),
                    "class": CLASS_NAMES[info.class_id]
                             if info.class_id >= 0 else "pending",
                    "confidence": float(info.class_conf),
                    "x": float(info.x), "y": float(info.y),
                    "speed": float(info.speed_mps),
                    "age_s": float(info.age_s),
                    "published": True,
                    "hits": int(info.hit_count),
                    "history": int(info.hist_count),
                })
            state.update(
                frame_count=parsed_ok,
                infer_ms=inf_ms_recent,
                uptime_s=now - t_start,
                fps=fps_recent,
                tracks=tracks,
            )

            # Pace at the radar's frame rate for a steady stream
            elapsed = time.perf_counter() - now
            sleep_s = period_s - elapsed
            if sleep_s > 0:
                time.sleep(sleep_s)

    acc = 100.0 * correct / max(scored, 1)
    print(f"[loopback] DONE: {parsed_ok} frames parsed, {inferences} "
          f"per-track inferences, subject accuracy={acc:.1f}% "
          f"({correct}/{scored}, {pending_skipped} pending-skipped)")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--frames", type=int, default=0,
                   help="Total frames to process (0 = idle forever)")
    p.add_argument("--fps", type=float, default=20.0)
    p.add_argument("--data", default="data/combined_windows.npz")
    p.add_argument("--shuffle", action="store_true")
    p.add_argument("--shuffle-seed", type=int, default=42)
    p.add_argument("--port", type=int, default=8080,
                   help="HTTP port for the dashboard (default 8080)")
    p.add_argument("--no-browser", action="store_true",
                   help="Don't auto-open a browser tab")
    args = p.parse_args()

    state = SharedState()

    # HTTP server in its own daemon thread
    handler_cls = make_handler(state)
    httpd = HTTPServer(("127.0.0.1", args.port), handler_cls)
    server_thread = threading.Thread(target=httpd.serve_forever,
                                     daemon=True, name="httpd")
    server_thread.start()
    print(f"[dashboard] serving on http://127.0.0.1:{args.port}/")
    print(f"[dashboard]   GET /            -> firmware/main/dashboard/index.html")
    print(f"[dashboard]   GET /app.js      -> firmware/main/dashboard/app.js")
    print(f"[dashboard]   GET /style.css   -> firmware/main/dashboard/style.css")
    print(f"[dashboard]   GET /api/state   -> JSON, polled every 200 ms")
    print(f"[dashboard]   GET /api/health  -> JSON")

    if not args.no_browser:
        try:
            webbrowser.open(f"http://127.0.0.1:{args.port}/")
        except Exception:
            pass

    try:
        run_loopback(state, args)
        print("[dashboard] loopback finished. Press Ctrl-C to exit "
              "(the dashboard stays live with the final state).")
        while True:
            time.sleep(1.0)
    except KeyboardInterrupt:
        print("\n[dashboard] shutting down.")
    finally:
        httpd.shutdown()


if __name__ == "__main__":
    main()
