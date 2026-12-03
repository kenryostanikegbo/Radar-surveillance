/* Lightweight alpha-beta tracker for radar detections.
 *
 * Designed for the ESP32-S3 firmware pipeline. For each radar frame
 * (up to MAX_TARGETS=3 detections), the tracker:
 *   - matches detections to existing tracks via nearest-neighbor on
 *     (x, y) within a gating radius;
 *   - updates the matched track with an alpha-beta filter;
 *   - creates new tracks for unmatched detections (with a cooldown
 *     before publishing);
 *   - drops tracks that have been unseen for > track_ttl_s.
 *
 * v2 per-target classification: each track keeps a history ring of its
 * own detections, tagged with the frame index they came from. Once
 * TRACKER_HIST frames of history exist, the pipeline exports the last
 * 16 frame-slots (mask = which frames had a detection), extracts the
 * 17 per-target features, and runs the v2 model -- assigning THAT
 * track its own class. detections no longer carry a class; the class
 * arrives via tracker_set_class().
 *
 * Each track carries: id, age_s, last_seen_s, x, y, v, class,
 * class_confidence. The dashboard reads tracks[] for rendering.
 */
#ifndef TRACKER_H
#define TRACKER_H

#include <stdint.h>
#include <stddef.h>

#define TRACKER_MAX_TRACKS    16
#define TRACKER_GATE_M        2.0f    /* matching gate (m) */
#define TRACKER_NEW_COOLDOWN  0.5f    /* ignore new tracks for this long */
#define TRACKER_TTL_S         1.0f    /* drop track if unseen > TTL */
#define TRACKER_ALPHA         0.7f    /* alpha-beta position gain */
#define TRACKER_BETA          0.5f    /* alpha-beta velocity gain */
#define TRACKER_HIST          16      /* per-track history ring length */

typedef struct {
    int     id;
    float   x, y;            /* metres */
    float   vx, vy;          /* m/s (estimated) */
    float   speed_mps;       /* magnitude */
    int     class_id;        /* 0..NUM_CLASSES-1; -1 = not yet classified */
    float   class_conf;      /* softmax probability */
    float   age_s;
    float   last_seen_s;
    int     hit_count;       /* consecutive frames matched (publishes >=3) */
    int     published;       /* 1 = visible to dashboard */
    int     active;
    /* --- v2 per-track history ring (appended on every match) --- */
    int     src_slot;        /* which input slot the track was spawned from */
    uint8_t hist_count;      /* min(total appends, TRACKER_HIST); "full" signal */
    uint16_t hist_total;     /* monotonic append counter; drives the ring
                              * write position so it keeps rotating after
                              * the ring fills (hist_count saturates) */
    uint16_t ht[TRACKER_HIST];       /* frame index of each stored sample */
    float   hx[TRACKER_HIST];        /* x, metres */
    float   hy[TRACKER_HIST];        /* y, metres */
    float   hv[TRACKER_HIST];        /* radial speed, m/s */
} track_t;

typedef struct {
    track_t tracks[TRACKER_MAX_TRACKS];
    int     n_tracks;
    int     next_id;
    float   now_s;           /* current time (seconds since boot) */
    uint32_t frame_idx;      /* monotonic frame counter (v2 history tags) */
} tracker_t;

typedef struct {
    float   x, y;            /* metres */
    float   speed_mps;       /* magnitude, m/s */
    int     class_id;        /* unused by tracker (v2 classifies per track) */
    float   class_conf;      /* unused by tracker */
    int     src_slot;        /* input slot this detection came from */
} detection_t;

/* Compact snapshot of one track for the host harness / dashboard JSON. */
typedef struct {
    int     id;
    int     active;
    int     published;
    float   x, y, speed_mps;
    int     class_id;        /* -1 = not yet classified */
    float   class_conf;
    float   age_s;
    int     hit_count;
    int     hist_count;
    int     src_slot;
} track_info_t;

void tracker_init(tracker_t *t);
void tracker_step(tracker_t *t, float dt_s,
                  const detection_t *dets, int n_dets);

/* Copy the public state of track `slot` into *out. Returns 1 if the
   track is active, 0 otherwise (out is still filled with zeros). */
int tracker_get_track_info(const tracker_t *t, int slot, track_info_t *out);

/* Export the track's last TRACKER_HIST frame-slots in chronological
   order (slot 0 = oldest frame). x/y/v and mask are caller buffers of
   at least TRACKER_HIST entries; mask[i] = 1 if the track had a
   detection in that frame slot, 0 for missed frames. Returns the
   number of present samples. */
int tracker_export_history(const tracker_t *t, int slot,
                           float *x, float *y, float *v, uint8_t *mask);

/* Write a classification result back onto a track (called by the
   inference stage after running the v2 model on the track's history). */
void tracker_set_class(tracker_t *t, int slot, int class_id, float conf);

#endif /* TRACKER_H */
