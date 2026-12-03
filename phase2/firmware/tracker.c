/* Alpha-beta tracker implementation. See tracker.h for design notes.
 *
 * Algorithm:
 *   1. Predict existing tracks forward by dt_s using their estimated velocity.
 *   2. For each detection in the new frame:
 *      a. Find the closest unmatched track within TRACKER_GATE_M.
 *      b. If matched: alpha-beta update on position + velocity, and
 *         append the detection to the track's history ring.
 *      c. If unmatched: spawn a new track (seed its history with the
 *         detection; publish gate still applies).
 *   3. Increment unseen counters; drop tracks past TRACKER_TTL_S.
 *
 * v2 per-target classification: tracks accumulate their own detection
 * history (tagged with a monotonic frame index so missed frames stay
 * visible as gaps), and the inference stage classifies each track
 * independently via tracker_export_history() +
 * feature_extract_target() + the v2 model + tracker_set_class().
 */
#include <math.h>
#include <string.h>
#include "tracker.h"

static float dist2(float ax, float ay, float bx, float by) {
    float dx = ax - bx, dy = ay - by;
    return dx * dx + dy * dy;
}

void tracker_init(tracker_t *t) {
    memset(t, 0, sizeof(*t));
    t->next_id = 1;
}

static int find_or_create_track(tracker_t *t) {
    for (int i = 0; i < TRACKER_MAX_TRACKS; i++) {
        if (!t->tracks[i].active) return i;
    }
    return -1;
}

/* Append one detection to a track's history ring. The physical ring
   holds the last TRACKER_HIST appends; frame indices let the exporter
   reconstruct which of the last 16 frame-times had a detection.
   The write position comes from hist_total, which never saturates --
   hist_count does, so using it for the position would pin every
   post-fill append to slot 0 and corrupt the ring. */
static void push_history(track_t *tk, uint32_t frame_idx,
                         float x, float y, float v) {
    int pos = tk->hist_total % TRACKER_HIST;
    tk->ht[pos] = (uint16_t)(frame_idx & 0xFFFFu);
    tk->hx[pos] = x;
    tk->hy[pos] = y;
    tk->hv[pos] = v;
    tk->hist_total++;
    if (tk->hist_count < TRACKER_HIST) tk->hist_count++;
}

void tracker_step(tracker_t *t, float dt_s,
                  const detection_t *dets, int n_dets)
{
    /* Advance time and age all tracks */
    t->now_s += dt_s;
    t->frame_idx++;
    for (int i = 0; i < TRACKER_MAX_TRACKS; i++) {
        if (!t->tracks[i].active) continue;
        t->tracks[i].age_s += dt_s;
        if (t->now_s - t->tracks[i].last_seen_s > TRACKER_TTL_S) {
            t->tracks[i].active = 0;
            t->tracks[i].published = 0;
        } else {
            /* Predict position forward */
            t->tracks[i].x  += t->tracks[i].vx * dt_s;
            t->tracks[i].y  += t->tracks[i].vy * dt_s;
        }
    }

    int det_matched[TRACKER_MAX_TRACKS] = {0};

    for (int d = 0; d < n_dets; d++) {
        const detection_t *det = &dets[d];
        float best_d2 = TRACKER_GATE_M * TRACKER_GATE_M;
        int best = -1;
        for (int i = 0; i < TRACKER_MAX_TRACKS; i++) {
            if (!t->tracks[i].active) continue;
            float d2 = dist2(det->x, det->y, t->tracks[i].x, t->tracks[i].y);
            if (d2 < best_d2) { best_d2 = d2; best = i; }
        }
        if (best >= 0) {
            track_t *tk = &t->tracks[best];
            /* alpha-beta update */
            float resid_x = det->x - tk->x;
            float resid_y = det->y - tk->y;
            tk->x  += TRACKER_ALPHA * resid_x;
            tk->y  += TRACKER_ALPHA * resid_y;
            tk->vx += (TRACKER_BETA / (dt_s > 1e-3f ? dt_s : 1e-3f)) * resid_x;
            tk->vy += (TRACKER_BETA / (dt_s > 1e-3f ? dt_s : 1e-3f)) * resid_y;
            tk->speed_mps = sqrtf(tk->vx * tk->vx + tk->vy * tk->vy);
            tk->last_seen_s = t->now_s;
            tk->hit_count++;
            /* Class is NOT copied from the detection -- the v2 pipeline
               classifies each track from its own history via
               tracker_set_class(). Until then class_id stays -1 (or the
               previous classification persists). */
            if (tk->hit_count >= 3) tk->published = 1;
            push_history(tk, t->frame_idx, det->x, det->y, det->speed_mps);
            det_matched[d] = 1;
        }
    }

    /* Spawn tracks for unmatched detections */
    for (int d = 0; d < n_dets; d++) {
        if (det_matched[d]) continue;
        int slot = find_or_create_track(t);
        if (slot < 0) continue;
        track_t *tk = &t->tracks[slot];
        tk->id = t->next_id++;
        tk->x = dets[d].x;
        tk->y = dets[d].y;
        tk->vx = tk->vy = 0.0f;
        tk->speed_mps = dets[d].speed_mps;
        tk->class_id = -1;      /* unclassified until the v2 model runs */
        tk->class_conf = 0.0f;
        tk->age_s = 0.0f;
        tk->last_seen_s = t->now_s;
        tk->hit_count = 0;
        tk->active = 1;
        tk->published = 0;
        tk->src_slot = dets[d].src_slot;
        tk->hist_count = 0;     /* slot may be reused -- reset ring */
        tk->hist_total = 0;
        push_history(tk, t->frame_idx, dets[d].x, dets[d].y, dets[d].speed_mps);
    }

    /* Count active tracks for the API. */
    int n = 0;
    for (int i = 0; i < TRACKER_MAX_TRACKS; i++)
        if (t->tracks[i].active) n++;
    t->n_tracks = n;
}

int tracker_get_track_info(const tracker_t *t, int slot, track_info_t *out) {
    memset(out, 0, sizeof(*out));
    if (slot < 0 || slot >= TRACKER_MAX_TRACKS) return 0;
    const track_t *tk = &t->tracks[slot];
    out->id         = tk->id;
    out->active     = tk->active;
    out->published  = tk->published;
    out->x          = tk->x;
    out->y          = tk->y;
    out->speed_mps  = tk->speed_mps;
    out->class_id   = tk->class_id;
    out->class_conf = tk->class_conf;
    out->age_s      = tk->age_s;
    out->hit_count  = tk->hit_count;
    out->hist_count = tk->hist_count;
    out->src_slot   = tk->src_slot;
    return tk->active;
}

int tracker_export_history(const tracker_t *t, int slot,
                           float *x, float *y, float *v, uint8_t *mask) {
    if (slot < 0 || slot >= TRACKER_MAX_TRACKS) return 0;
    const track_t *tk = &t->tracks[slot];

    for (int i = 0; i < TRACKER_HIST; i++) {
        x[i] = 0.0f; y[i] = 0.0f; v[i] = 0.0f; mask[i] = 0;
    }

    /* Window = frame indices [frame_idx-15 .. frame_idx]. ht stores
       frame_idx & 0xFFFF, so compare modulo 2^16 with a signed delta. */
    uint32_t end = t->frame_idx;
    uint32_t start = (end >= (uint32_t)TRACKER_HIST) ? end - TRACKER_HIST + 1 : 0;

    int n_phys = (tk->hist_count < TRACKER_HIST) ? tk->hist_count : TRACKER_HIST;
    int present = 0;
    for (int j = 0; j < n_phys; j++) {
        uint32_t ht = tk->ht[j];
        /* ht is (frame_idx mod 2^16); map back near the current window */
        int32_t delta = (int32_t)(ht - (uint16_t)(start & 0xFFFFu));
        if (delta < 0) continue;
        uint32_t frame = start + (uint32_t)delta;
        if (frame < start || frame > end) continue;
        int pos = (int)(frame - start);
        if (pos < 0 || pos >= TRACKER_HIST) continue;
        x[pos] = tk->hx[j];
        y[pos] = tk->hy[j];
        v[pos] = tk->hv[j];
        mask[pos] = 1;
        present++;
    }
    return present;
}

void tracker_set_class(tracker_t *t, int slot, int class_id, float conf) {
    if (slot < 0 || slot >= TRACKER_MAX_TRACKS) return;
    t->tracks[slot].class_id = class_id;
    t->tracks[slot].class_conf = conf;
}
