#pragma once
#include <Arduino.h>
#include "radar_protocol.h"
struct RadarLiveTarget { bool valid; uint8_t slot; float x; float y; float speed; float distance; };
struct RadarLiveState {
 uint32_t frameCount;
 uint32_t invalidCount;
 uint32_t lastFrameMs;
 float fps;
 bool inferenceReady;
 int sceneClass; // -1 if unavailable
 float confidence;
 float inferenceMs;
 float scores[3];
 RadarLiveTarget targets[RADAR_MAX_TARGETS];
};
// Called from main's single Arduino loop (no concurrent access).
void servicesBegin();
void servicesLoop(const RadarLiveState& state);
