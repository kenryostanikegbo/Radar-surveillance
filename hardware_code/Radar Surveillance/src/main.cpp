// Stage 2: RD-03D native UART -> 16-frame window -> 72 features -> INT8 vector
// Arduino on ESP32-S3 / PlatformIO. Stage 3 runs real TFLite Micro inference.
#include <Arduino.h>
#include <math.h>
#include <string.h>
#include "radar_protocol.h"   // from phase2/firmware/
#include "feature_extract.h"  // from phase2/firmware/
#include "model_metadata.h"   // from phase2/models/
#include "inference_engine.h"
#include "stage6_services.h"

static constexpr int RADAR_RX = 16;
static constexpr int RADAR_TX = 17;
static constexpr uint32_t RADAR_BAUD = 256000;
static constexpr size_t NATIVE_FRAME_SIZE = 30;
static constexpr unsigned long REPORT_MS = 1000;

// RD-03D multi-target tracking command (send to sensor over UART1).
// This is a mode request, not proof that the sensor accepted the command.
static const uint8_t MULTI_TARGET_CMD[] = {
  0xFD, 0xFC, 0xFB, 0xFA,
  0x02, 0x00,
  0x90, 0x00,
  0x04, 0x03, 0x02, 0x01
};

static void enableMultiTargetMode() {
  const size_t sent = Serial1.write(MULTI_TARGET_CMD, sizeof(MULTI_TARGET_CMD));
  Serial1.flush(); // Wait for queued TX bytes to be sent.
  Serial.printf("Multi-target mode command: %u/%u bytes transmitted\n",
                (unsigned)sent, (unsigned)sizeof(MULTI_TARGET_CMD));
  Serial.println("Verify mode by observing two or three occupied slots.");
}

static uint8_t packet[NATIVE_FRAME_SIZE];
static size_t packetLen = 0;
static radar_target_t history[WINDOW_SIZE][RADAR_MAX_TARGETS] = {};
static uint8_t historyMask[WINDOW_SIZE][RADAR_MAX_TARGETS] = {};
static uint8_t historyHead = 0; // next write position
static uint8_t framesStored = 0;
static uint32_t validPacketCount = 0;
static uint32_t invalidPacketCount = 0;
static uint32_t previousReportCount = 0;
static uint32_t lastPacketAt = 0;
static uint8_t latestTargetCount = 0;
static bool modelReady = false;
static RadarLiveState liveState = {};
static uint32_t frameIntervalStart = 0;
static uint32_t frameIntervalCount = 0;

static uint16_t u16le(const uint8_t *p) {
  return (uint16_t)p[0] | ((uint16_t)p[1] << 8);
}

// RD-03D sign/magnitude convention (bit 15 set = positive).
static int16_t decodeRadarSigned(uint16_t v) {
  const int16_t magnitude = (int16_t)(v & 0x7FFFu);
  return (v & 0x8000u) ? magnitude : (int16_t)-magnitude;
}

static void decodeAndStore(const uint8_t *bytes) {
  // Clear the slot so absent targets are explicitly padded.
  memset(history[historyHead], 0, sizeof(history[historyHead]));
  memset(historyMask[historyHead], 0, sizeof(historyMask[historyHead]));
  latestTargetCount = 0;
  for (int i = 0; i < RADAR_MAX_TARGETS; ++i) liveState.targets[i].valid = false;

  for (int i = 0; i < RADAR_MAX_TARGETS; ++i) {
    const uint8_t *t = bytes + 4 + i * 8;
    bool empty = true;
    for (int k = 0; k < 8; ++k) {
      if (t[k] != 0) { empty = false; break; }
    }
    if (empty) continue;

    const int16_t x_mm = decodeRadarSigned(u16le(t));
    const int16_t y_mm = decodeRadarSigned(u16le(t + 2));
    const int16_t speed_cms = decodeRadarSigned(u16le(t + 4));
    const float xm = (float)x_mm / 1000.0f;
    const float ym = (float)y_mm / 1000.0f;

    // The existing C feature extractor expects x_cm and y_cm as int16_t.
    // Rounding to centimeters loses <5 mm precision; use the same policy
    // when comparing with a Python reference built from this input.
    radar_target_t &out = history[historyHead][i];
    out.x_cm = (int16_t)lroundf((float)x_mm / 10.0f);
    out.y_cm = (int16_t)lroundf((float)y_mm / 10.0f);
    out.speed_cm_s = speed_cms;
    out.range_cm = (uint16_t)lroundf(hypotf(xm, ym) * 100.0f);
    out.flags = 1;
    historyMask[historyHead][i] = 1;
    ++latestTargetCount;
    liveState.targets[i].valid = true;
    liveState.targets[i].slot = i + 1;
    liveState.targets[i].x = xm;
    liveState.targets[i].y = ym;
    liveState.targets[i].speed = speed_cms / 100.f;
    liveState.targets[i].distance = hypotf(xm, ym);
  }

  historyHead = (uint8_t)((historyHead + 1) % WINDOW_SIZE);
  if (framesStored < WINDOW_SIZE) ++framesStored;
  ++validPacketCount;
  lastPacketAt = millis();
  liveState.lastFrameMs = lastPacketAt;
  liveState.frameCount = validPacketCount;
  ++frameIntervalCount;
}

static bool headerPrefixOk() {
  static const uint8_t header[4] = {0xAA, 0xFF, 0x03, 0x00};
  const size_t n = packetLen < 4 ? packetLen : 4;
  return memcmp(packet, header, n) == 0;
}

static void consumeByte(uint8_t b) {
  packet[packetLen++] = b;
  while (packetLen > 0) {
    if (!headerPrefixOk()) {
      --packetLen;
      memmove(packet, packet + 1, packetLen);
      continue;
    }
    if (packetLen < NATIVE_FRAME_SIZE) return;
    if (packet[28] == 0x55 && packet[29] == 0xCC) {
      decodeAndStore(packet);
      packetLen = 0;
      return;
    }
    ++invalidPacketCount;
    liveState.invalidCount = invalidPacketCount;
    --packetLen;
    memmove(packet, packet + 1, packetLen);
  }
}

static void printStage2Features() {
  Serial.printf("\nFrames: %lu | New: %lu | Bad: %lu | Targets in latest: %u\n",
    (unsigned long)validPacketCount,
    (unsigned long)(validPacketCount - previousReportCount),
    (unsigned long)invalidPacketCount,
    (unsigned)latestTargetCount);
  previousReportCount = validPacketCount;

  if (framesStored < WINDOW_SIZE) {
    liveState.inferenceReady = false;
    Serial.printf("Buffering: %u/%u frames\n", framesStored, WINDOW_SIZE);
    return;
  }
  if (millis() - lastPacketAt > 1500) {
    liveState.inferenceReady = false;
    Serial.println("STALE: no recent radar frame. Skipping features.");
    return;
  }
  // Convert circular buffer into a chronological window, oldest first.
  static radar_target_t ordered[WINDOW_SIZE][RADAR_MAX_TARGETS];
  static uint8_t masks[WINDOW_SIZE][RADAR_MAX_TARGETS];
  uint32_t activeObservations = 0;
  for (int t = 0; t < WINDOW_SIZE; ++t) {
    const int src = (historyHead + t) % WINDOW_SIZE;
    memcpy(ordered[t], history[src], sizeof(ordered[t]));
    memcpy(masks[t], historyMask[src], sizeof(masks[t]));
    for (int k = 0; k < RADAR_MAX_TARGETS; ++k)
      activeObservations += masks[t][k] ? 1 : 0;
  }
  if (!activeObservations) {
    liveState.inferenceReady = false;
    Serial.println("NO TARGET: window contains no occupied slots. Skipping model input.");
    return;
  }

  float features[FEATURE_DIM];
  int8_t quantized[FEATURE_DIM];
  const int count = feature_extract_window(ordered, masks, features);
  if (count != FEATURE_DIM) {
    Serial.printf("Feature extraction failed: %d (expected %d)\n", count, FEATURE_DIM);
    return;
  }
  // Extractor returns RAW features. Normalize exactly once, then quantize.
  feature_normalize(features);
  feature_quantize(features, quantized, FEATURE_DIM);

  Serial.printf("Stage 2 OK: %d normalized features -> %d INT8 values\n",
                count, FEATURE_DIM);
  Serial.printf("Observed target slots across window: %lu / %u\n",
    (unsigned long)activeObservations, WINDOW_SIZE * RADAR_MAX_TARGETS);
  Serial.print("Normalized first 8: ");
  for (int i = 0; i < 8; ++i) Serial.printf("%.3f ", features[i]);
  Serial.println();
  Serial.print("Quantized first 8:  ");
  for (int i = 0; i < 8; ++i) Serial.printf("%d ", (int)quantized[i]);
  Serial.println();
  static bool modelReadyWarningPrinted = false;
  if (!modelReady) {
    liveState.inferenceReady = false;
    if (!modelReadyWarningPrinted) {
      Serial.println("TFLM model not initialized: check startup error; inference skipped.");
      modelReadyWarningPrinted = true;
    }
    return;
  }
  float probs[NUM_CLASSES] = {};
  int predictedClass = -1;
  uint32_t elapsedUs = 0;
  if (!inferencePredict(quantized, probs, &predictedClass, &elapsedUs)) {
    liveState.inferenceReady = false;
    Serial.println("TFLM inference FAILED");
    return;
  }
  liveState.inferenceReady = true;
  liveState.sceneClass = predictedClass;
  liveState.confidence = probs[predictedClass];
  liveState.inferenceMs = elapsedUs / 1000.f;
  for (int i = 0; i < NUM_CLASSES; ++i) liveState.scores[i] = probs[i];
  Serial.printf("TFLM SCENE prediction: %s | score=%.1f%% | runtime=%lu us\n",
                CLASS_NAMES[predictedClass],
                probs[predictedClass] * 100.f, (unsigned long)elapsedUs);
  Serial.printf("Scores: human=%.3f vehicle=%.3f unknown=%.3f\n",
                probs[0], probs[1], probs[2]);
  Serial.println("Note: one scene label per 16-frame window; not per-target classification.");
}

void setup() {
  Serial.begin(115200); // COM8 with native USB CDC settings
  delay(1500);
  Serial1.setRxBufferSize(2048);
  Serial1.begin(RADAR_BAUD, SERIAL_8N1, RADAR_RX, RADAR_TX);
  Serial.println("RD-03D Stage 3: live radar + 72 features + TFLite Micro");
  modelReady = inferenceBegin();
  Serial.printf("TFLite Micro initialization: %s\n", modelReady ? "OK" : "FAILED");
  Serial.println("Radar UART1 GPIO16 RX / GPIO17 TX at 256000 baud");
  delay(500); // Allow the independently powered radar to finish startup.
  enableMultiTargetMode();
  delay(200); // Allow mode switching before capturing inference windows.
  // Discard buffered responses/old measurements from the mode switch.
  while (Serial1.available()) (void)Serial1.read();
  Serial.println("Waiting for live radar frames...");
  servicesBegin();
}

void loop() {
  while (Serial1.available()) {
    const int b = Serial1.read();
    if (b >= 0) consumeByte((uint8_t)b);
  }
  static unsigned long lastReport = 0;
  if (millis() - frameIntervalStart >= 1000) {
    liveState.fps = frameIntervalCount * 1000.f / (millis() - frameIntervalStart);
    frameIntervalCount = 0;
    frameIntervalStart = millis();
  }
  servicesLoop(liveState);
  if (millis() - lastReport >= REPORT_MS) {
    lastReport = millis();
    printStage2Features();
  }
}
