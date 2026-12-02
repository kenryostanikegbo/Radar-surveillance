
#include <Arduino.h>
#include <math.h>
#include <string.h>

// RD-03D UART connections
#define RADAR_RX 16
#define RADAR_TX 17
#define RADAR_BAUD 256000

#define FRAME_SIZE 30
#define MAX_TARGETS 3
#define DISPLAY_INTERVAL 500

const uint8_t HEADER[4] = {
    0xAA, 0xFF, 0x03, 0x00
};

uint8_t frameBuffer[FRAME_SIZE];
size_t bufferCount = 0;

unsigned long lastDisplay = 0;
unsigned long lastFrameTime = 0;

uint32_t validFrames = 0;
uint32_t invalidFrames = 0;

struct RadarTarget {
    bool detected;
    int16_t x_mm;
    int16_t y_mm;
    int16_t speed_cms;
    uint16_t resolution_mm;
    float distance_m;
    float angle_deg;
};

RadarTarget targets[MAX_TARGETS];

// Read a 16-bit little-endian value
uint16_t readU16(const uint8_t *p) {
    return (uint16_t)p[0] |
           ((uint16_t)p[1] << 8);
}


const uint8_t MULTI_TARGET_CMD[12] = {
    0xFD, 0xFC, 0xFB, 0xFA,
    0x02, 0x00,
    0x90, 0x00,
    0x04, 0x03, 0x02, 0x01
};

void enableMultiTargetMode() {
    Serial1.write(MULTI_TARGET_CMD,
                  sizeof(MULTI_TARGET_CMD));

    Serial1.flush();

    Serial.println(
        "Multi-target mode command sent"
    );
}


// RD-03D sign encoding:
// Bit 15 set: positive
// Bit 15 clear: negative
int16_t decodeSigned(uint16_t raw) {
    int16_t magnitude = raw & 0x7FFF;

    return (raw & 0x8000)
        ? magnitude
        : -magnitude;
}

// Decode one complete 30-byte radar frame
void decodeFrame(const uint8_t *frame) {

    for (int i = 0; i < MAX_TARGETS; i++) {

        int offset = 4 + (i * 8);
        const uint8_t *p = frame + offset;

        // Empty target slot = 8 zero bytes
        bool empty = true;

        for (int j = 0; j < 8; j++) {
            if (p[j] != 0) {
                empty = false;
                break;
            }
        }

        RadarTarget &t = targets[i];

        t.detected = !empty;

        if (empty) {
            t.x_mm = 0;
            t.y_mm = 0;
            t.speed_cms = 0;
            t.resolution_mm = 0;
            t.distance_m = 0;
            t.angle_deg = 0;
            continue;
        }

        uint16_t rawX = readU16(p);
        uint16_t rawY = readU16(p + 2);
        uint16_t rawSpeed = readU16(p + 4);

        t.x_mm = decodeSigned(rawX);
        t.y_mm = decodeSigned(rawY);
        t.speed_cms = decodeSigned(rawSpeed);
        t.resolution_mm = readU16(p + 6);

        // Convert coordinates to meters
        float x = t.x_mm / 1000.0f;
        float y = t.y_mm / 1000.0f;

        t.distance_m = sqrtf(x*x + y*y);

        // Angle relative to radar forward axis
        t.angle_deg =
            atan2f(x, y) * 180.0f / PI;
    }

    validFrames++;
    lastFrameTime = millis();
}

// Synchronize with incoming radar frames
void processRadarByte(uint8_t b) {

    // Append byte
    frameBuffer[bufferCount++] = b;

    // Search for a complete frame
    while (bufferCount > 0) {

        // Validate the header progressively
        size_t headerBytes =
            bufferCount < 4 ? bufferCount : 4;

        if (memcmp(frameBuffer,
                   HEADER,
                   headerBytes) != 0) {

            memmove(frameBuffer,
                    frameBuffer + 1,
                    --bufferCount);
            continue;
        }

        // Wait until 30 bytes are available
        if (bufferCount < FRAME_SIZE) {
            return;
        }

        // Check footer
        if (frameBuffer[28] == 0x55 &&
            frameBuffer[29] == 0xCC) {

            decodeFrame(frameBuffer);
            bufferCount = 0;
            return;
        }

        // Invalid frame: shift one byte
        invalidFrames++;

        memmove(frameBuffer,
                frameBuffer + 1,
                --bufferCount);
    }
}

void printTargets() {

    Serial.println();
    Serial.println("========== RD-03D RADAR ==========");

    Serial.printf("Valid frames: %lu\n",
                  (unsigned long)validFrames);

    Serial.printf("Invalid frames: %lu\n",
                  (unsigned long)invalidFrames);

    // Never display stale detections
    if (validFrames == 0 ||
        millis() - lastFrameTime > 1000) {

        Serial.println("Waiting for valid radar frames...");
        Serial.println("==================================");
        return;
    }

    int targetCount = 0;

    for (int i = 0; i < MAX_TARGETS; i++) {
        if (targets[i].detected) {
            targetCount++;
        }
    }

    Serial.printf("Targets detected: %d\n",
                  targetCount);

    if (targetCount == 0) {
        Serial.println("No targets detected.");
    }

    for (int i = 0; i < MAX_TARGETS; i++) {

        RadarTarget &t = targets[i];

        if (!t.detected) {
            continue;
        }

        Serial.printf("\nTarget slot %d:\n", i + 1);

        Serial.printf("  X Position : %.2f m\n",
                      t.x_mm / 1000.0f);

        Serial.printf("  Y Position : %.2f m\n",
                      t.y_mm / 1000.0f);

        Serial.printf("  Distance   : %.2f m\n",
                      t.distance_m);

        Serial.printf("  Speed      : %.2f m/s\n",
                      t.speed_cms / 100.0f);

        Serial.printf("  Angle      : %.1f deg\n",
                      t.angle_deg);

        Serial.printf("  Resolution : %u mm\n",
                      t.resolution_mm);

        if (t.speed_cms < 0) {
            Serial.println("  Motion     : Approaching");
        }
        else if (t.speed_cms > 0) {
            Serial.println("  Motion     : Moving away");
        }
        else {
            Serial.println("  Motion     : No radial motion");
        }
    }

    Serial.println("==================================");
}

void setup() {

    Serial.begin(115200);
    delay(2000);

    Serial1.setRxBufferSize(2048);

    Serial1.begin(
        RADAR_BAUD,
        SERIAL_8N1,
        RADAR_RX,
        RADAR_TX
    );

    // Allow radar initialization to settle
    delay(500);

    // Request multi-target detection
    enableMultiTargetMode();

    delay(200);

    Serial.println("RD-03D Multi-Target Decoder");
    Serial.println("ESP32-S3 radar initialization complete");
    Serial.println("UART: GPIO16 RX / GPIO17 TX");
    Serial.println("Radar baud rate: 256000");
}

void loop() {

    // Read real radar data
    while (Serial1.available() > 0) {
        int b = Serial1.read();

        if (b >= 0) {
            processRadarByte((uint8_t)b);
        }
    }

    // Print at a controlled rate
    if (millis() - lastDisplay >= DISPLAY_INTERVAL) {
        lastDisplay = millis();
        printTargets();
    }
}
