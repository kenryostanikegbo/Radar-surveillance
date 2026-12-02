#pragma once
// IMPORTANT: AP password is a demonstration default. Change it before public use.
#define RADAR_AP_SSID "RD03D-Surveillance"
#define RADAR_AP_PASSWORD "RadarDemo2468"

// Set to 1 only AFTER verifying your SD module's SPI pins/3.3 V logic.
#define RADAR_ENABLE_SD 0
// EXAMPLE GPIO ASSIGNMENTS ONLY. Verify against your physical board.
#define RADAR_SD_SCK 12
#define RADAR_SD_MISO 13
#define RADAR_SD_MOSI 11
#define RADAR_SD_CS 10
