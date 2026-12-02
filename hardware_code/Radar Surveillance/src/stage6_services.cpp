#include <Arduino.h>
#include <WiFi.h>
#include <WebServer.h>
#include <SPI.h>
#include <SD.h>
#include <math.h>
#include "stage6_services.h"
#include "stage6_config.h"
#include "dashboard_assets.h"

static WebServer server(80);
static RadarLiveState live = {};
static bool sdReady = false;
static bool serverReady = false;
static bool hasLastEvent = false;
static int lastEventClass = -3;
static int lastEventCount = -1;
static uint32_t lastLoggedAt = 0;
static int previousTargetCount = 0;

static bool fresh() { return live.lastFrameMs && (uint32_t)(millis()-live.lastFrameMs)<1500; }
static int targetCount() {
  if (!fresh()) return 0;
  int count=0;for(const auto &t:live.targets) if(t.valid) ++count;
  return count;
}
static const char* className() {
  if (!fresh() || !targetCount()) return "NO TARGET";
  if (!live.inferenceReady || live.sceneClass < 0 || live.sceneClass > 2) return "WAITING";
  static const char* names[]={"human","vehicle","unknown"};
  return names[live.sceneClass];
}

static void handleState() {
  // Fixed buffer avoids repeated String concatenation in the hot loop.
  char json[1500];
  size_t n=0;
  const bool active=fresh();
  const int count=targetCount();
  const bool usable=active && count && live.inferenceReady && live.sceneClass>=0 && live.sceneClass<3;
  n += snprintf(json+n,sizeof(json)-n,
    "{\"uptime_s\":%.2f,\"frame_count\":%lu,\"bad_frames\":%lu,\"free_heap\":%lu,\"fps\":%.2f,\"radar_fresh\":%s,\"target_count\":%d,\"infer_ms\":",
    millis()/1000.f,(unsigned long)live.frameCount,(unsigned long)live.invalidCount,
    (unsigned long)ESP.getFreeHeap(),live.fps,active?"true":"false",count);
  if(usable) n += snprintf(json+n,sizeof(json)-n,"%.3f",live.inferenceMs);
  else n += snprintf(json+n,sizeof(json)-n,"null");
  n += snprintf(json+n,sizeof(json)-n," ,\"scene\":{\"class\":\"%s\",\"confidence\":",className());
  if(usable) n += snprintf(json+n,sizeof(json)-n,"%.4f",live.confidence);
  else n += snprintf(json+n,sizeof(json)-n,"null");
  n += snprintf(json+n,sizeof(json)-n,"},\"sd\":{\"ready\":%s,\"status\":\"%s\"},\"targets\":[",sdReady?"true":"false",sdReady?"ready":(RADAR_ENABLE_SD?"unavailable":"disabled"));
  bool first=true;
  if(active) for(const auto &t:live.targets) if(t.valid){
    n+=snprintf(json+n,sizeof(json)-n,"%s{\"slot\":%u,\"x\":%.3f,\"y\":%.3f,\"speed\":%.3f,\"distance\":%.3f}",first?"":",",(unsigned)t.slot,t.x,t.y,t.speed,t.distance);
    first=false;
  }
  n+=snprintf(json+n,sizeof(json)-n,"]}");
  server.sendHeader("Cache-Control","no-store");
  server.send(200,"application/json",json);
}

static void handleLogDownload() {
  if(!sdReady) {server.send(503,"text/plain","microSD unavailable");return;}
#if RADAR_ENABLE_SD
  File f=SD.open("/events.csv",FILE_READ);
  if(!f) {server.send(404,"text/plain","No log yet");return;}
  server.sendHeader("Content-Disposition","attachment; filename=events.csv");
  server.streamFile(f,"text/csv");f.close();
#else
  server.send(503,"text/plain","microSD disabled");
#endif
}

void servicesBegin() {
  WiFi.mode(WIFI_AP);
  if(WiFi.softAP(RADAR_AP_SSID,RADAR_AP_PASSWORD)) {
    server.on("/",HTTP_GET,[]{server.send_P(200,"text/html",DASHBOARD_HTML);});
    server.on("/index.html",HTTP_GET,[]{server.send_P(200,"text/html",DASHBOARD_HTML);});
    server.on("/style.css",HTTP_GET,[]{server.send_P(200,"text/css",DASHBOARD_CSS);});
    server.on("/app.js",HTTP_GET,[]{server.send_P(200,"application/javascript",DASHBOARD_JS);});
    server.on("/api/state",HTTP_GET,handleState);
    server.on("/api/log.csv",HTTP_GET,handleLogDownload);
    server.onNotFound([]{server.send(404,"text/plain","Not found");});
    server.begin();serverReady=true;
    Serial.printf("Dashboard AP SSID: %s | http://%s/\n",RADAR_AP_SSID,WiFi.softAPIP().toString().c_str());
  } else Serial.println("Dashboard AP failed (radar + inference continue)");
#if RADAR_ENABLE_SD
  SPI.begin(RADAR_SD_SCK,RADAR_SD_MISO,RADAR_SD_MOSI,RADAR_SD_CS);
  sdReady=SD.begin(RADAR_SD_CS,SPI,4000000);
  if(sdReady) {
    if(!SD.exists("/events.csv")) {
      File f=SD.open("/events.csv",FILE_WRITE);
      if(f){ f.println("uptime_ms,frame_count,target_count,scene,confidence,inference_ms");f.close(); }
      else sdReady=false;
    }
    Serial.println(sdReady?"microSD log mounted":"microSD log initialization failed");
  } else Serial.println("microSD mount failed; continuing without logging");
#else
  Serial.println("microSD disabled in stage6_config.h");
#endif
}

static void logEventIfNeeded() {
#if RADAR_ENABLE_SD
  if(!sdReady || !live.lastFrameMs) return;
  int count=targetCount();
  int cls=(count && live.inferenceReady)?live.sceneClass:-1;
  // Log state transitions. Throttle frequent changes to reduce card writes.
  if(hasLastEvent && cls==lastEventClass && count==lastEventCount) return;
  if(hasLastEvent && millis()-lastLoggedAt<1000) return;
  File f=SD.open("/events.csv",FILE_APPEND);
  if(!f){sdReady=false;Serial.println("microSD write failed; logging stopped");return;}
  f.printf("%lu,%lu,%d,%s,%.4f,%.3f\n",(unsigned long)millis(),
    (unsigned long)live.frameCount,count,className(),live.confidence,live.inferenceMs);
  f.close();
  lastEventClass=cls;lastEventCount=count;hasLastEvent=true;lastLoggedAt=millis();
#endif
}

void servicesLoop(const RadarLiveState& state) {
  live=state;
  if(serverReady)server.handleClient();
  logEventIfNeeded();
}
