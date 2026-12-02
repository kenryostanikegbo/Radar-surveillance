// Generated from dashboard_source/ assets; edit sources then regenerate this header.
#pragma once
#include <Arduino.h>
static const char DASHBOARD_HTML[] PROGMEM = R"RD03D(<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <title>Radar Surveillance Dashboard</title>
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <link rel="stylesheet" href="style.css">
</head>
<body>
  <header>
    <h1>RD-03D Live Radar</h1>
    <div class="status">
      <span>Wi-Fi: <span id="connection">Connecting</span></span>
      <span>Uptime: <span id="uptime">—</span>s</span>
      <span>FPS: <span id="fps">—</span></span>
      <span>Infer: <span id="infer-ms">—</span> ms</span>
      <span>Heap: <span id="heap">—</span> KB</span>
      <span>Frames: <span id="frame-count">0</span></span>
    </div>
  </header>
  <main>
    <section class="radar">
      <div class="scene-label">Scene: <strong id="scene-class">Waiting</strong> <span id="scene-confidence"></span> <small id="freshness"></small></div>
      <canvas id="radar-canvas" width="800" height="800"></canvas>
    </section>
    <aside class="tracks">
      <h2>Radar target slots</h2>
      <p class="explainer">IDs identify radar report slots, not persistent tracked identities. The classification applies to the entire 16-frame scene.</p>
      <p id="sd-status"></p>
      <a href="/api/log.csv" id="download" hidden>Download event log CSV</a>
      <ul id="tracks-list"></ul>
    </aside>
  </main>
  <script src="app.js"></script>
</body>
</html>
)RD03D";
static const char DASHBOARD_CSS[] PROGMEM = R"RD03D(body {
  margin: 0;
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
  background: #0c0d10;
  color: #e6e6e6;
}
header {
  background: #1a1d22;
  padding: 12px 20px;
  display: flex;
  justify-content: space-between;
  align-items: center;
  border-bottom: 1px solid #2c2f36;
}
header h1 { margin: 0; font-size: 18px; }
header .status { font-size: 13px; color: #999; }
header .status span { margin-left: 16px; }
main {
  display: grid;
  grid-template-columns: 1fr 320px;
  height: calc(100vh - 56px);
}
.radar {
  display: flex;
  align-items: center;
  justify-content: center;
  background: #0a0b0e;
}
.radar canvas {
  border: 1px solid #2c2f36;
  border-radius: 4px;
}
.tracks {
  background: #1a1d22;
  padding: 12px 16px;
  border-left: 1px solid #2c2f36;
  overflow-y: auto;
}
.tracks h2 { margin: 0 0 12px 0; font-size: 14px; color: #888; }
.tracks ul { list-style: none; padding: 0; margin: 0; }
.tracks li {
  background: #2c2f36;
  padding: 8px 10px;
  margin-bottom: 6px;
  border-radius: 4px;
  font-size: 13px;
}
.tracks li.human { border-left: 3px solid #4caf50; }
.tracks li.vehicle { border-left: 3px solid #2196f3; }
.tracks li.unknown { border-left: 3px solid #888; }
.tracks li.pending { opacity: 0.5; }
.tracks li .id { color: #888; font-size: 11px; }
.tracks li .conf { color: #4caf50; font-size: 11px; }

.radar { position: relative; }
.radar canvas { width: min(75vw,70vh); height: auto; max-height: 75vh; }
.scene-label { position:absolute; left:16px; top:14px; background:#1a1d22cc; padding:9px 14px; border:1px solid #2c2f36; border-radius:7px; }
.scene-label strong { color:#8ad2ff; }
.scene-label small { color:#f6bb63; margin-left:10px; }
.explainer { color:#aab0ba; font-size:12px; line-height:1.45; }
#sd-status { color:#aab0ba; font-size:12px; }
#download { color:#89cfff; font-size:13px; }
@media(max-width:850px) { header {display:block} header .status span{display:inline-block;margin:6px 8px 0 0} main{display:block;height:auto} .radar{min-height:65vw} .tracks{min-height:150px; border:none} }
)RD03D";
static const char DASHBOARD_JS[] PROGMEM = R"RD03D(/* Original radar canvas/dashboard adapted for real Stage 3 scene-level inference. */
const canvas = document.getElementById('radar-canvas');
const ctx = canvas.getContext('2d');
const rings = [1,2,3,4,5,6];
let current = null;
let busy = false;
async function poll() {
  if (busy) return;
  busy = true;
  try {
    const response = await fetch('/api/state', {cache:'no-store'});
    if (!response.ok) throw Error('HTTP '+response.status);
    current = await response.json();
    document.getElementById('connection').textContent = 'Connected';
    update(current);
  } catch(e) {
    document.getElementById('connection').textContent = 'Offline';
    document.getElementById('freshness').textContent = 'Connection lost';
  } finally { busy = false; }
}
function update(s) {
  const set=(id,val)=>document.getElementById(id).textContent=val;
  set('frame-count',s.frame_count);
  set('heap',Math.round(s.free_heap/1024));
  set('fps',s.fps.toFixed(1));
  set('uptime',Math.round(s.uptime_s));
  set('infer-ms', s.infer_ms===null?'—':s.infer_ms.toFixed(3));
  set('scene-class',s.scene.class);
  set('scene-confidence',s.scene.confidence===null?'':(s.scene.confidence*100).toFixed(1)+'%');
  set('freshness',s.radar_fresh?'':'STALE / NO RADAR');
  set('sd-status','microSD: '+s.sd.status);
  document.getElementById('download').hidden = !s.sd.ready;
  draw(s.targets, s.radar_fresh);
  const ul=document.getElementById('tracks-list'); ul.replaceChildren();
  for(const t of s.targets){
    const li=document.createElement('li');
    const title=document.createElement('strong'); title.textContent='Slot '+t.slot;
    const details=document.createElement('div');
    details.textContent=`X ${t.x.toFixed(2)}m, Y ${t.y.toFixed(2)}m, range ${t.distance.toFixed(2)}m, radial speed ${t.speed.toFixed(2)}m/s`;
    li.append(title,details);ul.appendChild(li);
  }
}
function draw(targets,fresh){
  const w=canvas.width,h=canvas.height,cx=w/2,cy=h-42;
  ctx.fillStyle='#0a0b0e';ctx.fillRect(0,0,w,h);
  const scale=Math.min(w/13,h/7); // max 6 m
  ctx.strokeStyle='#293541';ctx.lineWidth=1;
  for(const r of rings){ctx.beginPath();ctx.arc(cx,cy,r*scale,Math.PI,Math.PI*2);ctx.stroke();}
  ctx.beginPath();ctx.moveTo(cx,cy);ctx.lineTo(cx,12);ctx.stroke();
  ctx.fillStyle='#86c5e9';ctx.beginPath();ctx.arc(cx,cy,6,0,Math.PI*2);ctx.fill();
  if(!fresh) return;
  for(const t of targets){
    const x=cx+t.x*scale, y=cy-t.y*scale;
    ctx.fillStyle='#32c5a5';ctx.beginPath();ctx.arc(x,y,8,0,Math.PI*2);ctx.fill();
    ctx.fillStyle='#e8f7ff';ctx.font='16px sans-serif';ctx.fillText('Slot '+t.slot,x+12,y+5);
  }
}
setInterval(poll,300);poll();
)RD03D";
