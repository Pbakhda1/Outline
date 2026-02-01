// OUTLINE — Robust MVP (fixed analysis for stubborn viral clips)
// - Upload reference video (file)
// - Analyze frames reliably (seek + canplay + fallback)
// - Downscale frames (prevents 4K/1080 stalls)
// - Shows clear errors if codec/person detection fails
// - Live matching with webcam like Just Dance

const el = (id) => document.getElementById(id);

const refFile = el("refFile");
const videoUrl = el("videoUrl");
const btnAnalyze = el("btnAnalyze");
const btnReset = el("btnReset");

const refStatus = el("refStatus");
const anStatus  = el("anStatus");

const btnStartCam = el("btnStartCam");
const btnStopCam  = el("btnStopCam");

const difficulty = el("difficulty");
const fpsSelect  = el("fps");
const mirrorSel  = el("mirror");

const matchPct  = el("matchPct");
const matchHint = el("matchHint");
const overlayMsg = el("overlayMsg");

const refVideo = el("refVideo");
const camVideo = el("camVideo");
const outCanvas = el("outCanvas");
const ctx = outCanvas.getContext("2d");

el("yr").textContent = new Date().getFullYear();

let pose = null;
let poseReady = false;

let referenceSamples = []; // [{t, lm}]
let refDuration = 0;

let camStream = null;
let running = false;
let lastLiveLandmarks = null;
let lastRefLandmarks = null;

// ------------ UI helpers ------------
function setPill(pillEl, text, tone = "neutral") {
  pillEl.textContent = text;
  pillEl.style.borderColor =
    tone === "good" ? "rgba(56,217,150,.35)" :
    tone === "bad"  ? "rgba(255,107,107,.35)" :
    tone === "warn" ? "rgba(255,204,102,.35)" :
    "rgba(255,255,255,.08)";
}
function setOverlay(msg, tone="neutral") {
  overlayMsg.textContent = msg;
  overlayMsg.style.borderColor =
    tone === "good" ? "rgba(56,217,150,.35)" :
    tone === "bad"  ? "rgba(255,107,107,.35)" :
    tone === "warn" ? "rgba(255,204,102,.35)" :
    "rgba(255,255,255,.10)";
}
function clamp(n, a, b) { return Math.max(a, Math.min(b, n)); }
function resizeCanvasTo(w, h) { outCanvas.width = w; outCanvas.height = h; }
function drawBackdrop() {
  ctx.fillStyle = "rgba(0,0,0,1)";
  ctx.fillRect(0, 0, outCanvas.width, outCanvas.height);
}
function drawTextTopLeft(text) {
  ctx.save();
  ctx.fillStyle = "rgba(255,255,255,.9)";
  ctx.font = "700 18px ui-sans-serif, system-ui, -apple-system, Segoe UI, Roboto, Arial";
  ctx.fillText(text, 16, 28);
  ctx.restore();
}

// ------------ Pose settings ------------
function getThreshold() {
  const v = difficulty.value;
  if (v === "easy") return 0.12;
  if (v === "hard") return 0.07;
  return 0.095;
}
function getSampleFps() { return Number(fpsSelect.value); }
function mirrorOn() { return mirrorSel.value === "on"; }

// ------------ Skeleton draw ------------
function drawSkeleton(landmarks, color = "rgba(110,168,255,.95)", lineWidth = 7) {
  if (!landmarks || !landmarks.length) return;

  ctx.save();
  ctx.lineWidth = lineWidth;
  ctx.strokeStyle = color;
  ctx.globalAlpha = 0.95;

  const P = (i) => landmarks[i];
  const toXY = (p) => [p.x * outCanvas.width, p.y * outCanvas.height];

  const connect = (a, b) => {
    const pa = P(a), pb = P(b);
    if (!pa || !pb) return;
    const [ax, ay] = toXY(pa);
    const [bx, by] = toXY(pb);
    ctx.beginPath();
    ctx.moveTo(ax, ay);
    ctx.lineTo(bx, by);
    ctx.stroke();
  };

  connect(11, 12);
  connect(11, 23);
  connect(12, 24);
  connect(23, 24);

  connect(11, 13); connect(13, 15);
  connect(12, 14); connect(14, 16);

  connect(23, 25); connect(25, 27);
  connect(24, 26); connect(26, 28);

  connect(11, 0); connect(12, 0);

  ctx.restore();
}

// ------------ Similarity ------------
function poseDistance(lmA, lmB) {
  if (!lmA || !lmB || lmA.length !== lmB.length) return Infinity;
  const idx = [0, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28];

  let sum = 0, count = 0;
  for (const i of idx) {
    const a = lmA[i], b = lmB[i];
    if (!a || !b) continue;
    const dx = a.x - b.x;
    const dy = a.y - b.y;
    sum += Math.sqrt(dx*dx + dy*dy);
    count++;
  }
  return count ? (sum / count) : Infinity;
}
function scoreFromDistance(d) {
  const s = 1 - clamp(d / 0.20, 0, 1);
  return Math.round(s * 100);
}

// ------------ MediaPipe init ------------
async function initPose() {
  if (poseReady) return;

  pose = new Pose.Pose({
    locateFile: (file) => `https://cdn.jsdelivr.net/npm/@mediapipe/pose/${file}`
  });

  pose.setOptions({
    modelComplexity: 1,
    smoothLandmarks: true,
    enableSegmentation: false,
    minDetectionConfidence: 0.55,
    minTrackingConfidence: 0.55
  });

  pose.onResults((results) => { pose._lastResults = results; });

  // Warm up once to avoid “first call stall” in some browsers
  const warm = document.createElement("canvas");
  warm.width = 64; warm.height = 64;
  warm.getContext("2d").fillRect(0, 0, 64, 64);
  await pose.send({ image: warm });

  poseReady = true;
}

// ------------ Robust event waits ------------
function waitEvent(target, eventName, timeoutMs = 5000) {
  return new Promise((resolve, reject) => {
    const t = setTimeout(() => {
      cleanup();
      reject(new Error(`Timeout waiting for ${eventName}`));
    }, timeoutMs);

    const onEvent = () => { cleanup(); resolve(); };

    const cleanup = () => {
      clearTimeout(t);
      target.removeEventListener(eventName, onEvent);
    };

    target.addEventListener(eventName, onEvent, { once: true });
  });
}

async function ensureVideoReady(v) {
  // loadedmetadata gives duration + dimensions
  if (v.readyState < 1) await waitEvent(v, "loadedmetadata", 12000);

  // If duration is Infinity (some viral downloads), we still try, but warn
  if (!Number.isFinite(v.duration) || v.duration <= 0) {
    setPill(refStatus, "Reference: loaded (duration weird — codec likely)", "warn");
  }
}

// ------------ Reference loading ------------
refFile.addEventListener("change", () => {
  referenceSamples = [];
  lastRefLandmarks = null;

  const file = refFile.files?.[0];
  if (!file) {
    setPill(refStatus, "Reference: not loaded");
    btnAnalyze.disabled = true;
    return;
  }

  const url = URL.createObjectURL(file);
  refVideo.src = url;
  refVideo.loop = false;
  refVideo.muted = true;
  refVideo.playsInline = true;

  refVideo.onerror = () => {
    setPill(refStatus, "Reference: error decoding (unsupported codec)", "bad");
    setPill(anStatus, "Analysis: cannot start", "bad");
    setOverlay("This video codec may be unsupported. Convert to MP4 (H.264) 720p.", "bad");
    btnAnalyze.disabled = true;
  };

  refVideo.onloadedmetadata = () => {
    refDuration = refVideo.duration || 0;
    const w = refVideo.videoWidth || 0;
    const h = refVideo.videoHeight || 0;

    setPill(refStatus, `Reference: loaded (${isFinite(refDuration) ? refDuration.toFixed(1) : "?"}s, ${w}×${h})`, "good");
    setPill(anStatus, "Analysis: waiting");
    setOverlay("Ready to analyze.", "neutral");

    btnAnalyze.disabled = false;
    btnReset.disabled = false;
  };
});

btnReset.addEventListener("click", resetAll);

function resetAll() {
  stopCamera();

  referenceSamples = [];
  lastRefLandmarks = null;
  lastLiveLandmarks = null;
  refDuration = 0;

  refVideo.pause();
  refVideo.removeAttribute("src");
  refVideo.load();

  refFile.value = "";
  videoUrl.value = "";

  btnAnalyze.disabled = true;
  btnStartCam.disabled = true;
  btnStopCam.disabled = true;
  difficulty.disabled = true;
  fpsSelect.disabled = true;
  mirrorSel.disabled = true;

  matchPct.textContent = "—";
  matchHint.textContent = "Upload + analyze a reference first.";
  setOverlay("Waiting…");
  setPill(refStatus, "Reference: not loaded");
  setPill(anStatus, "Analysis: waiting");

  resizeCanvasTo(1280, 720);
  drawBackdrop();
  drawTextTopLeft("Outline — upload a reference video to begin");
}

// ------------ Analysis (fixed) ------------
btnAnalyze.addEventListener("click", async () => {
  await initPose();

  if (!refVideo.src) return;

  referenceSamples = [];
  lastRefLandmarks = null;

  btnAnalyze.disabled = true;
  setPill(anStatus, "Analysis: preparing…", "warn");
  setOverlay("Analyzing reference…", "warn");

  try {
    await ensureVideoReady(refVideo);

    // IMPORTANT: if video reports insane resolution, we still downscale analysis frames
    const result = await analyzeReferenceRobust();

    if (result.ok && referenceSamples.length > 0) {
      setPill(anStatus, `Analysis: done (${referenceSamples.length} samples)`, "good");
      setOverlay("Reference ready. Start camera to match.", "neutral");

      btnStartCam.disabled = false;
      difficulty.disabled = false;
      fpsSelect.disabled = false;
      mirrorSel.disabled = false;
      matchHint.textContent = "Start camera and match the outline.";
    } else {
      // show best possible reason
      const msg = result.reason || "No pose detected. Try a clearer clip (bright, full body).";
      setPill(anStatus, "Analysis: failed", "bad");
      setOverlay(msg, "bad");
      btnAnalyze.disabled = false;
    }
  } catch (err) {
    console.error(err);
    setPill(anStatus, "Analysis: error", "bad");
    setOverlay("Analysis crashed. Try converting video to MP4 (H.264) 720p.", "bad");
    btnAnalyze.disabled = false;
  }
});

async function analyzeReferenceRobust() {
  // Choose a safe duration
  let duration = refVideo.duration;
  if (!Number.isFinite(duration) || duration <= 0) duration = 15;
  refDuration = duration;

  // Downscale analysis to avoid stalls
  const MAX_W = 640;
  const vW = refVideo.videoWidth || 1280;
  const vH = refVideo.videoHeight || 720;
  const scale = Math.min(1, MAX_W / vW);
  const aW = Math.max(160, Math.round(vW * scale));
  const aH = Math.max(120, Math.round(vH * scale));

  // Display canvas for progress preview
  resizeCanvasTo(vW || 1280, vH || 720);

  const tempCanvas = document.createElement("canvas");
  tempCanvas.width = aW;
  tempCanvas.height = aH;
  const tctx = tempCanvas.getContext("2d");

  const fps = getSampleFps();
  const step = 1 / fps;

  const times = [];
  for (let t = 0; t < duration; t += step) times.push(t);

  const ANALYSIS_TIMEOUT_MS = 30000;
  const start = performance.now();

  refVideo.pause();

  let detectedCount = 0;
  let seekFailures = 0;

  // Some viral clips hate exact 0.0 seek; start slightly after 0
  const EPS = 0.001;

  for (let i = 0; i < times.length; i++) {
    if (performance.now() - start > ANALYSIS_TIMEOUT_MS) {
      return { ok: false, reason: "Timed out. This clip is heavy/unsupported. Convert to MP4 (H.264) 720p 30fps." };
    }

    const t = Math.min(duration - EPS, Math.max(0, times[i] + EPS));

    // Try fastSeek when available (more reliable)
    try {
      if (typeof refVideo.fastSeek === "function") refVideo.fastSeek(t);
      else refVideo.currentTime = t;

      await waitEvent(refVideo, "seeked", 3500);

      // After seeked, wait a moment for decoders to have frame data
      // canplay is more stable than loadeddata here
      if (refVideo.readyState < 2) {
        try { await waitEvent(refVideo, "canplay", 1500); } catch {}
      }
    } catch {
      seekFailures++;
      if (seekFailures > Math.ceil(times.length * 0.35)) {
        return { ok: false, reason: "This clip won’t seek correctly in your browser (common with TikTok downloads). Convert to MP4 (H.264) 720p." };
      }
      continue;
    }

    // Draw the frame to analysis canvas
    try {
      tctx.drawImage(refVideo, 0, 0, aW, aH);
    } catch {
      // drawImage can fail if video frame isn’t available yet
      continue;
    }

    // Run pose
    await pose.send({ image: tempCanvas });
    const lm = pose._lastResults?.poseLandmarks || null;

    if (lm && lm.length) {
      referenceSamples.push({ t, lm });
      lastRefLandmarks = lm;
      detectedCount++;
    }

    // Progress UI
    const pct = Math.round(((i + 1) / times.length) * 100);
    drawBackdrop();
    drawTextTopLeft(`Analyzing… ${pct}% (${i + 1}/${times.length})`);
    if (lastRefLandmarks) drawSkeleton(lastRefLandmarks, "rgba(110,168,255,.95)", 7);

    setPill(anStatus, `Analysis: running… ${pct}%`, "warn");
    setOverlay(`Analyzing… ${pct}%`, "warn");
  }

  // If we got almost no detections, it’s likely lighting/crop/person
  if (detectedCount === 0) {
    return { ok: false, reason: "No person detected in frames. Use a brighter clip with full body visible (head to feet) and less blur." };
  }

  // If we got only a few detections, warn about quality
  if (detectedCount < Math.max(5, Math.floor(times.length * 0.08))) {
    return { ok: false, reason: "Pose detected rarely. Clip may be too dark/cropped/fast. Try a clearer 10–20s clip or convert to 720p." };
  }

  return { ok: true };
}

// ------------ Live matching ------------
btnStartCam.addEventListener("click", async () => {
  await initPose();
  await startCamera();
});
btnStopCam.addEventListener("click", () => stopCamera());

async function startCamera() {
  if (!referenceSamples.length) return;

  try {
    camStream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: "user" },
      audio: false
    });

    camVideo.srcObject = camStream;
    await camVideo.play();

    const w = camVideo.videoWidth || 1280;
    const h = camVideo.videoHeight || 720;
    resizeCanvasTo(w, h);

    running = true;
    btnStartCam.disabled = true;
    btnStopCam.disabled = false;

    setOverlay("Live! Match the outline.", "neutral");

    const startTime = performance.now();

    const loop = async () => {
      if (!running) return;

      // Draw camera frame
      ctx.save();
      if (mirrorOn()) {
        ctx.translate(outCanvas.width, 0);
        ctx.scale(-1, 1);
      }
      ctx.drawImage(camVideo, 0, 0, outCanvas.width, outCanvas.height);
      ctx.restore();

      // Pose on camera frame
      await pose.send({ image: outCanvas });
      lastLiveLandmarks = pose._lastResults?.poseLandmarks || null;

      // Find reference sample for current time
      const elapsed = (performance.now() - startTime) / 1000;
      const tRef = refDuration > 0 ? (elapsed % refDuration) : 0;
      const ref = findClosestReference(tRef);
      lastRefLandmarks = ref?.lm || null;

      // Draw overlays
      if (lastRefLandmarks) drawSkeleton(lastRefLandmarks, "rgba(110,168,255,.95)", 7);
      if (lastLiveLandmarks) drawSkeleton(lastLiveLandmarks, "rgba(255,255,255,.95)", 5);

      // Score
      if (lastRefLandmarks && lastLiveLandmarks) {
        const d = poseDistance(lastRefLandmarks, lastLiveLandmarks);
        const score = scoreFromDistance(d);
        matchPct.textContent = `${score}%`;

        const ok = d <= getThreshold();
        if (ok) {
          setOverlay("Correct!", "good");
          matchPct.style.color = "rgba(56,217,150,.95)";
          matchHint.textContent = "Nice — keep going.";
        } else {
          setOverlay("Keep matching…", "neutral");
          matchPct.style.color = "rgba(232,238,252,.95)";
          matchHint.textContent = "Adjust arms/torso/legs to align.";
        }
      } else {
        matchPct.textContent = "—";
        matchHint.textContent = "Make sure your full body is visible & well-lit.";
        setOverlay("Looking for a person…", "warn");
      }

      requestAnimationFrame(loop);
    };

    loop();
  } catch (err) {
    console.error(err);
    setOverlay("Camera blocked. Allow camera permission and try again.", "bad");
  }
}

function stopCamera() {
  running = false;

  if (camVideo) {
    camVideo.pause();
    camVideo.srcObject = null;
  }
  if (camStream) {
    camStream.getTracks().forEach(t => t.stop());
    camStream = null;
  }

  btnStartCam.disabled = !referenceSamples.length;
  btnStopCam.disabled = true;

  setOverlay("Stopped. Start camera to match again.", "neutral");
}

function findClosestReference(t) {
  if (!referenceSamples.length) return null;

  let best = referenceSamples[0];
  let bestDiff = Math.abs(best.t - t);

  for (let i = 1; i < referenceSamples.length; i++) {
    const diff = Math.abs(referenceSamples[i].t - t);
    if (diff < bestDiff) {
      bestDiff = diff;
      best = referenceSamples[i];
    }
  }
  return best;
}

// ------------ init ------------
resizeCanvasTo(1280, 720);
drawBackdrop();
drawTextTopLeft("Outline — upload a reference video to begin");
