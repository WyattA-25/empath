/* ============================================================
   EMPATH — local vocal-tone analysis
   ============================================================
   WAV in → how it was SAID, not what was said. 100% local.

     POST /analyze   body: WAV bytes →
       { durationSec, voicedSec, energy, pitchHz, pitchVar,
         speechRate, arousal, label, flags }
     GET  /health

   v1 is prosodic-feature heuristics (RMS energy, autocorrelation
   pitch, syllable-rate proxy) — honest and fast, not a trained
   emotion model. It self-calibrates: a rolling baseline of YOUR
   normal speech (data/baseline.json) is what "calm" is measured
   against, so scores personalize over time.

   The API is the contract — a trained SER model (emotion2vec /
   wav2vec2 via ONNX) can replace the internals without breaking
   any consumer.
============================================================ */

import http from 'node:http';
import { readFileSync, writeFileSync, mkdirSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const CFG = JSON.parse(readFileSync(path.join(__dirname, 'config.json'), 'utf8'));
const DATA_DIR = path.join(__dirname, 'data');
const BASELINE_FILE = path.join(DATA_DIR, 'baseline.json');

// Rolling personal baseline — EMA of observed features. Seeds are typical
// conversational-speech values; they adapt to the actual speaker over time.
let baseline = { energy: 0.06, rate: 3.5, pitchVar: 25, samples: 0 };
try { baseline = JSON.parse(readFileSync(BASELINE_FILE, 'utf8')); } catch {}
function saveBaseline() {
  try { mkdirSync(DATA_DIR, { recursive: true }); writeFileSync(BASELINE_FILE, JSON.stringify(baseline)); } catch {}
}

/* ---------------- WAV parsing (16-bit PCM, mono or stereo) ---------------- */
function parseWav(buf) {
  if (buf.length < 44 || buf.toString('ascii', 0, 4) !== 'RIFF' || buf.toString('ascii', 8, 12) !== 'WAVE') {
    throw new Error('not a RIFF/WAVE file');
  }
  let pos = 12, fmt = null, data = null;
  while (pos + 8 <= buf.length) {
    const id = buf.toString('ascii', pos, pos + 4);
    const size = buf.readUInt32LE(pos + 4);
    if (id === 'fmt ') {
      fmt = {
        format: buf.readUInt16LE(pos + 8),
        channels: buf.readUInt16LE(pos + 10),
        sampleRate: buf.readUInt32LE(pos + 12),
        bits: buf.readUInt16LE(pos + 22),
      };
    } else if (id === 'data') {
      data = buf.subarray(pos + 8, pos + 8 + size);
    }
    pos += 8 + size + (size % 2);
  }
  if (!fmt || !data) throw new Error('missing fmt/data chunk');
  if (fmt.format !== 1 || fmt.bits !== 16) throw new Error(`unsupported WAV (need 16-bit PCM, got fmt ${fmt.format}/${fmt.bits}bit)`);

  const frames = Math.floor(data.length / 2 / fmt.channels);
  const samples = new Float32Array(frames);
  for (let i = 0; i < frames; i++) {
    let v = 0;
    for (let c = 0; c < fmt.channels; c++) v += data.readInt16LE((i * fmt.channels + c) * 2);
    samples[i] = v / fmt.channels / 32768;
  }
  return { samples, sampleRate: fmt.sampleRate };
}

/* ---------------- feature extraction ---------------- */
function analyze(samples, sr) {
  const frameLen = Math.round(sr * CFG.frameMs / 1000);
  const hop = Math.round(sr * CFG.hopMs / 1000);
  const nFrames = Math.max(0, Math.floor((samples.length - frameLen) / hop));
  if (nFrames < 4) throw new Error('audio too short');

  // Per-frame RMS energy.
  const rms = new Float32Array(nFrames);
  for (let f = 0; f < nFrames; f++) {
    let sum = 0;
    const off = f * hop;
    for (let i = 0; i < frameLen; i++) { const s = samples[off + i]; sum += s * s; }
    rms[f] = Math.sqrt(sum / frameLen);
  }
  const peakRms = Math.max(...rms);
  const voicedThresh = Math.max(0.008, peakRms * 0.18);   // adaptive noise gate
  const voiced = [];
  for (let f = 0; f < nFrames; f++) if (rms[f] > voicedThresh) voiced.push(f);
  if (voiced.length < 4) throw new Error('no speech detected');

  const energy = voiced.reduce((a, f) => a + rms[f], 0) / voiced.length;

  // Pitch (F0) by autocorrelation on a spread of voiced frames.
  const lagMin = Math.floor(sr / CFG.pitchMaxHz);
  const lagMax = Math.ceil(sr / CFG.pitchMinHz);
  const winLen = Math.min(Math.round(sr * 0.04), frameLen * 2);
  const pitches = [];
  const step = Math.max(1, Math.floor(voiced.length / 40));   // sample ≤40 frames for speed
  for (let vi = 0; vi < voiced.length; vi += step) {
    const off = voiced[vi] * hop;
    if (off + winLen + lagMax >= samples.length) continue;
    let bestLag = 0, bestCorr = 0, norm = 0;
    for (let i = 0; i < winLen; i++) norm += samples[off + i] * samples[off + i];
    if (norm < 1e-6) continue;
    for (let lag = lagMin; lag <= lagMax; lag++) {
      let corr = 0;
      for (let i = 0; i < winLen; i++) corr += samples[off + i] * samples[off + i + lag];
      if (corr > bestCorr) { bestCorr = corr; bestLag = lag; }
    }
    if (bestLag && bestCorr / norm > 0.35) pitches.push(sr / bestLag);   // confidence gate
  }
  pitches.sort((a, b) => a - b);
  const pitchHz = pitches.length ? pitches[Math.floor(pitches.length / 2)] : 0;
  const pitchMean = pitches.length ? pitches.reduce((a, b) => a + b, 0) / pitches.length : 0;
  const pitchVar = pitches.length > 3
    ? Math.sqrt(pitches.reduce((a, p) => a + (p - pitchMean) ** 2, 0) / pitches.length) : 0;

  // Speech rate proxy: syllable nuclei ≈ local maxima in the smoothed energy
  // envelope of voiced regions, per second of voiced time.
  let peaks = 0;
  for (let f = 1; f < nFrames - 1; f++) {
    if (rms[f] > voicedThresh && rms[f] > rms[f - 1] && rms[f] >= rms[f + 1] && rms[f] > energy * 0.7) peaks++;
  }
  const voicedSec = voiced.length * CFG.hopMs / 1000;
  const speechRate = peaks / Math.max(voicedSec, 0.25);

  return {
    durationSec: Number((samples.length / sr).toFixed(2)),
    voicedSec: Number(voicedSec.toFixed(2)),
    energy: Number(energy.toFixed(4)),
    pitchHz: Math.round(pitchHz),
    pitchVar: Number(pitchVar.toFixed(1)),
    speechRate: Number(speechRate.toFixed(2)),
  };
}

/* ---------------- scoring against the personal baseline ---------------- */
function score(f) {
  const rel = (v, base) => Math.max(0, Math.min(2, v / Math.max(base, 1e-6)));   // 1.0 = your normal
  const eN = rel(f.energy, baseline.energy);
  const rN = rel(f.speechRate, baseline.rate);
  const pN = rel(f.pitchVar, baseline.pitchVar);
  const w = CFG.weights;
  // 0.5 ≈ your everyday voice; >0.65 heightened; <0.35 flat/quiet.
  const arousal = Math.max(0, Math.min(1, (w.energy * eN + w.rate * rN + w.pitchVar * pN) / 2));

  const flags = [];
  if (eN > 1.45) flags.push('loud'); if (eN < 0.6) flags.push('quiet');
  if (rN > 1.4) flags.push('fast'); if (rN < 0.65) flags.push('slow');
  if (pN > 1.5) flags.push('animated');

  const label = arousal < 0.35 ? 'calm' : arousal < 0.65 ? 'neutral' : 'heightened';

  // Fold this sample into the rolling baseline (slowly — alpha in config).
  const a = CFG.baselineAlpha;
  baseline.energy = baseline.energy * (1 - a) + f.energy * a;
  baseline.rate = baseline.rate * (1 - a) + f.speechRate * a;
  baseline.pitchVar = baseline.pitchVar * (1 - a) + f.pitchVar * a;
  baseline.samples = (baseline.samples || 0) + 1;
  saveBaseline();

  return { arousal: Number(arousal.toFixed(2)), label, flags };
}

/* ---------------- HTTP server ---------------- */
const server = http.createServer(async (req, res) => {
  res.setHeader('Access-Control-Allow-Origin', '*');
  res.setHeader('Access-Control-Allow-Headers', 'Content-Type');
  if (req.method === 'OPTIONS') { res.writeHead(204); res.end(); return; }
  const url = new URL(req.url, 'http://x');
  const json = (code, obj) => { res.writeHead(code, { 'Content-Type': 'application/json' }); res.end(JSON.stringify(obj)); };

  if (req.method === 'GET' && url.pathname === '/health') {
    return json(200, { ok: true, service: 'empath', mode: 'prosodic-v1', baselineSamples: baseline.samples || 0 });
  }

  if (req.method === 'POST' && url.pathname === '/analyze') {
    const chunks = [];
    for await (const c of req) chunks.push(c);
    try {
      const { samples, sampleRate } = parseWav(Buffer.concat(chunks));
      const features = analyze(samples, sampleRate);
      const scored = score(features);
      console.log(`[EMPATH] ${features.durationSec}s → arousal ${scored.arousal} (${scored.label}${scored.flags.length ? ': ' + scored.flags.join(',') : ''})`);
      return json(200, { ...features, ...scored });
    } catch (err) {
      return json(400, { error: err.message });
    }
  }

  json(404, { error: 'not found' });
});

server.on('error', (e) => {
  if (e.code === 'EADDRINUSE') { console.error(`[EMPATH] port ${CFG.port} already in use — is Empath already running?`); process.exit(1); }
  throw e;
});
server.listen(CFG.port, () => {
  console.log(`[EMPATH] online — http://localhost:${CFG.port}  ·  mode: prosodic-v1  ·  baseline: ${baseline.samples || 0} samples`);
});
