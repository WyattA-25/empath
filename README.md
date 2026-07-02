# EMPATH

Local vocal-tone analysis. WAV in → *how it was said*, not what was said.
No cloud, no telemetry.

Mimics the Hume AI idea — detect urgency/agitation/calm from the voice — with
an honest, fast **prosodic-heuristics v1**: RMS energy, autocorrelation pitch
(F0 + variance), and a syllable-rate proxy, scored against a **rolling
personal baseline** so "heightened" means *heightened for you*, not for some
dataset average.

## Run

```
npm start        # → http://localhost:8094   (Node 18+, no dependencies)
```

## API

### `POST /analyze` — body: WAV bytes (16-bit PCM, mono or stereo, any rate)
```json
{
  "durationSec": 3.1, "voicedSec": 2.4,
  "energy": 0.081, "pitchHz": 128, "pitchVar": 31.2, "speechRate": 4.7,
  "arousal": 0.71, "label": "heightened", "flags": ["fast", "loud"]
}
```
- `arousal` 0–1 · `label`: calm / neutral / heightened
- `flags`: loud, quiet, fast, slow, animated

### `GET /health`
`{ ok, mode: "prosodic-v1", baselineSamples }`

## Self-calibration

Every analyzed clip nudges `data/baseline.json` (slow EMA). The first few
dozen samples calibrate what YOUR normal energy/pace/pitch-variance are;
scores get more personal the more it hears you. Delete the file to reset.

## Honest limits & upgrade path

This is **not** a trained emotion model — it reads arousal (intensity), not
valence (happy vs. angry both read "heightened"). The API is the contract:
swapping the internals for a trained SER model (emotion2vec / wav2vec2 via
ONNX Runtime) is a drop-in change on the roadmap.

Consumers: A.V.I.S. (adapts tone/brevity when you sound rushed), or anything
that can POST a WAV.
