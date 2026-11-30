# Height Estimator

A Streamlit app that estimates a person's height from a camera photo using a **reference-object scale method** (not AI guessing).

## Method Overview

1. **Place a known-size object** (credit card, A4 paper) on the floor at your feet, against the wall you're standing against
2. **Take a full-body photo** with the camera level
3. **Mark 4 points** on the photo: two ends of the reference object, crown of head, sole of foot
4. **Compute scale** = known_length_mm / reference_pixel_length
5. **Estimate height** = body_pixel_height × scale

**MediaPipe Pose** is used only for validation (body visibility, posture, camera level) — **not** for height measurement, because it lacks a "crown of head" landmark.

## Quick Start

```bash
# Create virtual environment
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Run app
streamlit run app.py
```

Open http://localhost:8501 in your browser.

## Mobile Testing (HTTPS Required)

Camera access on phones **requires HTTPS** (or localhost). Options:

### Option 1: ngrok (easiest)
```bash
# Terminal 1: Run Streamlit
streamlit run app.py --server.port 8501

# Terminal 2: Start tunnel
ngrok http 8501
```
Use the `https://*.ngrok-free.app` URL on your phone.

### Option 2: cloudflared
```bash
cloudflared tunnel --url http://localhost:8501
```

### Option 3: Local TLS certificates (mkcert)
```bash
# Install mkcert
brew install mkcert  # macOS
# or: choco install mkcert  # Windows

# Create local CA and cert
mkcert -install
mkcert localhost 127.0.0.1 ::1

# Run Streamlit with TLS
streamlit run app.py \
  --server.sslCertFile=localhost+2.pem \
  --server.sslKeyFile=localhost+2-key.pem
```
Access at `https://localhost:8501` (accept browser warning).

## Camera Selection Notes

- **Rear camera** (`facingMode: "environment"`) is default — better for full-body
- **Front camera** (`facingMode: "user"`) available as fallback
- `facingMode` is a **hint**, not a guarantee — browser/OS decides
- Desktop browsers usually expose only one camera
- iOS Safari may ignore `facingMode` or require user gesture first

## Reference Objects

| Object | Dimensions | Use |
|--------|------------|-----|
| ISO ID-1 Card | 85.60 × 53.98 mm | Credit/debit card, place horizontally at feet |
| A4 Paper (portrait) | 210 × 297 mm | Place vertically at feet |
| A4 Paper (landscape) | 297 × 210 mm | Place horizontally at feet |
| Custom | Your measurements | Enter manually |

## Photo Requirements Checklist

- [ ] Stand **against a wall** (reference and body same depth plane)
- [ ] Reference object **flat on floor**, touching wall at foot level
- [ ] **Full body in frame** — head to feet with margins
- [ ] **Camera level** — not tilted up/down
- [ ] **Stand upright** — no slouching or leaning
- [ ] **Barefoot or thin socks** — shoes add 10–40 mm
- [ ] **Good, even lighting** — no strong shadows
- [ ] **Plain background** — helps pose detection

## Limitations & Error Sources

| Source | Typical Error | Mitigation |
|--------|---------------|------------|
| Camera tilt (5°) | ~0.4% (~7 mm) | Use level, check pose validation |
| Reference not coplanar | 1–10% | Place card flat against wall at feet |
| Click precision (±1 px) | 1–4 mm | Zoom in, click carefully |
| Footwear | 10–40 mm | Remove shoes |
| Posture (slouch) | 10–30 mm | Stand tall |
| Perspective (wide angle) | 1–3% | Stand farther, zoom in |
| No crown landmark (MediaPipe) | N/A | Manual click required |

**This is an estimate, not a validated measurement.** For medical/official use, use a stadiometer.

## Privacy

- Images stay in **browser session memory only** (`st.session_state`)
- No disk writes or network uploads unless `config.allow_image_save` / `allow_image_upload` enabled
- If Streamlit server is **remote**, camera frames stream to that server — "local" only when server runs on your machine

## Architecture

```
app.py          # Streamlit UI only (5 steps: home → camera → review → mark → result)
camera.py       # WebRTC capture + fallback, thread-safe frame holder
validation.py   # MediaPipe Pose validation → quality checks
estimator.py    # Pure functions: reference scale, height calc, quality checks
units.py        # Height conversions (mm, cm, m, ft/in)
config.py       # Privacy flags, reference objects, settings
```

## Testing

```bash
# Run estimator unit tests
python -m pytest tests/test_estimator.py -v
```

## Dependencies (pinned)

See `requirements.txt`. Key packages:
- `streamlit-webrtc` — WebRTC camera with camera selection
- `streamlit-image-coordinates` — Click-to-mark on images
- `mediapipe` — Pose detection for validation
- `aiortc`/`av` — WebRTC backend

## License

MIT