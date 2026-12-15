# Live Detection & Alert Pipeline (`CSI -> live_detect -> alerts`)

End-to-end streaming pipeline connecting ESP32-S3 CSI capture (or saved/synthetic replay logs) to fall-detection inference and multi-channel alert dispatch.

> **Safety notice:** This pipeline is a research prototype and is not a certified medical or emergency device. It must not be relied on for safety.

## Chain Overview

```text
CSIReader (--port) / CSIReplay (--replay)
    │  64-tone LLTF amplitudes (12 null tones zeroed), 100 Hz causal resample
    │  gap > 100 ms resets buffers and active alert streak
    ▼
esp32_stream.live_detect (LiveFallDetector)
    │  rolling causal scalar z-score (100–500 frames), 30-frame window,
    │  StreamingFallTracker (window threshold 0.75, min streak 8, streak mean 0.85)
    │  emits: fall_alert (streak start), alert_cleared (streak end), heartbeat (every 5 s)
    ▼
alerts.dispatcher.AlertDispatcher (--alerts-config alerts.toml) + --events-out JSONL
       console, sound, local JSONL log, webhook (3 retries), Telegram, offline watchdog
```

If neither `--alerts-config` nor `--events-out` is passed, `esp32_stream.live_detect` keeps its legacy stdout `ALERT P(Fall)=...` behavior without initializing `AlertDispatcher`.

## Setup (Windows PowerShell)

Activate your virtual environment and copy the example alert config (never commit `alerts.toml` or secrets):

```powershell
.\.venv\Scripts\Activate.ps1
Copy-Item .\alerts.example.toml .\alerts.toml
```

If using webhook or Telegram channels in `alerts.toml`, set secrets via environment variables in PowerShell:

```powershell
$env:GLASSES_CSI_WEBHOOK_URL = "https://example.invalid/webhook"
$env:GLASSES_CSI_TELEGRAM_BOT_TOKEN = "<bot-token>"
$env:GLASSES_CSI_TELEGRAM_CHAT_ID = "<chat-id>"
```

Verify alert delivery channels with a single test alert:

```powershell
python -m alerts.dispatch --config .\alerts.toml --test-alert
```

## 1. Synthetic Replay Test (No Hardware Required)

Generate a synthetic `CSI_DATA` replay log (quiet -> ~1 s amplitude disturbance -> quiet, ~90 packets/s with timestamp jitter and missing packet IDs).

> **Note:** `tools/make_synthetic_replay.py` is for testing the `CSIReplay -> live_detect -> alerts` pipeline only. It does **not** represent a real fall or real Wi-Fi propagation.

```powershell
python tools\make_synthetic_replay.py --out .\synthetic_replay.log
```

Run `live_detect` over the replay log with alert dispatch and event logging (requires a PyTorch checkpoint at `checkpoints\esp32_fall_model.pth`, or pass `--checkpoint <path>`):

```powershell
python -m esp32_stream.live_detect --replay .\synthetic_replay.log --checkpoint .\checkpoints\esp32_fall_model.pth --alerts-config .\alerts.toml --events-out .\events.jsonl
```

## 2. Live ESP32-S3 Serial Stream

With the ESP32-S3 receiver connected (for example on `COM5` at `921600` baud):

```powershell
python -m esp32_stream.live_detect --port COM5 --baud 921600 --checkpoint .\checkpoints\esp32_fall_model.pth --alerts-config .\alerts.toml --events-out .\events.jsonl
```

Optional threshold and gap overrides:

```powershell
python -m esp32_stream.live_detect --port COM5 --baud 921600 --checkpoint .\checkpoints\esp32_fall_model.pth --window-threshold 0.80 --min-streak 8 --streak-mean-threshold 0.85 --max-gap-ms 100 --alerts-config .\alerts.toml
```

## 3. Running Tests (Windows PowerShell)

Run the synthetic replay and end-to-end pipeline tests (uses a stub detector + local `127.0.0.1` HTTP server, no real network; the real-detector quiet-part test runs when `checkpoints/*.pth` exists and skips otherwise):

```powershell
python -m pytest tests\test_synthetic_replay.py tests\test_live_detect_alerts.py
```

Run the full repository test suite:

```powershell
python -m pytest
```
