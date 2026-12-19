# Alert dispatcher

The alerts package delivers fall-detection JSONL events to console, sound, a local
JSONL log, a webhook, and optionally Telegram.

```powershell
python -m alerts.dispatch --config alerts.example.toml
python -m alerts.dispatch --config alerts.example.toml --test-alert
```

Pipe one event per line:

```json
{"ts":"2026-12-13T14:02:07Z","type":"fall_alert","p_fall":0.91,"streak":8,"source":"live"}
```

Supported event types are `fall_alert`, `alert_cleared`, `heartbeat`,
`system_offline`, and `system_back`.

When stdin closes, the dispatcher emits `system_offline` before exit. Recovery
emits `system_back` once, followed by the original fall alert with its original
source field.

Webhook, Telegram, and sound delivery run on a bounded background worker. `close()`
waits up to its flush timeout. Fall alerts are retained ahead of lower-priority
queued events when the queue is full.

Copy `alerts.example.toml` to `alerts.toml` for local use. Secret webhook and Telegram
values must be supplied through environment variables; `alerts.toml` is ignored and
must not contain tokens or URLs.

The watchdog sends one system-offline notification after the configured idle period
and a system-back notification when events resume. A fall alert is delivered once,
then suppressed for the cooldown period; suppressed fall alerts are still written
to the JSONL log.

This package is a research prototype and is not a certified medical or emergency
device. It must not be relied on for safety.
