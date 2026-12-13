import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from alerts.dispatcher import AlertDispatcher


def event(event_type="fall_alert", source="test"):
    return {
        "ts": "2026-12-13T14:02:07Z",
        "type": event_type,
        "p_fall": 0.91,
        "streak": 8,
        "source": source,
    }


def test_cooldown_suppresses_channel_but_logs_suppressed_fall(tmp_path, monkeypatch, capsys):
    log_path = tmp_path / "alerts.jsonl"
    now = [100.0]
    dispatcher = AlertDispatcher(
        {
            "cooldown": {"seconds": 60},
            "watchdog": {"seconds": 30},
            "channels": {
                "console": {"enabled": True},
                "log": {"enabled": True, "path": str(log_path)},
            },
        },
        clock=lambda: now[0],
    )

    dispatcher.notify(event())
    now[0] += 30
    dispatcher.notify(event())

    lines = log_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    assert json.loads(lines[0])["type"] == "fall_alert"
    assert json.loads(lines[1])["type"] == "fall_alert"
    assert json.loads(capsys.readouterr().out)["type"] == "fall_alert"


def test_watchdog_fires_once_and_recovers(tmp_path):
    log_path = tmp_path / "alerts.jsonl"
    now = [0.0]
    dispatcher = AlertDispatcher(
        {
            "watchdog": {"seconds": 30},
            "channels": {"log": {"enabled": True, "path": str(log_path)}},
        },
        clock=lambda: now[0],
    )

    now[0] = 31
    assert dispatcher.check_watchdog()["source"] == "SYSTEM OFFLINE"
    assert dispatcher.check_watchdog() is None

    dispatcher.notify(event("heartbeat", "live"))
    lines = [
        json.loads(line)
        for line in log_path.read_text(encoding="utf-8").splitlines()
    ]
    assert lines[0]["source"] == "SYSTEM OFFLINE"
    assert any(line["source"] == "SYSTEM BACK" for line in lines)


def test_failing_channel_does_not_stop_log(tmp_path, monkeypatch):
    log_path = tmp_path / "alerts.jsonl"
    dispatcher = AlertDispatcher(
        {
            "channels": {
                "console": {"enabled": True},
                "log": {"enabled": True, "path": str(log_path)},
            }
        }
    )
    monkeypatch.setattr(dispatcher, "_console", lambda _: (_ for _ in ()).throw(RuntimeError("console failed")))

    dispatcher.notify(event())

    assert log_path.is_file()
    assert json.loads(log_path.read_text(encoding="utf-8").strip())["type"] == "fall_alert"


def test_webhook_retries(monkeypatch):
    count = {"value": 0}

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            count["value"] += 1
            length = int(self.headers.get("Content-Length", "0"))
            self.rfile.read(length)
            self.send_response(500)
            self.end_headers()

        def log_message(self, format, *args):
            return None

    server = HTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    monkeypatch.setenv("TEST_ALERT_WEBHOOK", f"http://127.0.0.1:{server.server_port}/events")

    sleeps = []
    dispatcher = AlertDispatcher(
        {
            "channels": {
                "webhook": {
                    "enabled": True,
                    "url_env": "TEST_ALERT_WEBHOOK",
                }
            }
        },
        sleep=sleeps.append,
    )
    try:
        dispatcher.notify(event())
    finally:
        server.shutdown()
        thread.join(timeout=2)
        server.server_close()

    assert count["value"] == 3
    assert sleeps == [pytest.approx(0.25), pytest.approx(0.5)]
