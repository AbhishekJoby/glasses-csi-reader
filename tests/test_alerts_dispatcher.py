import json
import threading
import io
import time
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from alerts.dispatcher import AlertDispatcher
from alerts.dispatch import dispatch_stream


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
    dispatcher.close()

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
    dispatcher.close()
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
    dispatcher.close()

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
        dispatcher.close(timeout=1)
    finally:
        server.shutdown()
        thread.join(timeout=2)
        server.server_close()

    assert count["value"] == 3
    assert sleeps == [pytest.approx(0.25), pytest.approx(0.5)]


def test_pipe_close_delivers_system_offline(tmp_path):
    log_path = tmp_path / "alerts.jsonl"
    dispatcher = AlertDispatcher(
        {
            "watchdog": {"seconds": 30},
            "channels": {"log": {"enabled": True, "path": str(log_path)}},
        }
    )

    dispatch_stream(dispatcher, io.StringIO(""))
    dispatcher.close()

    lines = [
        json.loads(line)
        for line in log_path.read_text(encoding="utf-8").splitlines()
    ]
    assert any(line["type"] == "system_offline" for line in lines)


def test_recovery_and_fall_alert_are_delivered_once(tmp_path):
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
    dispatcher.check_watchdog()
    dispatcher.notify(event("fall_alert", "camera"))
    dispatcher.close()

    lines = [
        json.loads(line)
        for line in log_path.read_text(encoding="utf-8").splitlines()
    ]
    assert [line["type"] for line in lines].count("system_back") == 1
    assert [line["type"] for line in lines].count("fall_alert") == 1
    fall = next(line for line in lines if line["type"] == "fall_alert")
    assert fall["source"] == "camera"


def test_outage_event_types():
    now = [0.0]
    dispatcher = AlertDispatcher(
        {"watchdog": {"seconds": 30}, "channels": {}},
        clock=lambda: now[0],
    )
    now[0] = 31
    offline = dispatcher.check_watchdog()
    assert offline["type"] == "system_offline"

    dispatcher.notify(event("heartbeat", "live"))
    assert dispatcher.offline is False


def test_notify_does_not_wait_for_slow_webhook(monkeypatch):
    release = threading.Event()

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            release.wait(2)
            self.send_response(200)
            self.end_headers()

        def log_message(self, format, *args):
            return None

    server = HTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    monkeypatch.setenv("TEST_ALERT_WEBHOOK", f"http://127.0.0.1:{server.server_port}/events")
    dispatcher = AlertDispatcher(
        {
            "channels": {
                "webhook": {"enabled": True, "url_env": "TEST_ALERT_WEBHOOK"}
            }
        },
        queue_size=64,
    )

    started = time.monotonic()
    dispatcher.notify(event())
    elapsed = time.monotonic() - started
    release.set()
    dispatcher.close(timeout=2)
    server.shutdown()
    thread.join(timeout=2)
    server.server_close()

    assert elapsed < 0.15


def test_fall_alert_is_preserved_when_queue_is_full(monkeypatch):
    release = threading.Event()
    received = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            received.append(json.loads(self.rfile.read(length)))
            release.wait(2)
            self.send_response(200)
            self.end_headers()

        def log_message(self, format, *args):
            return None

    server = HTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    monkeypatch.setenv("TEST_ALERT_WEBHOOK", f"http://127.0.0.1:{server.server_port}/events")
    dispatcher = AlertDispatcher(
        {
            "channels": {
                "webhook": {"enabled": True, "url_env": "TEST_ALERT_WEBHOOK"}
            }
        },
        queue_size=1,
    )

    dispatcher.notify(event("heartbeat", "drop-me"))
    dispatcher.notify(event("fall_alert", "keep-me"))
    release.set()
    dispatcher.close(timeout=2)
    server.shutdown()
    thread.join(timeout=2)
    server.server_close()
    assert any(item["type"] == "fall_alert" and item["source"] == "keep-me" for item in received)

