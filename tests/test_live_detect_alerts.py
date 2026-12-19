"""End-to-end tests for live_detect -> alerts pipeline."""

from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import numpy as np
import pytest

from alerts.dispatcher import AlertDispatcher
from esp32_stream import live_detect
from esp32_stream.live_detect import LiveFallDetector, main, run_stream
from esp32_stream.parser import parse_csi_line
from esp32_stream.reader import CSIReplay
from tools.make_synthetic_replay import generate_synthetic_replay


class _StubFallDetector:
    """Deterministic threshold detector for normalized windows (no checkpoint needed)."""

    def __init__(self, zscore_threshold: float = 0.8) -> None:
        self.zscore_threshold = zscore_threshold

    def predict_window(
        self,
        window_st_or_cst: np.ndarray,
        filter_window: int | None = None,
        apply_filter: bool = True,
        ref_mean: float | None = None,
        ref_std: float | None = None,
    ) -> tuple[bool, float]:
        if float(np.mean(window_st_or_cst)) > self.zscore_threshold:
            return True, 0.92
        return False, 0.05


def _start_webhook_server() -> tuple[HTTPServer, threading.Thread, list[dict]]:
    received: list[dict] = []
    lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(length).decode("utf-8")
            with lock:
                received.append(json.loads(body))
            self.send_response(200)
            self.end_headers()

        def log_message(self, format: str, *args: object) -> None:
            return None

    server = HTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, thread, received


def _write_alerts_toml(path: Path, log_path: Path, webhook_env: str, watchdog_s: float = 30.0) -> None:
    path.write_text(
        "\n".join(
            [
                "[cooldown]",
                "seconds = 60",
                "",
                "[watchdog]",
                f"seconds = {watchdog_s}",
                "",
                "[channels.console]",
                "enabled = false",
                "",
                "[channels.sound]",
                "enabled = false",
                "",
                "[channels.log]",
                "enabled = true",
                f'path = "{log_path.as_posix()}"',
                "",
                "[channels.webhook]",
                "enabled = true",
                f'url_env = "{webhook_env}"',
                "",
                "[channels.telegram]",
                "enabled = false",
                "",
            ]
        ),
        encoding="utf-8",
    )


def test_live_detect_end_to_end_with_stub_detector_and_webhook(tmp_path, monkeypatch):
    replay_path = tmp_path / "synthetic.log"
    generate_synthetic_replay(
        replay_path,
        quiet_before_s=5.0,
        disturbance_s=1.0,
        quiet_after_s=6.0,
        rate_hz=90.0,
        missing_id_count=3,
        seed=42,
    )

    alerts_log = tmp_path / "alerts.jsonl"
    events_out = tmp_path / "events.jsonl"
    config_path = tmp_path / "alerts.toml"
    webhook_env = "TEST_T13_WEBHOOK_URL"

    server, thread, webhook_events = _start_webhook_server()
    monkeypatch.setenv(webhook_env, f"http://127.0.0.1:{server.server_port}/events")
    _write_alerts_toml(config_path, alerts_log, webhook_env, watchdog_s=30.0)

    # Patch FallDetector in live_detect so CLI main() runs end-to-end without a checkpoint.
    monkeypatch.setattr(
        live_detect,
        "FallDetector",
        lambda *args, **kwargs: _StubFallDetector(zscore_threshold=0.8),
    )

    try:
        main(
            [
                "--replay",
                str(replay_path),
                "--alerts-config",
                str(config_path),
                "--events-out",
                str(events_out),
            ]
        )
    finally:
        server.shutdown()
        thread.join(timeout=2)
        server.server_close()

    emitted = [
        json.loads(line)
        for line in events_out.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    fall_alerts = [e for e in emitted if e["type"] == "fall_alert"]
    cleared_alerts = [e for e in emitted if e["type"] == "alert_cleared"]
    heartbeats = [e for e in emitted if e["type"] == "heartbeat"]

    assert len(fall_alerts) == 1
    assert len(cleared_alerts) == 1
    assert len(heartbeats) >= 2
    for event in emitted:
        assert set(event.keys()) == {"ts", "type", "p_fall", "streak", "source"}
        assert event["source"] == "replay"

    assert len(webhook_events) == len(emitted)
    assert [e["type"] for e in webhook_events] == [e["type"] for e in emitted]
    assert alerts_log.is_file()
    assert len(alerts_log.read_text(encoding="utf-8").splitlines()) == len(emitted)


def test_live_detect_watchdog_fires_when_stream_stops(tmp_path, monkeypatch):
    replay_path = tmp_path / "quiet_short.log"
    generate_synthetic_replay(
        replay_path,
        quiet_before_s=0.3,
        disturbance_s=0.1,
        quiet_after_s=0.1,
        rate_hz=90.0,
        missing_id_count=0,
        seed=1,
    )
    packets = [
        parse_csi_line(line)
        for line in replay_path.read_text(encoding="utf-8").splitlines()[:10]
    ]
    assert all(p is not None for p in packets)

    class _StallingStream:
        def __enter__(self):
            return self

        def __exit__(self, *_):
            return None

        def __iter__(self):
            for pkt in packets[:5]:
                yield pkt
            time.sleep(0.25)
            yield packets[5]

    alerts_log = tmp_path / "watchdog_alerts.jsonl"
    webhook_env = "TEST_T13_WATCHDOG_WEBHOOK"
    server, thread, webhook_events = _start_webhook_server()
    monkeypatch.setenv(webhook_env, f"http://127.0.0.1:{server.server_port}/events")
    dispatcher = AlertDispatcher(
        {
            "watchdog": {"seconds": 0.08},
            "channels": {
                "console": {"enabled": False},
                "sound": {"enabled": False},
                "log": {"enabled": True, "path": str(alerts_log)},
                "webhook": {"enabled": True, "url_env": webhook_env},
            },
        }
    )
    live = LiveFallDetector(detector=_StubFallDetector(), source="live")
    try:
        run_stream(_StallingStream(), live, dispatcher=dispatcher)
    finally:
        dispatcher.close()
        server.shutdown()
        thread.join(timeout=2)
        server.server_close()

    offline_events = [e for e in webhook_events if e.get("source") == "SYSTEM OFFLINE"]
    assert len(offline_events) == 1
    assert offline_events[0]["type"] == "system_offline"


def test_live_detect_without_alerts_config_keeps_legacy_behavior(tmp_path, monkeypatch, capsys):
    replay_path = tmp_path / "legacy_synthetic.log"
    generate_synthetic_replay(
        replay_path,
        quiet_before_s=2.0,
        disturbance_s=1.0,
        quiet_after_s=1.5,
        rate_hz=90.0,
        missing_id_count=1,
        seed=9,
    )

    def _forbid_dispatcher(*args, **kwargs):
        raise AssertionError("AlertDispatcher should not be created without --alerts-config")

    monkeypatch.setattr(live_detect, "AlertDispatcher", _forbid_dispatcher)
    monkeypatch.setattr(
        live_detect,
        "FallDetector",
        lambda *args, **kwargs: _StubFallDetector(zscore_threshold=0.8),
    )

    main(["--replay", str(replay_path)])
    stdout = capsys.readouterr().out
    assert "ALERT P(Fall)=" in stdout


def test_live_detect_real_detector_on_quiet_synthetic_part(tmp_path):
    checkpoint_dir = Path("checkpoints")
    candidates = sorted(checkpoint_dir.glob("*.pth")) if checkpoint_dir.is_dir() else []
    if not candidates:
        pytest.skip("checkpoints/ has no .pth checkpoint")

    preferred = checkpoint_dir / "best_checkpoint_v2.pth"
    fallback = checkpoint_dir / "esp32_fall_model.pth"
    checkpoint = (
        preferred
        if preferred.is_file()
        else (fallback if fallback.is_file() else candidates[0])
    )

    # Quiet-only replay (~2.0s at 90 pps -> ~180 packets, clears 100-frame warmup).
    full_log = tmp_path / "full_synthetic.log"
    generate_synthetic_replay(
        full_log,
        quiet_before_s=2.0,
        disturbance_s=0.5,
        quiet_after_s=0.5,
        rate_hz=90.0,
        missing_id_count=1,
        seed=42,
    )
    quiet_log = tmp_path / "quiet_only.log"
    quiet_lines = full_log.read_text(encoding="utf-8").splitlines()[:160]
    quiet_log.write_text("\n".join(quiet_lines) + "\n", encoding="utf-8")

    events_out = tmp_path / "real_events.jsonl"
    live = LiveFallDetector(checkpoint=str(checkpoint), source="replay")
    emitted = run_stream(CSIReplay(quiet_log), live, events_out=events_out)

    assert live.total_windows > 0
    assert all(0.0 <= p <= 1.0 for p in live.fall_probabilities)
    assert [e for e in emitted if e["type"] == "fall_alert"] == []
    assert events_out.is_file()


def test_main_uses_queue_size_8192_and_sample_log_scores_stride_5_windows(monkeypatch):
    sample_log = Path("samples/esp32s3_raw.log")
    if not sample_log.is_file():
        pytest.skip("samples/esp32s3_raw.log not present")

    captured: dict[str, object] = {}
    real_replay = live_detect.CSIReplay

    def tracking_replay(path, *args, **kwargs):
        captured["replay_queue_size"] = kwargs.get("queue_size")
        stream = real_replay(path, *args, **kwargs)
        captured["stream"] = stream
        return stream

    orig_live_cls = live_detect.LiveFallDetector

    def tracking_live(*args, **kwargs):
        instance = orig_live_cls(
            *args, detector=_StubFallDetector(zscore_threshold=10.0), **kwargs
        )
        captured["live"] = instance
        return instance

    monkeypatch.setattr(live_detect, "CSIReplay", tracking_replay)
    monkeypatch.setattr(live_detect, "LiveFallDetector", tracking_live)

    live_detect.main(["--replay", str(sample_log)])

    assert captured["replay_queue_size"] == 8192
    live = captured["live"]
    assert live.packet_count == 2234
    assert live.resets == 0
    assert 550 <= live.total_windows <= 610


def test_gap_reset_emits_alert_cleared_when_streak_active():
    class _AlwaysFallStub:
        def predict_window(self, window_st_or_cst, **kwargs):
            return True, 0.92

    live = LiveFallDetector(detector=_AlwaysFallStub(), min_streak=8, source="replay")
    for i in range(180):
        csi = np.ones(64, dtype=np.complex64) * 5.0
        live.add_packet({"local_timestamp": i * 10_000, "lltf": csi})

    events_before_gap = live.pop_events()
    assert [e["type"] for e in events_before_gap] == ["fall_alert"]

    # Gap > 100 ms triggers reset and emits alert_cleared.
    live.add_packet(
        {
            "local_timestamp": 180 * 10_000 + 200_000,
            "lltf": np.ones(64, dtype=np.complex64) * 5.0,
        }
    )
    events_after_gap = live.pop_events()
    assert any(e["type"] == "alert_cleared" for e in events_after_gap)


def test_live_fall_detector_avoids_double_normalization_for_zscore_detector():
    from preprocessing.transforms import prepare_live_window

    seen: list[np.ndarray] = []

    class _ZScoreDetectorStub:
        norm = "zscore"

        def predict_window(
            self,
            window_st_or_cst,
            filter_window=None,
            apply_filter=True,
            ref_mean=None,
            ref_std=None,
        ):
            prepared = prepare_live_window(
                window_st_or_cst,
                apply_filter=apply_filter,
                filter_window=filter_window or 5,
                norm=self.norm,
                ref_mean=ref_mean,
                ref_std=ref_std,
            )
            seen.append(prepared)
            return False, 0.1

    live = LiveFallDetector(detector=_ZScoreDetectorStub())
    for i in range(150):
        # Ramp amplitude from 1 to 150 so window mean != progressive mean.
        csi = np.ones(64, dtype=np.complex64) * float(i + 1)
        live.add_packet({"local_timestamp": i * 10_000, "lltf": csi})

    assert seen
    # Prepared window must preserve positive progressive z-score rather than re-centering to 0.
    assert float(np.mean(seen[-1])) > 0.5
