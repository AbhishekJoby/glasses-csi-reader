"""Alert dispatch channels, cooldown, retries, and watchdog behavior."""

from __future__ import annotations

import json
import logging
import os
import sys
import time
import urllib.error
import urllib.request
import queue
import threading
from pathlib import Path
from typing import Callable, Mapping


LOGGER = logging.getLogger(__name__)


class AlertDispatcher:
    """Deliver JSON line events to configured local and remote channels."""

    def __init__(
        self,
        config: Mapping[str, object] | None = None,
        *,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
        queue_size: int = 256,
        close_timeout: float = 2.0,
    ) -> None:
        self.config = config or {}
        channels = self.config.get("channels", {})
        self.channels = channels if isinstance(channels, Mapping) else {}
        watchdog = self.config.get("watchdog", {})
        cooldown = self.config.get("cooldown", {})
        self.watchdog_seconds = float(
            watchdog.get("seconds", 30)
            if isinstance(watchdog, Mapping)
            else 30
        )
        self.cooldown_seconds = float(
            cooldown.get("seconds", 60)
            if isinstance(cooldown, Mapping)
            else 60
        )
        self.clock = clock
        self.sleep = sleep
        self.close_timeout = close_timeout
        self.queue_size = max(1, int(queue_size))
        self._queue: queue.Queue[dict[str, object] | None] = queue.Queue(
            maxsize=self.queue_size
        )
        self._worker = threading.Thread(
            target=self._worker_loop,
            name="alert-dispatcher",
            daemon=True,
        )
        self._worker.start()
        self.last_event_at = self.clock()
        self.last_fall_at: float | None = None
        self.offline = False

        log_config = self.channels.get("log", {})
        self.log_path = (
            Path(log_config.get("path", "alerts.jsonl"))
            if isinstance(log_config, Mapping) and log_config.get("enabled", True)
            else None
        )
        if self.log_path is not None:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)

    def _validate_event(self, event: Mapping[str, object]) -> dict[str, object]:
        required = {"ts", "type", "p_fall", "streak", "source"}
        missing = required.difference(event)
        if missing:
            raise ValueError(f"event missing fields: {sorted(missing)}")
        if event["type"] not in {
            "fall_alert",
            "alert_cleared",
            "heartbeat",
            "system_offline",
            "system_back",
        }:
            raise ValueError(f"unsupported event type: {event['type']!r}")
        return dict(event)

    def _console(self, event: Mapping[str, object]) -> None:
        print(json.dumps(event, separators=(",", ":")), flush=True)

    def _sound(self, event: Mapping[str, object]) -> None:
        if sys.platform.startswith("win"):
            try:
                import winsound

                winsound.Beep(1000, 250)
            except (ImportError, RuntimeError):
                LOGGER.exception("Windows sound channel failed")
        else:
            print("\a", end="", flush=True)

    def _log(self, event: Mapping[str, object]) -> None:
        if self.log_path is None:
            return
        with self.log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(event, separators=(",", ":")) + "\n")

    def _webhook(self, event: Mapping[str, object]) -> None:
        webhook = self.channels.get("webhook", {})
        if not isinstance(webhook, Mapping) or not webhook.get("enabled", False):
            return
        env_name = str(webhook.get("url_env", ""))
        url = os.getenv(env_name) if env_name else str(webhook.get("url", ""))
        if not url:
            return
        body = json.dumps(event).encode("utf-8")
        request = urllib.request.Request(
            url,
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        for attempt in range(3):
            try:
                with urllib.request.urlopen(request, timeout=5.0) as response:
                    response.read()
                return
            except (urllib.error.URLError, TimeoutError, OSError) as error:
                LOGGER.warning("webhook attempt %d failed: %s", attempt + 1, error)
                if attempt < 2:
                    self.sleep(0.25 * (2**attempt))

    def _telegram(self, event: Mapping[str, object]) -> None:
        telegram = self.channels.get("telegram", {})
        if not isinstance(telegram, Mapping) or not telegram.get("enabled", False):
            return
        token = os.getenv(str(telegram.get("token_env", "TELEGRAM_BOT_TOKEN")), "")
        chat_id = os.getenv(str(telegram.get("chat_id_env", "TELEGRAM_CHAT_ID")), "")
        if not token or not chat_id:
            return
        text = json.dumps(event, separators=(",", ":"))
        body = json.dumps({"chat_id": chat_id, "text": text}).encode("utf-8")
        url = f"https://api.telegram.org/bot{token}/sendMessage"
        request = urllib.request.Request(
            url,
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=5.0) as response:
                response.read()
        except (urllib.error.URLError, TimeoutError, OSError) as error:
            LOGGER.warning("Telegram delivery failed: %s", error)

    def _deliver(self, event: Mapping[str, object]) -> None:
        payload = dict(event)
        try:
            self._queue.put_nowait(payload)
            return
        except queue.Full:
            pass

        if payload.get("type") == "fall_alert":
            with self._queue.mutex:
                queued = list(self._queue.queue)
                for index, queued_event in enumerate(queued):
                    if (
                        queued_event is not None
                        and queued_event.get("type") not in {
                            "fall_alert",
                            "system_offline",
                            "system_back",
                        }
                    ):
                        del self._queue.queue[index]
                        self._queue.unfinished_tasks -= 1
                        break
            try:
                self._queue.put_nowait(payload)
                return
            except queue.Full:
                return

        LOGGER.warning("alert queue full; dropping event type=%s", payload.get("type"))

    def _deliver_sync(self, event: Mapping[str, object]) -> None:
        channels = (
            ("console", self._console),
            ("sound", self._sound),
            ("log", self._log),
            ("webhook", self._webhook),
            ("telegram", self._telegram),
        )
        for name, channel in channels:
            config = self.channels.get(name, {})
            enabled = isinstance(config, Mapping) and bool(config.get("enabled", False))
            if enabled:
                try:
                    channel(event)
                except Exception as error:
                    LOGGER.exception("%s channel failed: %s", name, error)

    def _worker_loop(self) -> None:
        while True:
            item = self._queue.get()
            try:
                if item is None:
                    return
                self._deliver_sync(item)
            finally:
                self._queue.task_done()

    def check_watchdog(self) -> dict[str, object] | None:
        now = self.clock()
        if now - self.last_event_at <= self.watchdog_seconds:
            return None
        if not self.offline:
            self.offline = True
            offline = {
                "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "type": "system_offline",
                "p_fall": None,
                "streak": None,
                "source": "SYSTEM OFFLINE",
            }
            self._deliver(offline)
            return offline
        return None

    def notify(self, event: Mapping[str, object]) -> dict[str, object]:
        event = self._validate_event(event)
        now = self.clock()
        if event["type"] == "system_offline":
            if not self.offline:
                self.offline = True
                self.last_event_at = now
                self._deliver(event)
            return event
        if event["type"] == "system_back":
            self.offline = False
            self.last_event_at = now
            self._deliver(event)
            return event
        if self.offline:
            recovered = {
                "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "type": "system_back",
                "p_fall": None,
                "streak": None,
                "source": "SYSTEM BACK",
            }
            self._deliver(recovered)
            self.offline = False

        if event["type"] == "fall_alert":
            if self.last_fall_at is not None:
                if now - self.last_fall_at < self.cooldown_seconds:
                    self._log(event)
                    self.last_event_at = now
                    return event
            self.last_fall_at = now

        self.last_event_at = now
        self._deliver(event)
        return event

    def close(self, timeout: float | None = None) -> None:
        timeout = (
            getattr(self, "close_timeout", 2.0)
            if timeout is None
            else timeout
        )
        try:
            self._queue.put_nowait(None)
        except queue.Full:
            deadline = time.monotonic() + max(0.0, float(timeout))
            while time.monotonic() < deadline:
                try:
                    with self._queue.mutex:
                        for index, queued_event in enumerate(list(self._queue.queue)):
                            if (
                                queued_event is not None
                                and queued_event.get("type") != "fall_alert"
                            ):
                                del self._queue.queue[index]
                                self._queue.unfinished_tasks -= 1
                                break
                    self._queue.put_nowait(None)
                    break
                except queue.Full:
                    time.sleep(0.01)
        self._worker.join(timeout=max(0.0, float(timeout)))
