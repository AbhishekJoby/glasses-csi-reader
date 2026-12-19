"""Command-line JSONL alert dispatcher."""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
import tomllib
from pathlib import Path
from typing import TextIO

from alerts.dispatcher import AlertDispatcher


def load_config(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"Config not found: {path}")
    with path.open("rb") as handle:
        return tomllib.load(handle)


def dispatch_stream(dispatcher: AlertDispatcher, stream: TextIO) -> None:
    stop = threading.Event()

    def watchdog_loop() -> None:
        while not stop.is_set():
            dispatcher.check_watchdog()
            stop.wait(1.0)

    thread = threading.Thread(target=watchdog_loop, daemon=True)
    thread.start()
    try:
        for line in stream:
            line = line.strip()
            if not line:
                continue
            try:
                dispatcher.notify(json.loads(line))
            except (json.JSONDecodeError, ValueError) as error:
                print(f"Invalid event: {error}", file=sys.stderr)
    finally:
        stop.set()
        thread.join(timeout=0.1)
        dispatcher.notify(
            {
                "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "type": "system_offline",
                "p_fall": None,
                "streak": None,
                "source": "SYSTEM OFFLINE",
            }
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Dispatch JSONL fall alerts")
    parser.add_argument("--config", type=Path, default=Path("alerts.toml"))
    parser.add_argument("--test-alert", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    dispatcher = AlertDispatcher(config)
    if args.test_alert:
        dispatcher.notify(
            {
                "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "type": "fall_alert",
                "p_fall": 1.0,
                "streak": 8,
                "source": "test",
            }
        )
        dispatcher.close()
        return
    dispatch_stream(dispatcher, sys.stdin)
    dispatcher.close()


if __name__ == "__main__":
    main()
