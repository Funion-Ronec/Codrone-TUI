# Talking to the trainer service (trainer_service.py) on another computer. With `trainer_url` set in config.toml
# [bot], the app never trains itself: real flights are sent there, and the drone model and the trained settings
# come back. The token is in keys.toml (`trainer = "..."`) or $CODRONE_TRAINER_TOKEN; it is never shown or logged.

from __future__ import annotations

import dataclasses
import json
import urllib.error
import urllib.request
from pathlib import Path

TOKEN_ENV = "CODRONE_TRAINER_TOKEN"
DEFAULT_PORT = 8765


class TrainerError(Exception):
    pass


def profile(settings: object, explicit: set[str] | frozenset[str], field: object | None) -> dict:
    """What the trainer needs to train for this app: its settings, which of them config.toml pins, its field."""
    to_toml = getattr(field, "to_toml", None)
    return {"settings": dataclasses.asdict(settings),  # type: ignore[arg-type]
            "explicit": sorted(explicit), "field_toml": to_toml() if callable(to_toml) else None}


class TrainerClient:
    def __init__(self, url: str, token: str, timeout_s: float = 10.0) -> None:
        url = url.strip().rstrip("/")
        if "://" not in url:
            url = "http://" + url
        self.url = url
        self._token = token
        self.timeout_s = timeout_s

    def __repr__(self) -> str:  # never the token
        return f"TrainerClient({self.url!r})"

    def _call(self, method: str, path: str, body: dict | None = None, timeout: float | None = None) -> dict:
        data = None if body is None else json.dumps(body).encode("utf-8")
        req = urllib.request.Request(self.url + path, data=data, method=method,
                                     headers={"Authorization": f"Bearer {self._token}",
                                              "Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=timeout or self.timeout_s) as r:
                reply = json.loads(r.read() or b"{}")
        except urllib.error.HTTPError as exc:
            try:
                why = json.loads(exc.read() or b"{}").get("error")
            except (ValueError, AttributeError, OSError):
                why = None
            raise TrainerError(f"trainer {self.url}: {why or exc.reason} (HTTP {exc.code})") from None
        except (urllib.error.URLError, OSError, ValueError) as exc:
            raise TrainerError(f"trainer {self.url} unreachable ({getattr(exc, 'reason', exc)})") from None
        if not isinstance(reply, dict):
            raise TrainerError(f"trainer {self.url}: unexpected reply")
        return reply

    def health(self, timeout: float | None = None) -> dict:
        return self._call("GET", "/health", timeout=timeout)

    def status(self, timeout: float | None = None) -> dict:
        return self._call("GET", "/status", timeout=timeout)

    def state(self) -> dict:
        return self._call("GET", "/state")

    def events(self, after: int = 0) -> list[dict]:
        return list(self._call("GET", f"/events?after={int(after)}").get("events") or [])

    def upload(self, path: Path, prof: dict, train: bool, timeout: float | None = None) -> dict:
        body = {"name": path.name, "body": path.read_text(encoding="utf-8"), **prof, "train": bool(train)}
        return self._call("POST", "/flights", body, timeout=timeout or max(self.timeout_s, 30.0))

    def train(self, prof: dict, generations: int | None = None) -> dict:
        return self._call("POST", "/train", {**prof, "generations": generations})

    def stop(self) -> dict:
        return self._call("POST", "/stop", {})

    def continuous(self, on: bool) -> dict:
        return self._call("POST", "/continuous", {"on": bool(on)})

    def reset(self) -> dict:
        return self._call("POST", "/reset", {})
