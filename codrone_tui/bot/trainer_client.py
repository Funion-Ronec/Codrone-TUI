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
# settings that only matter on the app's computer (the LLM, the camera, the trainer itself, and how to log in to
# them): a simulated explore never reads them, and a camera URL can carry a password, so they never go to the
# trainer (plain http), and the trainer drops them if an older app sends them
LOCAL_ONLY = frozenset({"llm", "ollama_url", "model", "timeout_s", "think", "api_model", "api_url", "api_key_env",
                        "camera_url", "camera_timeout_s", "camera_every_s", "live_record", "trainer_url"})
LOCAL_SUFFIXES = ("_url", "_key", "_env", "_token", "_password", "_secret")  # and any added later


class TrainerError(Exception):
    pass


def for_training(name: str) -> bool:
    return name not in LOCAL_ONLY and not name.endswith(LOCAL_SUFFIXES)


def training_settings(values: dict) -> dict:
    """The settings a training uses, without the addresses and logins (see LOCAL_ONLY)."""
    return {k: v for k, v in values.items() if isinstance(k, str) and for_training(k)}


def profile(settings: object, explicit: set[str] | frozenset[str], field: object | None) -> dict:
    """What the trainer needs to train for this app: its settings, which of them config.toml pins, its field."""
    to_toml = getattr(field, "to_toml", None)
    return {"settings": training_settings(dataclasses.asdict(settings)),  # type: ignore[arg-type]
            "explicit": sorted(k for k in explicit if for_training(k)),
            "field_toml": to_toml() if callable(to_toml) else None}


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    # urllib would send the Authorization header on to wherever a redirect points: a 3xx is an error instead
    def redirect_request(self, req, fp, code, msg, headers, newurl):  # noqa: ANN001
        return None


_OPENER = urllib.request.build_opener(_NoRedirect)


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
            with _OPENER.open(req, timeout=timeout or self.timeout_s) as r:
                reply = json.loads(r.read() or b"{}")
        except urllib.error.HTTPError as exc:
            if 300 <= exc.code < 400:
                raise TrainerError(f"trainer {self.url}: answered with a redirect (HTTP {exc.code}), not followed; "
                                   f"check trainer_url") from None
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
