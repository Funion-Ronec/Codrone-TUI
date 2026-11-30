from __future__ import annotations

import itertools
import queue
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable

from .base import Aborted, BackendError

__all__ = ["Aborted", "FlightExecutor", "Job", "StopEvent"]


class StopEvent(threading.Event):
    """The executor's stop event. It counts every set(), so a job can tell a stop came after it was submitted even
    when the clear() at its start wiped it: abort() sets it, and so does a backend's emergency_stop() on its own."""

    def __init__(self) -> None:
        super().__init__()
        self._count = threading.Lock()
        self.sets = 0

    def set(self) -> None:
        with self._count:
            self.sets += 1
        super().set()


@dataclass
class Job:
    id: int
    label: str
    fn: Callable[[], Any]
    state: str = "queued"
    error: str | None = None
    result: Any = None
    submitted: float = field(default_factory=time.time)
    started: float | None = None
    finished: float | None = None
    aborts: int = 0  # the executor's abort count when it was submitted: one after that cancels it, even if dequeued
    stops: int = 0  # the same for the stop event's set() count (an e-stop from the backend alone sets it too)

    @property
    def elapsed(self) -> float:
        if self.started is None:
            return 0.0
        return (self.finished or time.time()) - self.started


Listener = Callable[[str, Job], None]


class FlightExecutor:
    def __init__(self, listener: Listener | None = None, history: int = 50) -> None:
        self._listener = listener
        self._q: "queue.Queue[Job | None]" = queue.Queue()
        self._ids = itertools.count(1)
        self._lock = threading.Lock()
        self.stop_event: threading.Event = StopEvent()
        self._aborts = 0
        self.current: Job | None = None
        self.jobs: deque[Job] = deque(maxlen=history)
        self._thread = threading.Thread(target=self._run, name="flight-executor", daemon=True)
        self._thread.start()

    def submit(self, label: str, fn: Callable[[], Any]) -> Job:
        job = Job(next(self._ids), label, fn)
        with self._lock:
            job.aborts, job.stops = self._aborts, self._stops()
            self.jobs.append(job)
        self._emit("queued", job)
        self._q.put(job)
        return job

    @property
    def busy(self) -> bool:
        return self.current is not None or not self._q.empty()

    @property
    def pending(self) -> list[Job]:
        with self._lock:
            return [j for j in self.jobs if j.state == "queued"]

    def abort(self) -> int:
        with self._lock:
            self._aborts += 1  # a job already taken off the queue sees this and doesn't start
        self.stop_event.set()
        dropped = 0
        while True:
            try:
                job = self._q.get_nowait()
            except queue.Empty:
                break
            if job is not None:
                job.state = "cancelled"
                job.finished = time.time()
                dropped += 1
                self._emit("cancelled", job)
        return dropped

    def _stops(self) -> int:
        return getattr(self.stop_event, "sets", 0)

    def check(self) -> None:
        if self.stop_event.is_set():
            raise Aborted()

    def sleep(self, seconds: float) -> None:
        if self.stop_event.wait(max(0.0, seconds)):
            raise Aborted()

    def shutdown(self) -> None:
        self.abort()
        self._q.put(None)

    def _emit(self, kind: str, job: Job) -> None:
        if self._listener is not None:
            try:
                self._listener(kind, job)
            except Exception:  # a UI bug cant ever kill the flight thread
                pass

    def _run(self) -> None:
        while True:
            job = self._q.get()
            if job is None:
                return
            if job.state == "cancelled":
                continue
            self.stop_event.clear()
            self.current = job
            job.state, job.started = "running", time.time()
            self._emit("started", job)
            try:
                # an abort after the job left the queue can't drop it, and the clear above or a 'started' call
                # waiting on a busy UI thread (handling ctrl+x) would lose it: a takeoff then undid the motor cut
                with self._lock:
                    aborted = job.aborts != self._aborts or job.stops != self._stops()
                if aborted:
                    raise Aborted()
                job.result = job.fn()
                job.state = "done"
            except Aborted:
                job.state = "cancelled"
            except SystemExit as exc:  # codrone_edu calls exit() when it cant connect
                job.state, job.error = "failed", f"library tried to exit ({exc.code!r})"
            except BackendError as exc:
                job.state, job.error = "failed", str(exc)
            except Exception as exc:  # noqa: BLE001
                job.state, job.error = "failed", f"{type(exc).__name__}: {exc}"
            finally:
                job.finished = time.time()
                self.current = None
                self._emit({"done": "finished"}.get(job.state, job.state), job)
