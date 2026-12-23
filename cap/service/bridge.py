"""Thread-safe boundary between ASGI workers and the simulation's main thread."""
from concurrent.futures import Future, TimeoutError
import copy
from dataclasses import dataclass
from queue import Queue, Full
import threading
import time


@dataclass
class Command:
    kind: str
    payload: dict
    future: Future


class SimulationBridge:
    def __init__(self):
        self.commands = Queue(maxsize=8)
        self.lock = threading.RLock()
        self.halt = threading.Event()
        self.closed = False
        self.error = None
        self.state = None
        self.head = None
        self.images = {}

    def call(self, kind, *, timeout=120, **payload):
        future = Future()
        with self.lock:
            if self.closed:
                raise RuntimeError("仿真已关闭")
            try:
                self.commands.put_nowait(Command(kind, payload, future))
            except Full as exc:
                raise RuntimeError("仿真命令通道繁忙") from exc
        try:
            return future.result(timeout=timeout)
        except TimeoutError as exc:
            future.cancel()
            self.halt.set()
            raise RuntimeError("仿真执行超时，已请求停止") from exc

    def snapshot(self):
        with self.lock:
            if self.state is None:
                raise RuntimeError("仿真反馈未就绪")
            result = copy.deepcopy(self.state)
            age = time.monotonic() - result.pop("received")
            result["feedback_age_ms"] = round(age * 1000, 1)
            result["healthy"] = age < 2 and not self.closed and self.error is None
            result["error"] = self.error or ("仿真反馈过期" if age >= 2 else None)
            return result

    def close(self):
        with self.lock:
            self.closed = True
            self.halt.set()
            while not self.commands.empty():
                command = self.commands.get_nowait()
                if not command.future.done():
                    command.future.set_exception(RuntimeError("仿真已关闭"))
