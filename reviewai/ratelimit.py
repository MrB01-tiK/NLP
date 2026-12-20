"""In-memory sliding-window limiter. Keys are caller-defined (cookie owner, client IP, ...)."""
import threading
import time
from collections import defaultdict, deque


class SlidingWindow:
    def __init__(self, limit, window_seconds, clock=time.monotonic):
        self.limit, self.window, self.clock = limit, window_seconds, clock
        self.events = defaultdict(deque)
        self.lock = threading.Lock()

    def allow(self, key):
        now = self.clock()
        with self.lock:
            events = self.events[key]
            while events and now - events[0] >= self.window:
                events.popleft()
            if len(events) >= self.limit:
                return False
            events.append(now)
            if len(self.events) > 10000:
                self.events.clear()  # bounded memory; a clear only resets the counters
            return True
