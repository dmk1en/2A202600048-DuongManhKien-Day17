from collections import deque


class ShortTermMemory:
    """Sliding window over recent conversation messages."""

    def __init__(self, max_turns: int = 10):
        self._window: deque = deque(maxlen=max_turns)

    def add(self, role: str, content: str) -> None:
        self._window.append({"role": role, "content": content})

    def get_recent(self, n: int | None = None) -> list[dict]:
        msgs = list(self._window)
        return msgs[-n:] if n else msgs

    def clear(self) -> None:
        self._window.clear()

    def token_estimate(self) -> int:
        return sum(len(m["content"].split()) for m in self._window)
