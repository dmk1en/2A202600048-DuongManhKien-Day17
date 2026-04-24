import json
import os
from datetime import datetime, timezone


class EpisodicMemory:
    """Log of past task episodes stored as JSON list on disk."""

    def __init__(self, data_dir: str = "data/episodes"):
        self._dir = data_dir
        os.makedirs(data_dir, exist_ok=True)

    def _path(self, user_id: str) -> str:
        return os.path.join(self._dir, f"{user_id}.json")

    def load(self, user_id: str) -> list[dict]:
        path = self._path(user_id)
        if not os.path.exists(path):
            return []
        with open(path) as f:
            return json.load(f)

    def add(self, user_id: str, task: str, trajectory: str, outcome: str, reflection: str) -> None:
        episodes = self.load(user_id)
        episodes.append({
            "task": task,
            "trajectory": trajectory,
            "outcome": outcome,
            "reflection": reflection,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        })
        with open(self._path(user_id), "w") as f:
            json.dump(episodes, f, ensure_ascii=False, indent=2)

    def get_recent(self, user_id: str, k: int = 3) -> list[dict]:
        return self.load(user_id)[-k:]

    def search(self, user_id: str, query: str, k: int = 3) -> list[dict]:
        """Keyword match against task + reflection fields."""
        episodes = self.load(user_id)
        q = query.lower()
        scored = [
            (e, sum(w in (e["task"] + e["reflection"]).lower() for w in q.split()))
            for e in episodes
        ]
        scored.sort(key=lambda x: x[1], reverse=True)
        return [e for e, s in scored[:k] if s > 0] or self.get_recent(user_id, k)
