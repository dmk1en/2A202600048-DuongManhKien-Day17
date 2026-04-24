import json
import os
from datetime import datetime, timezone


class LongTermMemory:
    """Persistent user profile stored as JSON on disk."""

    def __init__(self, data_dir: str = "data/profiles"):
        self._dir = data_dir
        os.makedirs(data_dir, exist_ok=True)

    def _path(self, user_id: str) -> str:
        return os.path.join(self._dir, f"{user_id}.json")

    def load(self, user_id: str) -> dict:
        path = self._path(user_id)
        if not os.path.exists(path):
            return {"user_id": user_id, "facts": {}, "updated_at": None}
        with open(path) as f:
            return json.load(f)

    def update(self, user_id: str, key: str, value: str) -> None:
        """Upsert a fact — recency wins, overwrites existing key."""
        profile = self.load(user_id)
        profile["facts"][key] = value
        profile["updated_at"] = datetime.now(timezone.utc).isoformat()
        with open(self._path(user_id), "w") as f:
            json.dump(profile, f, ensure_ascii=False, indent=2)

    def get_facts(self, user_id: str) -> dict:
        return self.load(user_id)["facts"]

    def delete_fact(self, user_id: str, key: str) -> None:
        profile = self.load(user_id)
        profile["facts"].pop(key, None)
        profile["updated_at"] = datetime.now(timezone.utc).isoformat()
        with open(self._path(user_id), "w") as f:
            json.dump(profile, f, ensure_ascii=False, indent=2)
