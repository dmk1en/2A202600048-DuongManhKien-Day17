import os
from typing import TypedDict

from dotenv import load_dotenv
from langgraph.graph import END, StateGraph
from openai import OpenAI

from src.memory.episodic import EpisodicMemory
from src.memory.long_term import LongTermMemory
from src.memory.semantic import SemanticMemory
from src.memory.short_term import ShortTermMemory
from src.prompts import build_system_prompt

load_dotenv()


class MemoryState(TypedDict):
    user_id: str
    messages: list[dict]        # full conversation so far
    user_profile: dict          # long-term facts
    episodes: list[dict]        # episodic hits
    semantic_hits: list[str]    # semantic retrieval results
    memory_budget: int          # word budget for memory sections
    last_user_msg: str


class MemoryAgent:
    def __init__(self, user_id: str = "default"):
        self.user_id = user_id
        self.model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
        self._client = OpenAI()
        self._short = ShortTermMemory(max_turns=10)
        self._long = LongTermMemory()
        self._episodic = EpisodicMemory()
        self._semantic = SemanticMemory(
            embed_model=os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")
        )
        self._graph = self._build_graph()

    # ------------------------------------------------------------------ nodes

    def _load_memory(self, state: MemoryState) -> MemoryState:
        query = state["last_user_msg"]
        state["user_profile"] = self._long.get_facts(state["user_id"])
        state["episodes"] = self._episodic.search(state["user_id"], query, k=3)
        state["semantic_hits"] = self._semantic.query(query, k=3)
        return state

    def _chat(self, state: MemoryState) -> MemoryState:
        recent = self._short.get_recent()
        system = build_system_prompt(
            user_profile=state["user_profile"],
            episodes=state["episodes"],
            semantic_hits=state["semantic_hits"],
            recent_turns=recent,
            memory_budget=state["memory_budget"],
        )
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": state["last_user_msg"]},
        ]
        resp = self._client.chat.completions.create(model=self.model, messages=messages)
        reply = resp.choices[0].message.content
        self._short.add("user", state["last_user_msg"])
        self._short.add("assistant", reply)
        state["messages"].append({"role": "assistant", "content": reply})
        return state

    def _save_memory(self, state: MemoryState) -> MemoryState:
        last_user = state["last_user_msg"]
        last_reply = next(
            (m["content"] for m in reversed(state["messages"]) if m["role"] == "assistant"), ""
        )
        self._extract_and_save_facts(state["user_id"], last_user)
        if any(kw in last_user.lower() for kw in ["xong", "done", "fixed", "solved", "ok rồi", "thành công"]):
            # Use the prior user turn as task description (more meaningful than the completion signal)
            recent = self._short.get_recent()
            user_turns = [m["content"] for m in recent if m["role"] == "user"]
            task = user_turns[-2][:120] if len(user_turns) >= 2 else last_user[:120]
            self._episodic.add(
                user_id=state["user_id"],
                task=task,
                trajectory="single turn",
                outcome=last_reply[:120],
                reflection="auto-saved on task completion signal",
            )
        return state

    def _extract_and_save_facts(self, user_id: str, text: str) -> None:
        """LLM-based fact extraction; recency wins on conflict."""
        import json
        prompt = [
            {"role": "system", "content": (
                "Extract user facts from the message. "
                "Return ONLY a JSON object with keys from: name, allergy, preferred_language. "
                "Only include keys explicitly mentioned. Use clean, minimal values "
                "(e.g. 'đậu nành' not 'đậu nành chứ không phải sữa bò', 'JavaScript' not 'JavaScript để code'). "
                "If the user corrects a previous fact, return the corrected value only. "
                "If nothing to extract, return {}."
            )},
            {"role": "user", "content": text},
        ]
        try:
            resp = self._client.chat.completions.create(
                model=self.model,
                messages=prompt,
                response_format={"type": "json_object"},
            )
            facts = json.loads(resp.choices[0].message.content)
            for k, v in facts.items():
                if isinstance(v, str) and v.strip():
                    self._long.update(user_id, k, v.strip())
        except Exception:
            pass

    # --------------------------------------------------------------- graph

    def _build_graph(self):
        g = StateGraph(MemoryState)
        g.add_node("load_memory", self._load_memory)
        g.add_node("chat", self._chat)
        g.add_node("save_memory", self._save_memory)
        g.set_entry_point("load_memory")
        g.add_edge("load_memory", "chat")
        g.add_edge("chat", "save_memory")
        g.add_edge("save_memory", END)
        return g.compile()

    # --------------------------------------------------------------- public

    def chat(self, user_message: str) -> str:
        state: MemoryState = {
            "user_id": self.user_id,
            "messages": [],
            "user_profile": {},
            "episodes": [],
            "semantic_hits": [],
            "memory_budget": 800,
            "last_user_msg": user_message,
        }
        result = self._graph.invoke(state)
        return next(
            (m["content"] for m in reversed(result["messages"]) if m["role"] == "assistant"), ""
        )

    def add_knowledge(self, text: str, source: str = "user") -> None:
        self._semantic.add(text, source)

    def reset_short_term(self) -> None:
        self._short.clear()
