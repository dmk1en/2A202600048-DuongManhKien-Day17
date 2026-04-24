def build_system_prompt(
    user_profile: dict,
    episodes: list[dict],
    semantic_hits: list[str],
    recent_turns: list[dict] | None = None,
    memory_budget: int = 800,
) -> str:
    """Build system prompt with 4 memory sections, trimmed to budget (word count)."""
    sections: list[str] = []

    if user_profile:
        facts = "\n".join(f"- {k}: {v}" for k, v in user_profile.items())
        sections.append(f"## User Profile\n{facts}")

    if episodes:
        ep_lines = []
        for ep in episodes:
            ep_lines.append(f"- Task: {ep['task']} | Outcome: {ep['outcome']} | Reflection: {ep['reflection']}")
        sections.append("## Past Episodes\n" + "\n".join(ep_lines))

    if semantic_hits:
        hits = "\n".join(f"- {h}" for h in semantic_hits)
        sections.append(f"## Relevant Knowledge\n{hits}")

    if recent_turns:
        lines = []
        for m in recent_turns:
            role = "User" if m["role"] == "user" else "Assistant"
            lines.append(f"{role}: {m['content']}")
        sections.append("## Recent Conversation\n" + "\n".join(lines))

    memory_block = "\n\n".join(sections)

    # Trim to word budget
    words = memory_block.split()
    if len(words) > memory_budget:
        memory_block = " ".join(words[:memory_budget]) + "\n[...trimmed]"

    return f"""You are a helpful assistant with persistent memory.

{memory_block}

Respond in the same language as the user. Use memory above when relevant."""
