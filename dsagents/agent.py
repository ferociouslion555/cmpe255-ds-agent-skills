"""A thin agent: system prompt = its SKILL.md, input = JSON context, output = JSON contract."""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np

SKILLS_DIR = Path(__file__).resolve().parent.parent / "skills"


def _jsonable(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


class Agent:
    def __init__(self, key: str, skill: str, llm, transcript_path: Path):
        self.key = key
        self.skill_path = SKILLS_DIR / skill / "SKILL.md"
        self.skill_text = self.skill_path.read_text(encoding="utf-8")
        self.llm = llm
        self.transcript_path = transcript_path

    def system_prompt(self) -> str:
        return (
            self.skill_text
            + "\n\n---\nYou are one agent in a multi-agent data science system. "
            "Follow the skill above exactly. Respond with a single JSON object that matches "
            "the output contract. No prose outside the JSON."
        )

    def run(self, payload: dict, required: list[str]) -> dict:
        user = "Context (JSON):\n" + json.dumps(payload, default=_jsonable, indent=1)
        system = self.system_prompt()
        t0 = time.time()
        out, raw = self.llm.chat_json(system, user, self.key, json.loads(json.dumps(payload, default=_jsonable)))
        missing = [k for k in required if k not in out]
        if missing:  # one repair attempt
            user2 = user + f"\n\nYour previous answer was missing keys {missing}. Return the full JSON contract."
            out, raw = self.llm.chat_json(system, user2, self.key, payload)
        with open(self.transcript_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps({
                "agent": self.key,
                "skill": str(self.skill_path.relative_to(SKILLS_DIR.parent)),
                "skill_sha1": hashlib.sha1(self.skill_text.encode()).hexdigest()[:10],
                "backend": self.llm.name, "model": self.llm.model,
                "latency_s": round(time.time() - t0, 2),
                "input": json.loads(user.split("\n", 1)[1]),
                "raw_response": raw,
            }, default=_jsonable) + "\n")
        return out
