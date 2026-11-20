"""Retrieval baseline: drop the oldest messages like `truncate`, but let the agent
search everything it has seen with `search_history(query)`, a BM25 keyword search over
the verbatim transcript. No LLM is involved, so this isolates "verbatim retrieval"
from indexed retention's LLM-written index.

Results share indexed retention's budget (a fraction of the context cap) and are
stored as `retrieved` messages, so they are excluded from later searches and counted
by the runner's retrieval stats."""

from __future__ import annotations

import math
import re
from collections import Counter

from ..context import LiveContext
from ..tokens import CHARS_PER_TOKEN, estimate_tokens
from ..tools import ToolSpec
from ..transcript import Message
from .base import CompactionEvent, CompactionStrategy, split_tail

SEARCH_TOOL = "search_history"
_TOKEN_RE = re.compile(r"[a-z0-9]+")

RESUME_NOTICE = """\
[Context was reset to free space: {dropped} earlier messages were removed from your context \
but are kept verbatim in a permanent transcript. Call search_history with keywords (file \
paths, ids, names, error codes, terms from the task) to get the best-matching earlier \
messages back verbatim. Use it whenever you need exact values or details from earlier work \
instead of guessing. {task_hint}Your most recent messages follow.]"""

SYSTEM_ADDENDUM = """

## Context management (search)
Your context window is small. When it fills up it is reset: older messages leave your \
context but are kept verbatim in a permanent transcript.
- search_history(query, k): keyword search over every earlier message (file contents, tool \
results, your own notes). Returns the k best matches verbatim (default 3). Use specific terms \
such as file paths, ids, names and error codes. Large results are truncated.
"""


def tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


def bm25_rank(
    query: list[str], docs: list[list[str]], k1: float = 1.5, b: float = 0.75
) -> list[tuple[int, float]]:
    """(doc index, score) for docs with a positive score, best first."""
    n = len(docs)
    if not n or not query:
        return []
    avg = sum(len(d) for d in docs) / n or 1.0
    df = Counter(t for d in docs for t in set(d))
    scored = []
    for i, d in enumerate(docs):
        tf = Counter(d)
        s = 0.0
        for t in set(query):
            if t not in tf:
                continue
            idf = math.log(1 + (n - df[t] + 0.5) / (df[t] + 0.5))
            s += idf * tf[t] * (k1 + 1) / (tf[t] + k1 * (1 - b + b * len(d) / avg))
        if s > 0:
            scored.append((i, s))
    scored.sort(key=lambda x: (-x[1], x[0]))
    return scored


class SearchStrategy(CompactionStrategy):
    name = "search"

    def __init__(self, result_budget_frac: float = 0.35, default_k: int = 3, max_k: int = 8) -> None:
        self.result_budget_frac = result_budget_frac
        self.default_k = default_k
        self.max_k = max_k
        self.search_calls = 0

    @property
    def result_budget(self) -> int:
        return max(200, int(self.config.context_cap * self.result_budget_frac))

    def system_addendum(self) -> str:
        return SYSTEM_ADDENDUM

    def tools(self) -> list[ToolSpec]:
        return [
            ToolSpec(
                SEARCH_TOOL,
                "Keyword search (BM25) over every earlier message of this session, including "
                "messages no longer in your context. Returns the best matches verbatim.",
                {
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string",
                            "description": "Keywords, e.g. a file path, ticket id, person or error code",
                        },
                        "k": {
                            "type": "integer",
                            "description": f"Number of messages to return (default {self.default_k}, max {self.max_k})",
                        },
                    },
                    "required": ["query"],
                },
                self._search,
            )
        ]

    def _corpus(self) -> list[Message]:
        """Searchable messages: everything except harness notes, earlier search results and
        the agent's own search_history calls (which would match their own queries and
        crowd out real content). Other blocks of a message that issued a search stay."""
        out = []
        for m in self.transcript.messages:
            if m.synthetic or m.retrieved:
                continue
            content = [
                b for b in m.content
                if not (b.get("type") == "tool_use" and b.get("name") == SEARCH_TOOL)
            ]
            if not any(b.get("type") in ("text", "tool_use", "tool_result") for b in content):
                continue
            out.append(m if len(content) == len(m.content) else Message(
                m.id, m.role, content, m.session, m.retrieved, m.synthetic
            ))
        return out

    def _search(self, args: dict) -> str:
        query = str(args.get("query") or "").strip()
        if not query:
            return 'Error: pass {"query": "..."} with keywords to search for.'
        try:
            k = int(args.get("k") or self.default_k)
        except (TypeError, ValueError):
            k = self.default_k
        k = max(1, min(self.max_k, k))
        self.search_calls += 1
        msgs = self._corpus()
        texts = [self.transcript.render([m]) for m in msgs]
        hits = bm25_rank(tokenize(query), [tokenize(t) for t in texts])[:k]
        if not hits:
            return f"No earlier messages match {query!r}."
        out = [f"Top {len(hits)} earlier messages for {query!r} (verbatim, best first):"]
        used = estimate_tokens(out[0])
        budget = self.result_budget
        for rank, (i, _score) in enumerate(hits):
            s = texts[i]
            cost = estimate_tokens(s)
            if used + cost > budget:
                room = int((budget - used) * CHARS_PER_TOKEN) - 200
                if room > 300:
                    out.append(s[:room] + "\n...[message cut]")
                out.append(
                    f"[TRUNCATED: results exceeded the budget of {budget} tokens; "
                    f"{len(hits) - rank - (1 if room > 300 else 0)} more matches not shown. "
                    "Use a more specific query or a smaller k.]"
                )
                break
            out.append(s)
            used += cost
        return "\n".join(out)

    def compact(
        self, ctx: LiveContext, session: int, step: int
    ) -> tuple[LiveContext, CompactionEvent]:
        before = estimate_tokens(ctx.to_api_messages(self.transcript))
        head, tail = split_tail(ctx, self.transcript, self.config.keep_last)
        # Same pointer to the task instructions that indexed retention's notice gives.
        first_task = next(
            (m.id for m in self.transcript.messages if m.role == "user" and not m.synthetic), None
        )
        hint = (
            f"Your original task instructions are in message {first_task} (search_history "
            "with terms from the task, e.g. 'investigation brief', if unsure about requirements). "
            if first_task
            else ""
        )
        note = self.transcript.append(
            "user",
            RESUME_NOTICE.format(dropped=len(head), task_hint=hint),
            session=session + 1,
            synthetic=True,
        )
        new = LiveContext([note.id] + tail)
        after = estimate_tokens(new.to_api_messages(self.transcript))
        return new, CompactionEvent(step, before, after, detail={"dropped": len(head), "kept": len(tail)})
