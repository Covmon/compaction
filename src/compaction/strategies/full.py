"""Ceiling: never compact. Run with a context cap above the task's peak context
(e.g. --context-cap 100000) to measure how well the agent does with everything in view."""

from __future__ import annotations

from ..context import LiveContext
from ..tokens import estimate_tokens
from .base import CompactionEvent, CompactionStrategy


class FullContextStrategy(CompactionStrategy):
    name = "full"

    def compact(
        self, ctx: LiveContext, session: int, step: int
    ) -> tuple[LiveContext, CompactionEvent]:
        # Returning the same context makes the Agent treat this as a no-op, so no
        # compaction is recorded; the hard cap still applies if the cap is too small.
        tokens = estimate_tokens(ctx.to_api_messages(self.transcript))
        return ctx, CompactionEvent(step, tokens, tokens)
