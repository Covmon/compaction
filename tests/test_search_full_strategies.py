"""search (BM25 retrieval baseline) and full (no compaction) strategies."""

import itertools

from test_agent import Toy, reader_script

from compaction.agent import Agent, AgentConfig
from compaction.llm import ScriptedLLM, tool_response
from compaction.strategies import make_strategy
from compaction.strategies.search import bm25_rank, tokenize
from compaction.tokens import estimate_tokens


def test_bm25_prefers_rare_matching_terms():
    docs = [tokenize(t) for t in ["alpha beta beta", "INC-3347 resolved by Ada", "gamma"]]
    ranked = bm25_rank(tokenize("who resolved inc-3347"), docs)
    assert ranked[0][0] == 1
    assert all(i != 2 for i, _ in ranked)  # no overlap -> not returned
    assert bm25_rank([], docs) == [] and bm25_rank(["x"], []) == []


class SearchToy(Toy):
    """Each read returns a distinct, searchable file."""

    def _read(self, a):
        return f"FILE f{a['i']}.log secret-code-{a['i'] * 7} " + ("lorem ipsum " * (self.blob // 12))


def search_script(n_reads, query):
    """Read n files, search once, then submit."""
    state = {"i": 0}

    def fn(messages, tools, purpose):
        i = state["i"]
        state["i"] += 1
        if i < n_reads:
            return tool_response("read", {"i": i})
        if i == n_reads:
            return tool_response("search_history", {"query": query, "k": 1})
        return tool_response("submit_answer", {"x": "1"})

    return fn


def test_search_compacts_and_retrieves_dropped_message():
    cfg = AgentConfig(context_cap=3000, keep_last=4, max_steps=60)
    llm = ScriptedLLM(search_script(14, "f1.log"))
    strat = make_strategy("search")
    res = Agent(llm, SearchToy(), strat, cfg).run()
    assert res.error is None, res.error
    assert len(res.compactions) >= 3 and not res.hit_cap_violation
    assert strat.search_calls == 1
    reqs = [r for r in llm.requests if r["purpose"] == "agent"]
    for r in reqs:
        assert estimate_tokens(r["system"]) + estimate_tokens(r["tools"]) + estimate_tokens(r["messages"]) <= cfg.context_cap
        assert all(a["role"] != b["role"] for a, b in itertools.pairwise(r["messages"]))
    # f1 was read early and dropped; the search brought it back verbatim.
    assert "secret-code-7" in str(reqs[-1]["messages"])
    # The result is stored as a retrieved copy, so later searches skip it.
    retrieved = [m for m in strat.transcript.messages if m.retrieved]
    assert len(retrieved) == 1
    corpus_ids = {m.id for m in strat._corpus()}
    assert retrieved[0].id not in corpus_ids
    # The agent's own search call is not searchable either (it would match itself).
    assert "search_history" not in strat.transcript.render(strat._corpus())
    # Repeating the query still returns the file, not the earlier search call.
    assert "secret-code-7" in strat._search({"query": "f1.log", "k": 1})


def test_search_result_budget_and_bad_input():
    cfg = AgentConfig(context_cap=3000, keep_last=4, max_steps=60)
    strat = make_strategy("search")
    Agent(ScriptedLLM(reader_script(8)), SearchToy(), strat, cfg).run()
    out = strat._search({"query": "lorem ipsum", "k": 8})
    assert "TRUNCATED" in out
    assert estimate_tokens(out) <= strat.result_budget + 100
    assert strat._search({"query": " "}).startswith("Error")
    assert "No earlier messages" in strat._search({"query": "zzzzunmatched"})


def test_full_never_compacts_with_large_cap():
    cfg = AgentConfig(context_cap=100_000, keep_last=4, max_steps=60)
    res = Agent(ScriptedLLM(reader_script(14)), Toy(), make_strategy("full"), cfg).run()
    assert res.error is None and res.compactions == [] and not res.hit_cap_violation


def test_full_falls_back_to_hard_cap_when_cap_too_small():
    cfg = AgentConfig(context_cap=3000, keep_last=4, max_steps=60)
    res = Agent(ScriptedLLM(reader_script(14)), Toy(), make_strategy("full"), cfg).run()
    assert res.compactions == [] and res.hit_cap_violation
