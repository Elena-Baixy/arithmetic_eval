"""Sum Claude Code token usage per repo and per evaluator agent.

Source: the final `result` event of each agent's stream-json log
(runs/<task>_claude_rerun/logs/<prompt>_claude.stream.jsonl). Its `modelUsage`
block covers the whole session including subagents, for every model used.
Input is reported three ways because Claude Code caches prompts:
  uncached input, cache writes, cache reads; total_input is their sum.
Writes token_usage.json and token_usage.md next to the runs directory.
"""
import json, glob, os, sys
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
def partial_usage(path):
    """Usage of an attempt that never reached its result event (killed): sum the
    per-message usage of assistant events, one count per message id."""
    seen = {}
    for line in open(path):
        if not line.startswith("{"):
            continue
        try:
            ev = json.loads(line)
        except json.JSONDecodeError:
            continue
        if ev.get("type") == "result":
            mu = ev.get("modelUsage", {})
            return {"input_uncached": sum(m.get("inputTokens", 0) for m in mu.values()),
                    "cache_write": sum(m.get("cacheCreationInputTokens", 0) for m in mu.values()),
                    "cache_read": sum(m.get("cacheReadInputTokens", 0) for m in mu.values()),
                    "output": sum(m.get("outputTokens", 0) for m in mu.values())}
        if ev.get("type") == "assistant":
            m = ev.get("message", {})
            if m.get("usage"):
                seen[m.get("id")] = m["usage"]
    return {"input_uncached": sum(u.get("input_tokens", 0) for u in seen.values()),
            "cache_write": sum(u.get("cache_creation_input_tokens", 0) for u in seen.values()),
            "cache_read": sum(u.get("cache_read_input_tokens", 0) for u in seen.values()),
            "output": sum(u.get("output_tokens", 0) for u in seen.values())}

PROMPTS = ["code_evaluation", "consistency_evaluation", "generalization_test", "replicator_model", "replicator_evaluator"]
out = {}
for task in ["filter", "interpdetect", "arithmetic"]:
    run = os.path.join(R, "runs", f"{task}_claude_rerun")
    rows = {}
    for p in PROMPTS:
        f = os.path.join(run, "logs", f"{p}_claude.stream.jsonl")
        row = {"status": "missing"}
        if os.path.exists(f):
            result = None; turns = 0; dur = 0
            for line in open(f):
                line = line.strip()
                if not line.startswith("{"):
                    continue
                try:
                    ev = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if ev.get("type") == "result":
                    # a session can emit several result events (it resumes when a background
                    # command finishes); modelUsage is cumulative, turns and duration are not
                    result = ev; turns += ev.get("num_turns", 0); dur += ev.get("duration_ms", 0)
            if result is None:
                row = {"status": "no result event (running or killed)"}
            else:
                mu = result.get("modelUsage", {})
                row = {
                    "status": result.get("subtype", "?"),
                    "is_error": result.get("is_error"),
                    "num_turns": turns,
                    "duration_min": round(dur / 60000, 1),
                    "input_uncached": sum(m.get("inputTokens", 0) for m in mu.values()),
                    "cache_write": sum(m.get("cacheCreationInputTokens", 0) for m in mu.values()),
                    "cache_read": sum(m.get("cacheReadInputTokens", 0) for m in mu.values()),
                    "output": sum(m.get("outputTokens", 0) for m in mu.values()),
                    "cost_usd_list_price": round(result.get("total_cost_usd", 0), 2),
                    "models": sorted(mu.keys()),
                }
                row["total_input"] = row["input_uncached"] + row["cache_write"] + row["cache_read"]
        # earlier attempts cut short by a node failure or resubmission
        ab = [partial_usage(a) for a in sorted(glob.glob(os.path.join(run, "logs", f"{p}_claude.stream.attempt*.jsonl")))]
        row["aborted_attempts"] = len(ab)
        row["aborted_total_input"] = sum(a["input_uncached"] + a["cache_write"] + a["cache_read"] for a in ab)
        row["aborted_output"] = sum(a["output"] for a in ab)
        rows[p] = row
    keys = ["input_uncached", "cache_write", "cache_read", "total_input", "output", "cost_usd_list_price", "aborted_total_input", "aborted_output"]
    tot = {k: round(sum(r.get(k, 0) for r in rows.values()), 2) for k in keys}
    tot["agents_with_result"] = sum(1 for r in rows.values() if "output" in r)
    out[task] = {"agents": rows, "total": tot}
json.dump(out, open(os.path.join(R, "token_usage.json"), "w"), indent=2)
L = ["| repo | agent | status | turns | min | uncached input | cache write | cache read | total input | output | list-price $ | aborted attempts: n / input / output |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
for task, d in out.items():
    for p, r in d["agents"].items():
        if "output" in r:
            L.append(f"| {task} | {p} | {r['status']} | {r['num_turns']} | {r['duration_min']} | {r['input_uncached']:,} | {r['cache_write']:,} | {r['cache_read']:,} | {r['total_input']:,} | {r['output']:,} | {r['cost_usd_list_price']} | {r['aborted_attempts']} / {r['aborted_total_input']:,} / {r['aborted_output']:,} |")
        else:
            L.append(f"| {task} | {p} | {r['status']} | | | | | | | | | {r['aborted_attempts']} / {r['aborted_total_input']:,} / {r['aborted_output']:,} |")
    t = d["total"]
    L.append(f"| **{task}** | **total ({t['agents_with_result']}/5 agents)** | | | | {int(t['input_uncached']):,} | {int(t['cache_write']):,} | {int(t['cache_read']):,} | {int(t['total_input']):,} | {int(t['output']):,} | {t['cost_usd_list_price']} | {int(t['aborted_total_input']):,} / {int(t['aborted_output']):,} |")
open(os.path.join(R, "token_usage.md"), "w").write("\n".join(L) + "\n")
print("\n".join(L))
