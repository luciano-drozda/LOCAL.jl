#!/usr/bin/env python3
"""Reads the result of a suite job or of a GPU job. Exit code 0: nothing failed. 1: something failed. 2: the file holds no result.

Usage: report.py RESULT.json
"""
import json, sys

d = json.load(open(sys.argv[1]))
if isinstance(d, dict):
    d = d.get("output", d)

if isinstance(d, dict) and "tasks" in d:
    print(f"suite: julia {d.get('julia')}, {d['n_tasks']} tasks, {d['n_failed']} failed, {round(d.get('run_s', 0))} s")
    for name, f in d["failed"].items():
        print(f"  FAILED {name} (exit code {f['rc']})")
        for line in f["fail_lines"][:5] or f["tail"].split("\n")[-5:]:
            print("     ", line)
    # a task that passes can still print NOT OK: validate_zerotrip does so for its known gap
    for name, t in d["tasks"].items():
        if name not in d["failed"] and "NOT OK" in t.get("last", ""):
            print(f"  note {name}: {t['last']}")
    sys.exit(1 if d["n_failed"] or not d["n_tasks"] else 0)

if isinstance(d, dict) and "configs" in d:
    print(f"gpu: {d['device'] or 'no device (CPU stand-in)'}, {d['seeds_done']} of {d.get('seeds_asked', '?')} seeds, {d['seconds']} s (warm-up {d.get('warmup_s', '?')} s), {d['processes']} process(es)")
    print("  status", d["status"])
    print("  configs", d["configs"])
    bad_corpus = [l for l in d["corpus"] if any(k in l for k in ("=wrong", "=crash", "harness_error", "primal_error"))]
    problems = [l for l in d["problems"] if any(k in l for k in ("=wrong", "=crash", "harness_error"))]
    for title, rows in (("died", d["died"]), ("seed with a failure", problems), ("corpus kernel with a failure", bad_corpus)):
        for line in rows:
            print(f"  {title}: {line[:300]}")
    # the control is an old STADE.jl: failures are what it should show, and on a GPU a control with none means that the harness is blind
    blind = False
    if d["control"]:
        seen = sum(("=wrong" in l or "=crash" in l) for l in d["control"])
        print(f"  control: {seen} of {len(d['control'])} runs of the old version fail")
        blind = bool(d["device"]) and not seen
    nothing = not d["seeds_done"] or not d["corpus"]
    if nothing:
        print("  the seeds or the corpus did not run", d["log_tail"][-600:])
    sys.exit(1 if d["died"] or problems or bad_corpus or nothing or blind else 0)

print("no result of a known kind:", str(d)[:2000])
sys.exit(2)
