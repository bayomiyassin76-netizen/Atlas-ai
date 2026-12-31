#!/usr/bin/env python3
"""Atlas AI free server network manager.

Stdlib only. Tracks free services, quota use, training jobs and
checkpoints, enforces the no-card / no-paid rules, and sizes an
original model trained from random initialization.

It does NOT log into anything, hold keys, or start cloud jobs.
Launching stays a human/browser step; this tool decides what to
launch next and records what actually happened.
"""
import argparse, hashlib, json, math, os, sys
from datetime import datetime, timezone

HERE = os.path.dirname(os.path.abspath(__file__))
REGISTRY = os.path.join(HERE, "services.json")
STATE = os.path.join(HERE, "state.json")

RULES = [
    "no credit card", "no paid subscriptions", "no paid APIs",
    "no automatic paid upgrades", "no unauthorized resource usage",
    "never pretend free quotas are unlimited",
    "save every training checkpoint",
    "resume training when computing resources become available",
]

def load(path, default):
    if os.path.exists(path):
        with open(path) as f: return json.load(f)
    return default

def save(path, data):
    tmp = path + ".tmp"
    with open(tmp, "w") as f: json.dump(data, f, indent=2)
    os.replace(tmp, path)

def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")

def services():
    return load(REGISTRY, {"services": []})["services"]

def state():
    return load(STATE, {"quota_used": {}, "jobs": [], "checkpoints": [], "log": []})

def cmd_services(_):
    for s in services():
        print(f"{s['id']:12} {s['role']:28} quota: {s['quota']}")
        print(f"{'':12} use: {s['use']}")
        print(f"{'':12} catch: {s['catch']}")

def cmd_plan(_):
    print("ATLAS AI - FREE SERVER NETWORK")
    print("Goal: original model from random initialization, weights owned.")
    print("\nHonest shape: free GPUs cannot be merged into one cluster.")
    print("Kaggle + Colab take turns training the SAME checkpoint (no laptop training)")
    print("sequentially (checkpoint relay), never distributed together.")
    print("\nRules:")
    for r in RULES: print(" -", r)
    print("\nModel ladder (from scratch, ~20 tokens/parameter):")
    for name, params in [("Atlas-10M",10e6),("Atlas-50M",50e6),
                         ("Atlas-125M",125e6),("Atlas-350M",350e6)]:
        print(f" {name:12} {params/1e6:6.0f}M params  "
              f"~{20*params/1e9:.1f}B tokens  "
              f"fp16 weights {2*params/1e6:.0f} MB")

def cmd_size(a):
    p = a.params_m * 1e6
    tokens = 20 * p
    # Rough labelled estimates, tokens/sec for a small transformer.
    rates = {"kaggle_t4x2": 60000, "colab_t4": 30000, "laptop_5060": 40000}
    print(f"Atlas-{a.params_m:.0f}M from random initialization")
    print(f" training tokens (~20/param): {tokens/1e9:.2f}B")
    print(f" fp16 weights: {2*p/1e6:.0f} MB, AdamW checkpoint ~{16*p/1e9:.1f} GB")
    for k, r in rates.items():
        print(f" {k:14} est {tokens/r/3600:.1f} GPU-hours at ~{r//1000}k tok/s (estimate)")
    print(" Kaggle free quota ~30 GPU-hours/week, so divide by that")
    print(" for calendar weeks if Kaggle were the only engine.")

def cmd_quota(a):
    st = state()
    if a.service and a.hours is not None:
        st["quota_used"][a.service] = st["quota_used"].get(a.service, 0) + a.hours
        st["log"].append({"at": now(), "event": f"quota {a.service} +{a.hours}h"})
        save(STATE, st)
    for s in services():
        used = st["quota_used"].get(s["id"], 0)
        print(f"{s['id']:12} used {used}  quota: {s['quota']}")

def cmd_job(a):
    st = state()
    if a.action == "add":
        job = {"id": len(st["jobs"]) + 1, "title": a.title,
               "service": a.service, "status": "queued", "at": now()}
        st["jobs"].append(job); save(STATE, st)
        print("queued", job)
    elif a.action == "done":
        for j in st["jobs"]:
            if j["id"] == a.id: j["status"] = "done"
        save(STATE, st); print("done", a.id)
    else:
        for j in st["jobs"]: print(j)

def cmd_checkpoint(a):
    st = state()
    if a.path:
        h = hashlib.sha256()
        with open(a.path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""): h.update(chunk)
        rec = {"path": a.path, "sha256": h.hexdigest(),
               "bytes": os.path.getsize(a.path), "step": a.step,
               "service": a.service, "at": now()}
        st["checkpoints"].append(rec); save(STATE, st)
        print("recorded", rec)
    else:
        for c in st["checkpoints"]: print(c)

def cmd_next(_):
    st = state()
    queued = [j for j in st["jobs"] if j["status"] == "queued"]
    last = st["checkpoints"][-1] if st["checkpoints"] else None
    print("Resume from:", last["path"] if last else "random initialization (step 0)")
    print("Next job:", queued[0] if queued else "none queued - add one")
    print("Engine order: Kaggle (background commit) -> Colab (tab open)")
    print(" -> repeat. No laptop training (Yassin order); ZeroGPU demo only.")
    print("Before launching: confirm free plan, no card, quota left,")
    print("checkpoint saved to Hugging Face Hub + GitHub config backup.")

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("services").set_defaults(fn=cmd_services)
    sub.add_parser("plan").set_defaults(fn=cmd_plan)
    sub.add_parser("next").set_defaults(fn=cmd_next)
    s = sub.add_parser("size"); s.add_argument("params_m", type=float)
    s.set_defaults(fn=cmd_size)
    q = sub.add_parser("quota"); q.add_argument("service", nargs="?")
    q.add_argument("hours", type=float, nargs="?"); q.set_defaults(fn=cmd_quota)
    j = sub.add_parser("job"); j.add_argument("action", choices=["add","list","done"])
    j.add_argument("title", nargs="?", default=""); j.add_argument("--service", default="kaggle")
    j.add_argument("--id", type=int, default=0); j.set_defaults(fn=cmd_job)
    c = sub.add_parser("checkpoint"); c.add_argument("path", nargs="?")
    c.add_argument("--step", type=int, default=0); c.add_argument("--service", default="")
    c.set_defaults(fn=cmd_checkpoint)
    a = ap.parse_args(); a.fn(a)

if __name__ == "__main__":
    main()
