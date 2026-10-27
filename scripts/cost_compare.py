"""A1 · Compute cost: LLM calls, tokens and wall-clock time per cohort for CellAPO, mLLMCelltype and CASSIA,
measured on the SAME clusters with the SAME local model (Qwen3-32B via vLLM), nothing cached.

Every request goes through a local counting relay (127.0.0.1:18003 -> localhost:18000 only) that records the
prompt and completion tokens reported by vLLM. External network is blocked for this process (as in tool_compare.py).
CellAPO = frozen optimized prompt (each study with the prompt of the split where it is held out) + constrained
re-query + marker-consistency check, run with a fresh empty cache. One-time optimization cost is reported separately
(trials x tuning clusters, from the saved optimization history; it is paid once, not per cohort).

  ~/tools_env/bin/python -u scripts/cost_compare.py                          lung, 11 public HLCA studies (default)
  ~/tools_env/bin/python -u scripts/cost_compare.py --config config/full12_extpanel.yaml --datasets D7 D8   brain subset
Writes <out>/cost_compare.csv (per method x cohort) and cost_compare_summary.csv.
"""
import os
os.environ["HTTP_PROXY"] = os.environ["HTTPS_PROXY"] = os.environ["http_proxy"] = os.environ["https_proxy"] = "http://127.0.0.1:9"
os.environ["NO_PROXY"] = os.environ["no_proxy"] = "localhost,127.0.0.1"
for k in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "OPENROUTER_API_KEY", "GOOGLE_API_KEY", "DEEPSEEK_API_KEY", "CUSTOMIZED_API_KEY"):
    os.environ.pop(k, None)

import argparse                                                    # noqa: E402
import json                                                        # noqa: E402
import sys                                                         # noqa: E402
import tempfile                                                    # noqa: E402
import threading                                                   # noqa: E402
import time                                                        # noqa: E402
import urllib.request                                              # noqa: E402
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer  # noqa: E402
from pathlib import Path                                           # noqa: E402

import pandas as pd                                                # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from llmanno.cli import _cfg, _client, _load, _out, _split          # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="config/hlca.yaml")
ap.add_argument("--datasets", nargs="*", default=None)
ap.add_argument("--methods", nargs="*", default=["CellAPO", "mLLMCelltype", "CASSIA"])
ap.add_argument("--upstream", default="http://localhost:18000")
ap.add_argument("--relay-port", type=int, default=18003)
args = ap.parse_args()

cfg = _cfg(args.config)
from llmanno import lung as _lung                                 # noqa: E402
from llmanno import standardize as st                              # noqa: E402
from llmanno.annotate import annotate                              # noqa: E402
from llmanno.llm import parse_answer                               # noqa: E402
from llmanno.markers import load_clusters                          # noqa: E402
from llmanno.prompts import CLASS_NAMES, PromptSpec, render        # noqa: E402

MODEL = cfg["llm"]["model"]
KEY = os.environ.get("VLLM_API_KEY") or (Path.home() / ".vllm_key").read_text().strip()
TISSUE = "lung" if _lung.ACTIVE else "brain (prefrontal cortex)"
out = _out(cfg)
work = Path(tempfile.mkdtemp(prefix="costcmp_", dir=str(out)))
LOCK = threading.Lock()
PHASE = {"tag": None}
REQ = []                                                           # one row per LLM request


class Relay(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, code, body):
        self.send_response(code); self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)

    def do_GET(self):
        self._send(200, json.dumps({"object": "list", "data": [{"id": MODEL, "object": "model"}]}).encode())

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])) or b"{}")
        body["model"] = MODEL
        body.setdefault("chat_template_kwargs", {})["enable_thinking"] = False
        body["stream"] = False
        body.pop("reasoning_effort", None); body.pop("reasoning", None)
        req = urllib.request.Request(args.upstream.rstrip("/") + "/v1/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json", "Authorization": f"Bearer {KEY}"})
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        t0 = time.time()
        try:
            with opener.open(req, timeout=900) as r:
                raw = r.read(); code = r.status
        except urllib.error.HTTPError as e:
            raw, code = e.read(), e.code
        try:
            u = json.loads(raw).get("usage") or {}
        except ValueError:
            u = {}
        with LOCK:
            REQ.append({"tag": PHASE["tag"], "status": code, "seconds": time.time() - t0,
                        "prompt_tokens": u.get("prompt_tokens", 0), "completion_tokens": u.get("completion_tokens", 0)})
        self._send(code, raw)


srv = ThreadingHTTPServer(("127.0.0.1", args.relay_port), Relay)
threading.Thread(target=srv.serve_forever, daemon=True).start()
RELAY = f"http://127.0.0.1:{args.relay_port}/v1"

# ---- CellAPO: fresh cache, every call through the relay ----
cfg["llm"]["base_url"] = RELAY
cfg["project"]["cache_dir"] = str(work / "cache")
CHECK = _lung.CHECK_GENES if _lung.ACTIVE else {
    "Exc": ["SLC17A7", "SATB2"], "Inh": ["GAD1", "GAD2"], "Oli": ["MBP", "MOBP"], "OPC": ["PDGFRA", "CSPG4"],
    "Ast": ["AQP4", "GJA1"], "Mic": ["P2RY12", "CSF1R"], "End": ["CLDN5", "FLT1"], "VLMC/Per": ["PDGFRB", "DCN"]}
NOTE = ("\n\nCheck against a fixed textbook marker panel measured in this cluster: the {top} genes {tg} are expressed in "
        "{tp} of " + ("cells" if _lung.ACTIVE else "nuclei") + ", while the textbook genes of your answer ({ans}: {ag}) are expressed in {ap}. "
        "Reconsider all the evidence and answer again with exactly one of: " + "; ".join(CLASS_NAMES[c] for c in st.CLASSES)
        + ". Answer with the cell type name only.")


def pct(p, gs):
    return ", ".join(f"{g} {round(100 * p.get(g, 0))}%" for g in gs)


def cellapo(d, spec, client, clusters):
    ann = annotate(clusters, client, spec, cfg["llm"]["n_repeats"], resolve=True)
    asks = []
    for _, r in ann.iterrows():                       # marker-consistency check (same rule as scripts/panel_check.py)
        p = r.get("panel") if isinstance(r.get("panel"), dict) else {}
        if not p or r["pred"] not in CHECK:
            continue
        sc = {k: sum(p.get(g, 0) for g in gs) / 2 for k, gs in CHECK.items()}
        top = max(sc, key=sc.get)
        if top != r["pred"] and sc[top] >= 0.30 and sc[r["pred"]] < 0.15:
            stt = {k: r[k] for k in ("pct", "logfc", "neg_markers", "panel") if k in r and r[k] is not None}
            sy, us = render(spec, r["markers"], **stt)
            asks.append((sy, us + NOTE.format(top=CLASS_NAMES[top], tg=", ".join(CHECK[top]), tp=pct(p, CHECK[top]),
                                              ans=CLASS_NAMES[r["pred"]], ag=", ".join(CHECK[r["pred"]]), ap=pct(p, CHECK[r["pred"]])), 0))
    client.complete_many(asks)


def mllm(clusters):
    from mllmcelltype import annotate_clusters
    mg = {str(c): list(g[:10]) for c, g in clusters.items()}
    annotate_clusters(mg, species="human", tissue=TISSUE, provider="qwen", model=MODEL.split("/")[-1].lower(),
                      api_key=KEY, base_urls={"qwen": RELAY + "/chat/completions"}, use_cache=False,
                      log_dir=str(work / "mllm_logs"))


def cassia(clusters, tag):
    import CASSIA
    os.environ["CUSTOMIZED_API_KEY"] = KEY
    df = pd.DataFrame({"cluster": list(clusters), "markers": [", ".join(g[:50]) for g in clusters.values()]})
    CASSIA.runCASSIA_batch(df, output_name=str(work / f"cassia_{tag}.json"), n_genes=50, model=MODEL, temperature=0,
                           tissue=TISSUE, species="human", provider=RELAY, max_workers=8,
                           validate_api_key_before_start=False, auto_convert_ids=False, verbose=False)


ids = args.datasets or list(cfg["datasets"])
spec_of = {}
for half, swap in (("main", False), ("swap", True)):
    f = out / f"best_prompt_macro_f1_{half}.json"
    if f.exists():
        for d in _split(cfg, swap)[1]:
            spec_of[d] = PromptSpec(**json.loads(f.read_text()))
client = _client(cfg, ids) if "CellAPO" in args.methods else None
data = _load(cfg, ids)
times = []
for d in ids:
    ref, _ = load_clusters(out / "markers" / f"{d}.json")
    gl = {str(r.cluster): list(r.markers) for r in ref.itertuples(index=False)}
    for m in args.methods:
        if m == "CellAPO" and d not in spec_of:
            continue
        PHASE["tag"] = (m, d); t0 = time.time()
        try:
            {"CellAPO": lambda: cellapo(d, spec_of[d], client, data[d]), "mLLMCelltype": lambda: mllm(gl),
             "CASSIA": lambda: cassia(gl, d)}[m]()
            ok = True
        except Exception as e:
            print(f"{d} {m} FAILED: {type(e).__name__}: {e}", flush=True); ok = False
        times.append({"method": m, "dataset": d, "clusters": len(ref), "wall_seconds": time.time() - t0, "ok": ok})
        print(f"{d} {m}: {times[-1]['wall_seconds']:.0f} s", flush=True)
srv.shutdown()

R = pd.DataFrame(REQ)
R["method"] = R["tag"].map(lambda t: t[0] if t else None); R["dataset"] = R["tag"].map(lambda t: t[1] if t else None)
g = R.groupby(["method", "dataset"]).agg(calls=("status", "size"), failed_calls=("status", lambda s: int((s != 200).sum())),
                                         prompt_tokens=("prompt_tokens", "sum"), completion_tokens=("completion_tokens", "sum"))
T = pd.DataFrame(times).set_index(["method", "dataset"]).join(g).reset_index()
T["tokens"] = T.prompt_tokens + T.completion_tokens
T["tokens_per_cluster"] = T.tokens / T.clusters
T["seconds_per_cluster"] = T.wall_seconds / T.clusters
T.to_csv(out / "cost_compare.csv", index=False)
S = T[T.calls.fillna(0) > 0].groupby("method").agg(cohorts=("dataset", "size"), runs_with_error=("ok", lambda s: int((~s).sum())), clusters=("clusters", "sum"), calls=("calls", "sum"),
                                  prompt_tokens=("prompt_tokens", "sum"), completion_tokens=("completion_tokens", "sum"),
                                  wall_minutes=("wall_seconds", lambda s: s.sum() / 60))
S["calls_per_cluster"] = S.calls / S.clusters
S["tokens_per_cluster"] = (S.prompt_tokens + S.completion_tokens) / S.clusters
S["seconds_per_cluster"] = S.wall_minutes * 60 / S.clusters
# one-time optimization cost of CellAPO (paid once on the tuning cohorts)
opt = []
for half, swap in (("main", False), ("swap", True)):
    h = out / f"optimize_history_macro_f1_{half}.json"
    if h.exists():
        tune = _split(cfg, swap)[0]
        n_tune = sum(len(load_clusters(out / "markers" / f"{d}.json")[0]) for d in tune)
        opt.append({"half": half, "trials": len(json.loads(h.read_text())), "tuning_clusters": n_tune})
pd.set_option("display.width", 220)
print("\n===== Cost per method (same clusters, same local Qwen3-32B, nothing cached) =====")
print(S.round(2).to_string())
if "CellAPO" in S.index:
    for m in S.index.drop("CellAPO"):
        print(f"  {m} uses {S.loc[m, 'tokens_per_cluster'] / S.loc['CellAPO', 'tokens_per_cluster']:.1f}x the tokens "
              f"and {S.loc[m, 'seconds_per_cluster'] / S.loc['CellAPO', 'seconds_per_cluster']:.1f}x the time per cluster of CellAPO")
for o in opt:
    print(f"CellAPO one-time optimization ({o['half']}): {o['trials']} trials x {o['tuning_clusters']} tuning clusters "
          f"= up to {o['trials'] * o['tuning_clusters']:,} calls (repeated prompts cached)")
S.to_csv(out / "cost_compare_summary.csv")
print(f"\nok: {out}/cost_compare.csv, cost_compare_summary.csv")
