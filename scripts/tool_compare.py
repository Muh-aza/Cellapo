"""Comparison with published LLM annotation tools, run AS PUBLISHED (their own Python packages and prompts),
on exactly the same clusters and markers, with the same local LLM (Qwen3-32B via vLLM).

  mLLMCelltype  (pip: mllmcelltype)  annotate_clusters(): one prompt per cohort, top 10 markers (its default)
  CASSIA        (pip: CASSIA)        runCASSIA_batch(): multi-agent annotation per cluster, top 50 markers (its default)

Data protection (NIH NOT-OD-25-081):
  * every request goes to a local relay on 127.0.0.1:18001 that forwards ONLY to the local vLLM server
    (localhost:18000) and switches Qwen3 "thinking" off, as for our own pipeline;
  * all other network access is blocked for this process: HTTP(S)_PROXY points to a closed local port and
    only localhost is exempt, so a package cannot reach any external service by mistake;
  * CASSIA gene-ID conversion (external lookup) is switched off; no API keys for external providers exist.

  python -u scripts/tool_compare.py --config config/hlca.yaml          (lung, public data)
  python -u scripts/tool_compare.py --config config/full12_extpanel.yaml   (brain)
Writes <out>/tool_compare_scores.csv and prints a paired comparison with the final pipeline.
"""
import os
os.environ["HTTP_PROXY"] = os.environ["HTTPS_PROXY"] = os.environ["http_proxy"] = os.environ["https_proxy"] = "http://127.0.0.1:9"
os.environ["NO_PROXY"] = os.environ["no_proxy"] = "localhost,127.0.0.1"
for k in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "OPENROUTER_API_KEY", "GOOGLE_API_KEY", "DEEPSEEK_API_KEY", "CUSTOMIZED_API_KEY"):
    os.environ.pop(k, None)

import argparse
import json
import sys
import tempfile
import threading
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from llmanno.cli import _cfg, _out                        # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="config/hlca.yaml")
ap.add_argument("--tools", nargs="*", default=["mllmcelltype", "cassia"])
ap.add_argument("--datasets", nargs="*", default=None)
ap.add_argument("--upstream", default="http://localhost:18000")
ap.add_argument("--relay-port", type=int, default=18001)
args = ap.parse_args()

cfg = _cfg(args.config)                                   # brain or lung (level: lung switches classes/rules)
from llmanno import standardize as st                     # noqa: E402
from llmanno.markers import load_clusters                 # noqa: E402
from llmanno.scoring import score                         # noqa: E402

MODEL = cfg["llm"]["model"]
KEY = os.environ.get("VLLM_API_KEY") or (Path.home() / ".vllm_key").read_text().strip()
LUNG = cfg.get("level") == "lung"
TISSUE = "lung" if LUNG else "brain (prefrontal cortex)"
out, mp = _out(cfg), cfg["optimize"]["min_cluster_purity"]
work = Path(tempfile.mkdtemp(prefix="toolcmp_", dir=str(out)))


class Relay(BaseHTTPRequestHandler):
    """Forward chat-completion requests to the local vLLM server only; thinking off; our API key."""
    def log_message(self, *a):
        pass

    def _send(self, code, body, ctype="application/json"):
        self.send_response(code); self.send_header("Content-Type", ctype); self.send_header("Content-Length", str(len(body)))
        self.end_headers(); self.wfile.write(body)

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
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))      # local only, never a proxy
        try:
            with opener.open(req, timeout=600) as r:
                self._send(r.status, r.read())
        except urllib.error.HTTPError as e:
            self._send(e.code, e.read())


srv = ThreadingHTTPServer(("127.0.0.1", args.relay_port), Relay)
threading.Thread(target=srv.serve_forever, daemon=True).start()
RELAY = f"http://127.0.0.1:{args.relay_port}/v1"


def mllm(clusters):
    from mllmcelltype import annotate_clusters
    mg = {str(c): list(g[:10]) for c, g in clusters.items()}
    # model name without "/" so the package keeps provider "qwen"; the relay sends the request to the local model
    res = annotate_clusters(mg, species="human", tissue=TISSUE, provider="qwen", model=MODEL.split("/")[-1].lower(),
                            api_key=KEY, base_urls={"qwen": RELAY + "/chat/completions"}, use_cache=False,
                            log_dir=str(work / "mllm_logs"))
    return {c: (v.get("cell_type") if isinstance(v, dict) else v) for c, v in res.items()}


def cassia(clusters, tag):
    import CASSIA
    os.environ["CUSTOMIZED_API_KEY"] = KEY
    df = pd.DataFrame({"cluster": list(clusters), "markers": [", ".join(g[:50]) for g in clusters.values()]})
    name = str(work / f"cassia_{tag}")
    CASSIA.runCASSIA_batch(df, output_name=name + ".json", n_genes=50, model=MODEL, temperature=0, tissue=TISSUE,
                           species="human", provider=RELAY, max_workers=8, validate_api_key_before_start=False,
                           auto_convert_ids=False, verbose=False)
    s = pd.read_csv(name + "_summary.csv")
    def pick(r):
        g = str(r.get("Predicted General Cell Type", ""))
        if st.standardize(g) in st.CLASSES:
            return g
        d = str(r.get("Predicted Detailed Cell Type", "")).split(",")[0]
        return d if st.standardize(d) in st.CLASSES else g
    return {str(r["Cluster ID"]): pick(r) for _, r in s.iterrows()}


rows, raw = [], []
for d in (args.datasets or list(cfg["datasets"])):
    ref, _ = load_clusters(out / "markers" / f"{d}.json")
    clusters = {str(r.cluster): list(r.markers) for r in ref.itertuples(index=False)}
    for tool in args.tools:
        try:
            ans = mllm(clusters) if tool == "mllmcelltype" else cassia(clusters, d)
        except Exception as e:
            print(f"{d} {tool} FAILED: {type(e).__name__}: {e}", flush=True); continue
        ann = ref[["cluster", "n_cells", "truth", "purity"]].copy()
        ann["raw"] = ann["cluster"].astype(str).map(ans).fillna("")
        ann["pred"] = ann["raw"].map(st.standardize)
        ann["repeat_agreement"] = 1.0
        raw += [{"dataset": d, "tool": tool, "cluster": c, "raw": a, "pred": p} for c, a, p in zip(ann.cluster, ann.raw, ann.pred)]
        s = score(ann, mp)
        rows.append({"dataset": d, "name": cfg["datasets"][d]["name"], "prompt": tool, **s})
        print(f"{d} {tool}: macro-F1 {s['macro_f1']:.3f}, accuracy {s['accuracy']:.3f}, "
              f"answered {(ann.raw != '').sum()}/{len(ann)}", flush=True)

t = pd.DataFrame(rows); t.to_csv(out / "tool_compare_scores.csv", index=False)
r = pd.DataFrame(raw, columns=["dataset", "tool", "cluster", "raw", "pred"])
print("\nunmapped answers (counted as wrong):", r.loc[~r.pred.isin(st.CLASSES), "raw"].value_counts().head(15).to_dict())
fin = []
for h in ("main", "swap"):
    for k, p in (("check", "optimized+check"), ("resolve", "default")):
        f = out / f"test_scores_{h}_{k}.csv"
        if f.exists():
            x = pd.read_csv(f); fin.append(x[x.prompt == p][["dataset", "prompt", "macro_f1", "accuracy"]])
if fin and len(t):
    from scipy.stats import wilcoxon
    allp = pd.concat([t[["dataset", "prompt", "macro_f1", "accuracy"]], pd.concat(fin)])
    print("\nMean over held-out cohorts:\n" + allp.groupby("prompt")[["macro_f1", "accuracy"]].mean().round(3).to_string())
    w = allp.pivot_table(index="dataset", columns="prompt", values="macro_f1")
    for tool in t.prompt.unique():
        if "optimized+check" in w:
            dd = (w["optimized+check"] - w[tool]).dropna()
            if len(dd) and (dd != 0).any():
                print(f"final pipeline vs {tool}: better {(dd > 0).sum()}/{len(dd)}, mean {dd.mean():+.3f}, P = {wilcoxon(dd).pvalue:.4f}")
srv.shutdown()
