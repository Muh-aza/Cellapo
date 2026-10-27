"""Panel C — LLM clients with on-disk caching.

Providers: openai, anthropic, gemini, vllm (any OpenAI-compatible server), mock (offline oracle
for testing the pipeline; it is NOT a benchmark result). Only gene symbols leave the server.
API keys come from environment variables: OPENAI_API_KEY, ANTHROPIC_API_KEY, GEMINI_API_KEY.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import threading
from pathlib import Path


EXTERNAL_PROVIDERS = {"openai", "anthropic", "gemini"}
LOCAL_PROVIDERS = {"vllm", "mock"}


def check_nih_compliance(provider: str, base_url: str | None, datasets: dict) -> None:
    """NIH NOT-OD-25-081: controlled-access data, and anything derived from it (marker gene lists
    included), must not be sent to third-party generative AI tools. Refuse external providers when
    any dataset in use is not explicitly marked access: open. Datasets without an access field are
    treated as controlled."""
    controlled = [d for d, info in datasets.items() if info.get("access", "controlled") != "open"]
    if provider in EXTERNAL_PROVIDERS and controlled:
        raise PermissionError(
            f"provider '{provider}' is a third-party API, but these datasets are controlled-access "
            f"(or unmarked): {controlled}. Use a locally hosted model (provider: vllm) or restrict the "
            f"run to datasets with access: open. See NIH NOT-OD-25-081.")
    if provider == "vllm" and base_url and controlled:
        host = base_url.split("//")[-1].split("/")[0].split(":")[0]
        private = (host in ("localhost", "127.0.0.1") or host.startswith(("10.", "192.168.", "172."))
                   or host.startswith("129.106.")   # UTHealth Houston internal servers
                   or "." not in host)   # bare lab hostname, e.g. sbcphadlp004
        if not private:
            print(f"WARNING: vLLM endpoint {host} is not a local/private address; make sure it runs on "
                  f"your NIST SP 800-171-compliant servers before sending controlled-access derived data.")


class LLMClient:
    def __init__(self, provider: str, model: str, cache_dir: str | Path, temperature: float = 0,
                 max_tokens: int = 300, base_url: str | None = None, enable_thinking: bool | None = None):
        self.provider, self.model = provider, model
        self.enable_thinking = enable_thinking   # Qwen3-style reasoning on/off (vLLM only)
        self.temperature, self.max_tokens, self.base_url = temperature, max_tokens, base_url
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.usage = {"calls": 0, "cached": 0, "input_tokens": 0, "output_tokens": 0}
        self._client = None
        self.max_workers = 1 if provider == "mock" else 32
        import threading
        self._lock = threading.Lock()

    # ---- public -----------------------------------------------------------------------------
    def complete(self, system: str, user: str, repeat: int = 0) -> str:
        key = hashlib.sha256(json.dumps(
            [self.provider, self.model, self.temperature, system, user, repeat, self.enable_thinking]).encode()).hexdigest()
        path = self.cache_dir / f"{key}.json"
        if path.exists():
            try:  # a file half-written by a parallel run is treated as a miss
                text = json.loads(path.read_text())["text"]
                with self._lock:
                    self.usage["cached"] += 1
                return text
            except (ValueError, KeyError):
                pass
        if self.provider == "mock":
            text, n_in, n_out = mock_oracle(system, user, repeat), len((system + user).split()), 12
        else:
            text, n_in, n_out = getattr(self, f"_call_{self.provider}")(system, user)
        with self._lock:
            self.usage["calls"] += 1
            self.usage["input_tokens"] += n_in
            self.usage["output_tokens"] += n_out
        tmp = path.with_suffix(f".{os.getpid()}.{threading.get_ident()}.tmp")
        tmp.write_text(json.dumps({"text": text, "system": system, "user": user, "model": self.model}))
        os.replace(tmp, path)  # atomic: parallel runs never see a partial file
        return text

    def complete_many(self, jobs: list[tuple[str, str, int]]) -> list[str]:
        """Run (system, user, repeat) jobs concurrently; results keep the input order."""
        if self.max_workers <= 1 or len(jobs) <= 1:
            return [self.complete(*j) for j in jobs]
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(self.max_workers) as ex:
            return list(ex.map(lambda j: self.complete(*j), jobs))

    # ---- providers --------------------------------------------------------------------------
    def _call_openai(self, system, user, extra_body=None):
        from openai import OpenAI
        if self._client is None:
            self._client = OpenAI(base_url=self.base_url) if self.base_url else OpenAI()
        msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": user}]
        r = self._client.chat.completions.create(model=self.model, messages=msgs,
                                                 temperature=self.temperature, max_tokens=self.max_tokens,
                                                 **({"extra_body": extra_body} if extra_body else {}))
        u = r.usage
        return r.choices[0].message.content, getattr(u, "prompt_tokens", 0), getattr(u, "completion_tokens", 0)

    def _call_vllm(self, system, user):
        if not self.base_url:
            raise ValueError("vllm provider needs llm.base_url (OpenAI-compatible endpoint)")
        if self._client is None:   # private server key: $VLLM_API_KEY, else ~/.vllm_key, else none
            from openai import OpenAI
            kf = Path("~/.vllm_key").expanduser()
            key = os.environ.get("VLLM_API_KEY") or (kf.read_text().strip() if kf.exists() else "EMPTY")
            self._client = OpenAI(base_url=self.base_url, api_key=key)
        extra = ({"chat_template_kwargs": {"enable_thinking": bool(self.enable_thinking)}}
                 if self.enable_thinking is not None else None)
        return self._call_openai(system, user, extra_body=extra)

    def _call_anthropic(self, system, user):
        import anthropic
        self._client = self._client or anthropic.Anthropic()
        r = self._client.messages.create(model=self.model, system=system or anthropic.NOT_GIVEN,
                                         max_tokens=self.max_tokens, temperature=self.temperature,
                                         messages=[{"role": "user", "content": user}])
        text = "".join(b.text for b in r.content if getattr(b, "type", "") == "text")
        return text, r.usage.input_tokens, r.usage.output_tokens

    def _call_gemini(self, system, user):
        from google import genai
        from google.genai import types
        self._client = self._client or genai.Client()
        r = self._client.models.generate_content(
            model=self.model, contents=user,
            config=types.GenerateContentConfig(system_instruction=system or None,
                                               temperature=self.temperature,
                                               max_output_tokens=self.max_tokens))
        um = r.usage_metadata
        return r.text, getattr(um, "prompt_token_count", 0), getattr(um, "candidates_token_count", 0)


# ---- offline mock: marker-overlap oracle so the full pipeline runs without API keys ----------
_MOCK_MARKERS = {
    "excitatory neuron": ["SLC17A7", "SATB2", "CAMK2A", "RORB", "CUX2", "NRGN"],
    "inhibitory neuron": ["GAD1", "GAD2", "PVALB", "SST", "VIP", "LAMP5"],
    "oligodendrocyte": ["MBP", "PLP1", "MOG", "ST18", "MOBP", "CNP"],
    "OPC": ["PDGFRA", "VCAN", "CSPG4", "OLIG1", "OLIG2"],
    "astrocyte": ["AQP4", "GFAP", "SLC1A2", "ALDH1L1", "GJA1"],
    "microglia": ["CSF1R", "P2RY12", "CX3CR1", "C3", "PTPRC"],
    "endothelial cell": ["CLDN5", "FLT1", "VWF", "PECAM1"],
    "pericyte": ["PDGFRB", "RGS5", "DCN", "COL1A2"],
}


_CONFUSE = {"excitatory neuron": "inhibitory neuron", "inhibitory neuron": "excitatory neuron",
            "oligodendrocyte": "OPC", "OPC": "oligodendrocyte", "astrocyte": "microglia",
            "microglia": "astrocyte", "endothelial cell": "pericyte", "pericyte": "endothelial cell"}


def mock_oracle(system: str, user: str, repeat: int = 0) -> str:
    """Prompt-sensitive simulated LLM. Error rate depends on prompt features, so prompt choices
    matter; one prompt combination is consistently wrong (calls inhibitory neurons just
    'neuron') to mimic systematic error. For pipeline testing only."""
    tail = user.rsplit("Markers", 1)[-1].split(":", 1)[-1] if "Markers" in user else user.splitlines()[-1]
    genes = [g for g in re.findall(r"\b[A-Z][A-Z0-9-]+\b", tail) if g != "LOGFC"]
    scores = {ct: sum(g in genes for g in m) for ct, m in _MOCK_MARKERS.items()}
    best = max(scores, key=scores.get)
    label = best if scores[best] > 0 else "neuron"

    sys_l = system.lower()
    has_context = "tissue:" in sys_l
    closed = "choose exactly one" in sys_l
    expert = any(w in sys_l for w in ("expert", "specialist", "expertise"))
    p_err = 0.04 + 0.18 * (not has_context) + 0.10 * (not closed) + 0.10 * (not expert) \
        + 0.12 * (len(genes) <= 5) - 0.04 * ("example markers" in user.lower()) \
        - 0.03 * ("%" in tail) - 0.03 * ("major class" in sys_l) - 0.02 * ("check that" in sys_l)
    h = int(hashlib.sha256(f"{system}|{user}|{repeat}".encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    if h < max(p_err, 0.0):
        label = _CONFUSE.get(label, label)
    is_json = "answer only with json" in sys_l
    if label == "inhibitory neuron" and not is_json and not closed:
        label = "neuron"  # systematic, perfectly consistent error
    if is_json:
        return json.dumps({"cell_type": label, "subtype": None, "confidence": 0.9})
    return label


def parse_answer(text: str) -> str:
    """Pull the cell-type string out of a JSON or free-text answer."""
    if text is None:
        return ""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)  # reasoning models (Qwen3, gpt-oss)
    m = re.search(r"\{.*\}", text, flags=re.S)
    if m:
        try:
            obj = json.loads(m.group(0))
        except json.JSONDecodeError:
            obj = None
        if isinstance(obj, dict):
            from .standardize import standardize, CLASSES
            clean = lambda v: re.sub(r"\s+or null\s*$", "", str(v or "")).strip()
            ct, sub = clean(obj.get("cell_type")), clean(obj.get("subtype"))
            # hierarchical answers often put the major class ("neuron", "glia") in cell_type and the
            # specific type in subtype: use whichever resolves to one of the 8 classes
            if standardize(ct) not in CLASSES and sub.lower() not in ("", "null", "none") \
                    and standardize(sub) in CLASSES:
                return sub
            return ct
    lines = [ln.strip() for ln in text.strip().splitlines() if ln.strip()]
    return lines[-1] if lines else ""
