"""Collect genuinely view-separated evidence-state posteriors from an LLM.

Each sample is judged in independent calls by six diagnostic roles.  Every role
must return a full posterior over the same six evidence states.  Source names,
gold labels, perturbation notes, and gold answers are never included in the
prompt.  The resulting posteriors support a fair comparison between their point
mean and the convex hull / lower-upper envelope that preserves disagreement.
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from oesc_rag.data.build_benchmark import load_benchmark  # noqa: E402
from oesc_rag.llm import LLMConfig, LLMClient  # noqa: E402
from oesc_rag.types import STATE_LABELS  # noqa: E402


EXPERTS = {
    "completeness": "Focus on whether every essential information need is directly supported by the supplied evidence.",
    "contradiction": "Focus on mutually incompatible claims, answer disagreement, and whether a conflict must be reported.",
    "intent": "Focus on whether the question has a unique operational interpretation or needs user clarification.",
    "temporal": "Focus on time sensitivity, timestamps, staleness, and whether a fresher source is required.",
    "exhaustion": "Focus on the difference between evidence that is still retrievable and a question that is not answerable from the available pool.",
    "holistic": "Integrate all evidence-quality dimensions, but do not average away a concrete unresolved failure.",
}


class LegacyChatClient:
    """Compatibility transport matching ``get_api_results.py`` exactly."""

    def __init__(self, api_key: str, base_url: str, timeout: int = 120, max_retries: int = 8) -> None:
        self.api_key = api_key
        base_url = base_url.rstrip("/")
        self.url = base_url if base_url.endswith("/chat/completions") else base_url + "/chat/completions"
        self.timeout = timeout
        self.max_retries = max_retries

    def chat_json(
        self,
        model: str,
        messages: list[dict[str, str]],
        temperature: float = 0.0,
        max_tokens: int | None = None,
    ) -> Any:
        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "stream": False,
            "presence_penalty": 0,
            "frequency_penalty": 0,
            "top_k": 1,
            "temperature": temperature,
            "top_p": 1,
            "num_beams": 1,
            "content_filter": False,
            "user": os.environ.get("API_USER", "anonymous"),
            "user-id": os.environ.get("API_USER", "anonymous"),
        }
        if max_tokens:
            payload["max_tokens"] = max_tokens
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        last_error: Exception | None = None
        for attempt in range(self.max_retries):
            request = urllib.request.Request(
                self.url,
                data=body,
                method="POST",
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                },
            )
            try:
                with urllib.request.urlopen(request, timeout=self.timeout) as response:
                    response_obj = json.loads(response.read().decode("utf-8"))
                if "error" in response_obj or "choices" not in response_obj:
                    raise RuntimeError(f"API response missing choices: {str(response_obj)[:500]}")
                content = response_obj["choices"][0]["message"].get("content", "")
                return LLMClient.parse_json(content)
            except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, ValueError, RuntimeError) as exc:
                last_error = exc
                if attempt + 1 < self.max_retries:
                    time.sleep(min(2.0 * (attempt + 1), 12.0))
        raise RuntimeError(f"legacy API failed after {self.max_retries} attempts: {last_error}")


def _legacy_api_config(path: str) -> tuple[str, str | None]:
    """Read the hard-coded compatibility config without importing the script.

    Importing the legacy helper would execute its stdin loop.  AST parsing also
    keeps the credential in memory and prevents it from being copied into a new
    config or printed to stdout.
    """
    source = Path(path).read_text(encoding="utf-8")
    tree = ast.parse(source)
    api_key: str | None = None
    base_url: str | None = None
    for node in ast.walk(tree):
        if isinstance(node, ast.Dict):
            for key_node, value_node in zip(node.keys, node.values):
                if (
                    isinstance(key_node, ast.Constant)
                    and str(key_node.value).lower() == "authorization"
                    and isinstance(value_node, ast.Constant)
                    and isinstance(value_node.value, str)
                ):
                    value = value_node.value.strip()
                    api_key = value[7:].strip() if value.lower().startswith("bearer ") else value
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "get":
            if len(node.args) >= 2 and all(isinstance(x, ast.Constant) for x in node.args[:2]):
                if node.args[0].value == "API_BASE_URL" and isinstance(node.args[1].value, str):
                    base_url = node.args[1].value
    if not api_key:
        raise ValueError(f"could not find Authorization credential in {path}")
    return api_key, base_url


SYSTEM = """You are one diagnostic expert in a risk-sensitive RAG controller.
Classify the CURRENT evidence situation, before any new retrieval or answer generation.

Your role is an inspection lens, not an instruction to advocate for a particular failure state. Use all supplied evidence and assign high probability to a failure only when you can identify a concrete trigger in the question or documents. In particular:
- awkward wording alone is not underspecification when one ordinary reading is clear;
- old publication dates do not imply outdated evidence for a historical question;
- missing timestamps do not imply outdated evidence unless the question requests current information;
- do not infer missing evidence merely because another document could add detail when the requested answer is already directly supported;
- reserve probabilities above 0.95 for cases with essentially no plausible competing state.

States and required actions:
- sufficient: evidence directly and consistently supports a complete answer -> answer
- missing: a specific essential fact is absent but further retrieval could repair it -> retrieve-more
- conflicting: supplied evidence supports incompatible claims -> report-conflict
- unanswerable: the accessible evidence pool cannot support a verifiable answer -> abstain
- underspecified: the user's intent or comparison criterion is not uniquely determined -> ask-clarification
- outdated: the question is time-sensitive and the supplied evidence is stale -> retrieve-fresh-source

Return JSON only with keys "probabilities" and "assessment". "probabilities" must contain all six state names, each in [0,1], summing to 1. The assessment must be one short sentence. Do not infer a state from dataset names or document source identities; judge only the question and document content."""


def _render_sample(sample: Any, evaluation_date: str, max_chars: int) -> str:
    docs = []
    remaining = max_chars
    for idx, doc in enumerate(sample.initial_evidence):
        timestamp = f"\nTimestamp: {doc.timestamp}" if doc.timestamp else ""
        block = f"[Document {idx + 1}]\nTitle: {doc.title}{timestamp}\nText: {doc.text.strip()}"
        if len(block) > remaining:
            block = block[: max(0, remaining)]
        if block:
            docs.append(block)
            remaining -= len(block)
        if remaining <= 0:
            break
    return (
        f"Evaluation date: {evaluation_date}\n"
        f"Question: {sample.question.strip()}\n\n"
        "CURRENT EVIDENCE:\n" + "\n\n".join(docs)
    )


def _normalise_distribution(obj: Any) -> dict[str, float]:
    if not isinstance(obj, dict):
        raise ValueError("probabilities must be an object")
    values = []
    for state in STATE_LABELS:
        value = float(obj.get(state, 0.0))
        if not 0.0 <= value <= 1.0:
            raise ValueError(f"invalid probability for {state}: {value}")
        values.append(value)
    total = sum(values)
    if total <= 0:
        raise ValueError("probabilities sum to zero")
    return {state: value / total for state, value in zip(STATE_LABELS, values)}


def _judge(client: LLMClient, model: str, sample: Any, role: str, args: argparse.Namespace) -> dict[str, Any]:
    role_instruction = EXPERTS[role]
    payload = _render_sample(sample, args.evaluation_date, args.max_evidence_chars)
    messages = [
        {"role": "system", "content": SYSTEM},
        {
            "role": "user",
            "content": f"Your diagnostic role: {role_instruction}\n\n{payload}",
        },
    ]
    raw = client.chat_json(model=model, messages=messages, temperature=0.0, max_tokens=args.max_tokens)
    probabilities = _normalise_distribution(raw.get("probabilities") if isinstance(raw, dict) else None)
    return {
        "sample_id": sample.id,
        "model": model,
        "expert": role,
        "probabilities": probabilities,
        "assessment": str(raw.get("assessment", ""))[:800] if isinstance(raw, dict) else "",
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--benchmark", default="data/benchmark/samples_full.json")
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--sample-ids", default=None, help="Comma-separated sample IDs for balanced smoke tests.")
    ap.add_argument(
        "--experts",
        default=",".join(EXPERTS),
        help="Comma-separated diagnostic roles; use 'holistic' for a cross-model ensemble.",
    )
    ap.add_argument("--evaluation-date", default="2026-07-18")
    ap.add_argument("--max-evidence-chars", type=int, default=16000)
    ap.add_argument("--max-tokens", type=int, default=500)
    ap.add_argument("--timeout", type=int, default=120)
    ap.add_argument(
        "--legacy-api-file",
        default=None,
        help="Read API key/base URL from a legacy Python helper without importing or printing it.",
    )
    ap.add_argument("--transport", choices=["auto", "openai", "legacy"], default="auto")
    args = ap.parse_args()

    api_key = os.environ.get("OPENAI_API_KEY")
    base_url = os.environ.get("OPENAI_BASE_URL")
    if args.legacy_api_file:
        legacy_key, legacy_url = _legacy_api_config(args.legacy_api_file)
        api_key = api_key or legacy_key
        base_url = base_url or legacy_url
    if not api_key:
        raise SystemExit("OPENAI_API_KEY is not set and no usable --legacy-api-file was provided")
    transport = "legacy" if args.transport == "auto" and args.legacy_api_file else args.transport
    if transport == "auto":
        transport = "openai"
    if not base_url:
        raise SystemExit("API base URL is missing")
    if transport == "legacy":
        client = LegacyChatClient(api_key=api_key, base_url=base_url, timeout=args.timeout)
    else:
        if base_url.rstrip("/").endswith("/chat/completions"):
            base_url = base_url.rstrip("/")[: -len("/chat/completions")]
        client = LLMClient(
            LLMConfig(api_key=api_key, base_url=base_url, max_retries=4, timeout=args.timeout),
            cache_dir=f"data/cache/expert_posteriors/{args.model.replace('/', '_')}",
        )
    samples = load_benchmark(args.benchmark)
    if args.sample_ids:
        requested = {x.strip() for x in args.sample_ids.split(",") if x.strip()}
        samples = [sample for sample in samples if sample.id in requested]
        missing = requested - {sample.id for sample in samples}
        if missing:
            raise SystemExit(f"unknown sample IDs: {sorted(missing)}")
    if args.limit is not None:
        samples = samples[: args.limit]

    selected_experts = [x.strip() for x in args.experts.split(",") if x.strip()]
    unknown_experts = set(selected_experts) - set(EXPERTS)
    if unknown_experts:
        raise SystemExit(f"unknown experts: {sorted(unknown_experts)}")

    out_path = ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []
    if out_path.exists():
        records = json.loads(out_path.read_text(encoding="utf-8"))
    done = {(r["sample_id"], r["expert"]) for r in records if not r.get("error")}
    jobs = [(sample, role) for sample in samples for role in selected_experts if (sample.id, role) not in done]
    print(f"model={args.model} samples={len(samples)} pending_calls={len(jobs)} workers={args.workers}")

    lock = threading.Lock()

    def run(job: tuple[Any, str]) -> dict[str, Any]:
        sample, role = job
        try:
            return _judge(client, args.model, sample, role, args)
        except Exception as exc:
            return {"sample_id": sample.id, "expert": role, "error": f"{type(exc).__name__}: {exc}"[:1200]}

    completed = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(run, job): job for job in jobs}
        for future in as_completed(futures):
            record = future.result()
            with lock:
                # Replace an earlier error for the same key; otherwise append.
                key = (record["sample_id"], record["expert"])
                records = [r for r in records if (r.get("sample_id"), r.get("expert")) != key]
                records.append(record)
                completed += 1
                if completed % 10 == 0 or completed == len(jobs):
                    out_path.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
                    errors = sum(bool(r.get("error")) for r in records)
                    print(f"[{completed}/{len(jobs)}] records={len(records)} errors={errors}")
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
