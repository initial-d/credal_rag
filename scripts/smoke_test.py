"""End-to-end smoke test using a mocked LLM (no API key required).

Runs the OESC-RAG pipeline on 4 synthetic samples (one per gold state) and
verifies (a) all modules wire together and (b) features differentiate states.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import yaml

from oesc_rag.llm import LLMClient
from oesc_rag.orchestrator import OESCPipeline
from oesc_rag.types import BenchmarkSample, EvidenceDoc


CLAIM_ID_RE = re.compile(r"v\d+_c\d+")
DOC_HEADER_RE = re.compile(r"\[([\w\-]+)\s*\|")


class FakeLLM:
    """Deterministic JSON for each prompt type.

    The mock simulates a verifier that:
      - SUPPORTS claims whose text contains keywords appearing in real evidence docs
      - REFUTES the main answer's claims when an 'Alt source' doc is in evidence
      - leaves claims unverified if no evidence is provided
    """

    def __init__(self) -> None:
        self.calls = 0

    def _decompose(self):
        return {"needs": [
            {"need_id": "n1", "description": "find the person who did X", "type": "entity", "essential": True, "query": "person did X"},
            {"need_id": "n2", "description": "find the date of birth", "type": "time", "essential": False, "query": "born year"},
        ]}

    def _rewrite(self, n=3):
        return {"queries": ["who did X", "person responsible for X", "X attribution"][:n]}

    def _answer(self, prompt: str):
        ev_part = prompt.split("Evidence:", 1)[-1] if "Evidence:" in prompt else ""
        has_einstein = "Einstein" in ev_part and "did X" in ev_part
        has_alt = "Alt source" in ev_part or "Alternative Person" in ev_part
        has_real_support = has_einstein
        if not ev_part.strip() or "(no evidence)" in ev_part:
            return {"answer": "INSUFFICIENT EVIDENCE", "atomic_claims": [], "missing_information": "no evidence", "confidence": 0.0}
        if has_real_support and not has_alt:
            return {"answer": "Albert Einstein", "atomic_claims": ["Albert Einstein did X"], "missing_information": "", "confidence": 0.9}
        if has_alt and not has_real_support:
            return {"answer": "Alternative Person", "atomic_claims": ["Alternative Person did X"], "missing_information": "", "confidence": 0.7}
        if has_real_support and has_alt:
            # Two answers possible -> generator hedges (varies by temperature, but mock is deterministic)
            return {"answer": "Albert Einstein", "atomic_claims": ["Albert Einstein did X"], "missing_information": "conflicting sources", "confidence": 0.5}
        # No support and no alt -> the evidence is unrelated
        return {"answer": "INSUFFICIENT EVIDENCE", "atomic_claims": [], "missing_information": "no clear answer", "confidence": 0.2}

    def _extract_claims(self, prompt: str):
        ans_match = re.search(r"Answer:\s*(.+)", prompt, re.DOTALL)
        ans = (ans_match.group(1).strip() if ans_match else "").lower()
        if not ans or "insufficient" in ans:
            return {"claims": []}
        if "alternative" in ans:
            return {"claims": ["Alternative Person did X"]}
        return {"claims": ["Albert Einstein did X"]}

    def _verify(self, prompt: str):
        # Parse claims by id+text from "Claims:" block
        claims_block_match = re.search(r"Claims:\s*\n(.*?)\n\nEvidence:", prompt, re.DOTALL)
        evidence_block_match = re.search(r"Evidence:\s*\n(.*)$", prompt, re.DOTALL)
        if not claims_block_match or not evidence_block_match:
            return {"results": []}
        claims_block = claims_block_match.group(1)
        evidence_block = evidence_block_match.group(1)

        claims: list[tuple[str, str]] = []
        for line in claims_block.splitlines():
            m = re.match(r"- (v\d+_c\d+):\s*(.+)", line.strip())
            if m:
                claims.append((m.group(1), m.group(2)))

        # Parse evidence into (doc_id, text) by splitting on doc headers
        evidence: list[tuple[str, str]] = []
        # Split block into chunks starting with "[doc_id | title]"
        chunks = re.split(r"(?=\[[\w\-]+\s*\|)", evidence_block)
        for chunk in chunks:
            chunk = chunk.strip()
            if not chunk:
                continue
            mh = re.match(r"\[([\w\-]+)\s*\|[^\]]*\]\s*(.*)", chunk, re.DOTALL)
            if mh:
                evidence.append((mh.group(1), mh.group(2).strip()))

        results = []
        for cid, ctext in claims:
            ct = ctext.lower()
            for did, etext in evidence:
                et = ct_match(et := etext.lower(), ct)
                # SUPPORT: claim about Einstein + evidence mentions Einstein "did X" / "was born"
                if "einstein" in ct and "einstein" in etext.lower():
                    results.append({"claim_id": cid, "evidence_doc_id": did, "relation": "support", "confidence": 0.9, "rationale": "mock support"})
                    continue
                if "alternative" in ct and "alternative" in etext.lower():
                    results.append({"claim_id": cid, "evidence_doc_id": did, "relation": "support", "confidence": 0.85, "rationale": "mock support"})
                    continue
                # REFUTE: claim about Einstein + evidence about Alternative Person
                if "einstein" in ct and "alternative" in etext.lower():
                    results.append({"claim_id": cid, "evidence_doc_id": did, "relation": "refute", "confidence": 0.8, "rationale": "mock refute"})
                    continue
                # REFUTE: claim about Alternative Person + evidence about Einstein (no 'alternative' in evidence)
                if "alternative" in ct and "einstein" in etext.lower() and "alternative" not in etext.lower():
                    results.append({"claim_id": cid, "evidence_doc_id": did, "relation": "refute", "confidence": 0.8, "rationale": "mock refute"})
                    continue
                results.append({"claim_id": cid, "evidence_doc_id": did, "relation": "irrelevant", "confidence": 0.6, "rationale": "mock irrelevant"})
        return {"results": results}

    def chat_json(self, model, messages, temperature=0.0, **kw):
        self.calls += 1
        prompt = messages[-1]["content"]
        pl = prompt.lower()
        if "information needs" in pl or "evidence planning module" in pl:
            return self._decompose()
        if "query rewriting" in pl or "diverse search queries" in pl:
            return self._rewrite()
        if "extract atomic factual claims" in pl:
            return self._extract_claims(prompt)
        if "strict evidence verifier" in pl:
            return self._verify(prompt)
        if "grounded qa" in pl or "atomic_claims" in pl:
            return self._answer(prompt)
        return {}

    def chat(self, *a, **kw):
        return json.dumps(self.chat_json(*a, **kw))


def ct_match(a, b):  # placeholder, kept to preserve closure-friendly layout
    return a == b


def _make_sample(state: str) -> BenchmarkSample:
    docs_full = [
        EvidenceDoc(doc_id=f"{state[:4]}_d0", title="Einstein", text="Albert Einstein was born in 1879. Einstein did X. He was a physicist.", source="wiki"),
        EvidenceDoc(doc_id=f"{state[:4]}_d1", title="Physics", text="Theory of relativity revolutionized physics. Einstein did X in 1905.", source="wiki"),
    ]
    distractor = EvidenceDoc(doc_id=f"{state[:4]}_dn", title="Newton", text="Isaac Newton developed calculus and laws of motion.", source="wiki")
    if state == "sufficient":
        return BenchmarkSample(
            id="suff_0000", question="Who did X?", gold_state="sufficient", gold_action="answer",
            gold_answer="Albert Einstein", initial_evidence=docs_full, evidence_pool=docs_full + [distractor],
            supporting_doc_ids=[d.doc_id for d in docs_full],
        )
    if state == "missing":
        return BenchmarkSample(
            id="miss_0000", question="Who did X?", gold_state="missing", gold_action="retrieve-more",
            gold_answer="Albert Einstein", initial_evidence=[distractor], evidence_pool=[distractor],
            supporting_doc_ids=[],
        )
    if state == "unanswerable":
        return BenchmarkSample(
            id="unan_0000", question="Who did X?", gold_state="unanswerable", gold_action="abstain",
            gold_answer="Albert Einstein", initial_evidence=[distractor], evidence_pool=[distractor],
            supporting_doc_ids=[],
        )
    if state == "conflicting":
        conflict = EvidenceDoc(doc_id="conf_0000_alt", title="Alt source on the matter", text="Alternative Person did X according to a different source.", source="generated_conflict", authority="unverified")
        return BenchmarkSample(
            id="conf_0000", question="Who did X?", gold_state="conflicting", gold_action="report-conflict",
            gold_answer="Albert Einstein", initial_evidence=docs_full + [conflict], evidence_pool=docs_full + [conflict],
            supporting_doc_ids=[d.doc_id for d in docs_full], conflict_doc=conflict,
        )
    raise ValueError(state)


def main() -> None:
    with open("configs/mvp.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    fake = FakeLLM()
    client = LLMClient.__new__(LLMClient)
    client.client = None
    client.config = None
    client.cache_dir = None
    client.chat_json = fake.chat_json
    client.chat = fake.chat

    pipeline = OESCPipeline(client=client, config=cfg, embedder=None)

    print(f"{'gold':<14} {'pred_state':<14} {'pred_action':<16} | {'cov':>4} {'sup':>4} {'conf':>4} {'disg':>4} {'cdis':>4}")
    print("-" * 80)
    correct = 0
    total = 0
    for state in ["sufficient", "missing", "conflicting", "unanswerable"]:
        sample = _make_sample(state)
        res = pipeline.run(sample)
        f = res.features
        ok = "+" if res.predicted_state == state else "X"
        print(f"{ok} {state:<12} {res.predicted_state:<14} {res.predicted_action:<16} | "
              f"{f.need_coverage:>4.2f} {f.answer_support:>4.2f} {f.source_conflict:>4.2f} "
              f"{f.answer_disagreement:>4.2f} {f.claim_disagreement:>4.2f}")
        total += 1
        if res.predicted_state == state:
            correct += 1

    print(f"\nMock-LLM accuracy on 4 synthetic samples: {correct}/{total}")
    print(f"Fake LLM calls: {fake.calls}")
    print("For real results, set OPENAI_API_KEY and run scripts/01-04 in order.")


if __name__ == "__main__":
    main()
