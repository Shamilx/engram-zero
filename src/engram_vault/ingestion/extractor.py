"""100% offline local-LLM structured fact extractor with resilient JSON parsing."""

from __future__ import annotations

import io
import json
import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple


@dataclass
class ExtractedFact:
    entity: str
    relation: str
    value: str
    source_span: str = ""


_EXTRACTION_FEW_SHOT = """Extract factual triples from the document as a strict JSON array.
Each object MUST have keys: "entity", "relation", "value", "source_span".
Use concise lowercase relation names (e.g. "country", "language", "headquarters", "status").
Output ONLY valid JSON array, no prose.

Document: MeridianHQ is located in Germany and uses English for internal ops.
JSON: [{"entity": "MeridianHQ", "relation": "country", "value": "Germany", "source_span": "MeridianHQ is located in Germany"}, {"entity": "MeridianHQ", "relation": "language", "value": "English", "source_span": "uses English"}]

Document: ProjectValkyrie was relocated to France. Its working language is Japanese.
JSON: [{"entity": "ProjectValkyrie", "relation": "country", "value": "France", "source_span": "ProjectValkyrie was relocated to France"}, {"entity": "ProjectValkyrie", "relation": "language", "value": "Japanese", "source_span": "working language is Japanese"}]
"""

_DECLARATIVE_RULES = [
    (
        re.compile(
            r"(?:the\s+)?([A-Za-z][A-Za-z0-9 _-]{1,28}?)\s+of\s+([A-Z][A-Za-z0-9_-]{1,40})\s+is\s+([A-Za-z0-9][A-Za-z0-9 _-]{0,40}?)(?:[.!?,;\n]|$)",
            re.I,
        ),
        lambda m: ExtractedFact(
            entity=m.group(2).strip(),
            relation=m.group(1).strip().lower(),
            value=m.group(3).strip(),
            source_span=m.group(0).strip(),
        ),
    ),
    (
        re.compile(
            r"([A-Z][A-Za-z0-9_-]{1,40})'s\s+([A-Za-z][A-Za-z0-9 _-]{1,28}?)\s+is\s+([A-Za-z0-9][A-Za-z0-9 _-]{0,40}?)(?:[.!?,;\n]|$)",
            re.I,
        ),
        lambda m: ExtractedFact(
            entity=m.group(1).strip(),
            relation=m.group(2).strip().lower(),
            value=m.group(3).strip(),
            source_span=m.group(0).strip(),
        ),
    ),
    (
        re.compile(
            r"([A-Z][A-Za-z0-9_-]{1,40})\s+(?:is located in|was relocated to|relocated to|lives in|moved to|operates in|is based in|headquartered in)\s+([A-Z][A-Za-z0-9 _-]{1,40}?)(?:[.!?,;\n]|$)"
        ),
        lambda m: ExtractedFact(
            entity=m.group(1).strip(),
            relation="country",
            value=m.group(2).strip(),
            source_span=m.group(0).strip(),
        ),
    ),
    (
        re.compile(
            r"([A-Z][A-Za-z0-9_-]{1,40})\s+(?:speaks|uses language|working language is)\s+([A-Z][A-Za-z0-9 _-]{1,30}?)(?:[.!?,;\n]|$)"
        ),
        lambda m: ExtractedFact(
            entity=m.group(1).strip(),
            relation="language",
            value=m.group(2).strip(),
            source_span=m.group(0).strip(),
        ),
    ),
]


def read_document_text(filename: str, raw_bytes: bytes) -> str:
    """Decode uploaded .txt, .md, .csv, .json, or .pdf bytes locally without external APIs."""
    from pathlib import Path

    name = Path(filename).name
    lower = name.lower()
    if lower.endswith(".pdf"):
        try:
            from pypdf import PdfReader
        except ImportError as exc:
            raise ImportError(
                "PDF extraction requires `pypdf`. Install with: pip install pypdf"
            ) from exc
        reader = PdfReader(io.BytesIO(raw_bytes))
        return "\n".join((page.extract_text() or "") for page in reader.pages).strip()
    if lower.endswith((".txt", ".md", ".csv", ".json")) or "." not in name:
        return raw_bytes.decode("utf-8", errors="replace").strip()
    raise ValueError(
        f"Unsupported document format: {filename}. Supported: .txt, .md, .csv, .json, .pdf"
    )


def deduplicate_latest(facts: List[ExtractedFact]) -> List[ExtractedFact]:
    """Keep the latest statement for identical (entity, relation) pairs while preserving order."""
    latest: Dict[Tuple[str, str], ExtractedFact] = {}
    order: List[Tuple[str, str]] = []
    for f in facts:
        k = (f.entity.strip().lower(), f.relation.strip().lower())
        if not k[0] or not k[1] or not f.value.strip():
            continue
        if k not in latest:
            order.append(k)
        latest[k] = ExtractedFact(
            entity=f.entity.strip(),
            relation=f.relation.strip().lower(),
            value=f.value.strip(),
            source_span=f.source_span.strip(),
        )
    return [latest[k] for k in order]


def parse_extracted_json(raw_output: str) -> List[ExtractedFact]:
    """Resilient JSON array parser handling markdown fences, trailing commas, and partial outputs."""
    text = raw_output.strip()
    # Strip markdown code fences if present
    text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.I)
    text = re.sub(r"\s*```$", "", text)

    start = text.find("[")
    if start == -1:
        return []
    candidate = text[start:]
    end = candidate.rfind("]")
    if end != -1:
        candidate = candidate[: end + 1]
    else:
        # Recover partial truncated array up to last complete object
        last_brace = candidate.rfind("}")
        if last_brace == -1:
            return []
        candidate = candidate[: last_brace + 1] + "]"

    # Remove trailing commas before ] or }
    candidate = re.sub(r",\s*([}\]])", r"\1", candidate)

    try:
        parsed = json.loads(candidate)
    except json.JSONDecodeError:
        # Fallback: extract individual JSON objects
        objs = re.findall(r"\{[^{}]+\}", candidate)
        parsed = []
        for obj_str in objs:
            clean_obj = re.sub(r",\s*\}", "}", obj_str)
            try:
                parsed.append(json.loads(clean_obj))
            except json.JSONDecodeError:
                continue

    if not isinstance(parsed, list):
        return []

    out: List[ExtractedFact] = []
    for item in parsed:
        if not isinstance(item, dict):
            continue
        ent = str(item.get("entity", "")).strip()
        rel = str(item.get("relation", "")).strip().lower()
        val = str(item.get("value", "")).strip()
        span = str(item.get("source_span", "")).strip()
        if ent and rel and val:
            out.append(ExtractedFact(entity=ent, relation=rel, value=val, source_span=span))
    return deduplicate_latest(out)


def _extract_declarative_fallback(text: str) -> List[ExtractedFact]:
    found: List[ExtractedFact] = []
    for sentence in re.split(r"[\n.;]+", text):
        s = sentence.strip()
        if not s:
            continue
        for regex, builder in _DECLARATIVE_RULES:
            for match in regex.finditer(s):
                found.append(builder(match))
    return deduplicate_latest(found)


def extract_facts_from_text(
    engine,
    text: str,
    allowed_relations: Optional[List[str]] = None,
    max_new_tokens: int = 256,
) -> List[ExtractedFact]:
    """Extract structured facts using the local frozen LLM with Engram hooks bypassed."""
    rel_hint = ""
    if allowed_relations:
        rel_list = ", ".join(r.strip().lower() for r in allowed_relations if r.strip())
        rel_hint = f"Restrict relations strictly to: [{rel_list}].\n"

    prompt = f"{_EXTRACTION_FEW_SHOT}{rel_hint}\nDocument: {text.strip()}\nJSON:"
    with engine.bypass_hooks():
        raw_out, _ = engine.generate_raw(prompt, max_new_tokens=max_new_tokens, temperature=0.0)

    facts = parse_extracted_json(raw_out)
    if not facts:
        facts = _extract_declarative_fallback(text)

    if allowed_relations:
        allowed_set = {r.strip().lower() for r in allowed_relations}
        facts = [f for f in facts if f.relation in allowed_set]

    return deduplicate_latest(facts)
