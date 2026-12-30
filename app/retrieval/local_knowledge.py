"""Strict, source-attributed local knowledge mode, with no model or provider calls.

This is a lexical evidence lookup, not a replacement for the benchmarked
multilingual embedding pipeline. A query must match a known topic or an
explicitly supported question; unrelated and ambiguous requests are refused.
"""
from __future__ import annotations

import json
import time
import unicodedata
from pathlib import Path

import regex

from app.generation.persona import refusal_text_with_locale
from app.guardrails.input import check_input
from app.language import resolve_language
from app.retrieval.local_translations import LOCALIZED
from app.schemas import AnswerOrigin, Evidence, Lang, RAGRequest, RAGResponse, RefusalReason, Stage, Timer


def normalize(text: str) -> str:
    # Fold Latin accents only; Devanagari vowel marks must remain intact.
    text = unicodedata.normalize("NFKC", text).casefold()
    text = regex.sub(r"\p{Latin}\p{M}*", lambda m: "".join(
        c for c in unicodedata.normalize("NFD", m.group()) if not unicodedata.combining(c)), text)
    return " ".join(regex.findall(r"[\p{L}\p{N}\p{M}]+", text))


# These are explicit questions supported by the supplied evidence, including
# every Explore/Timeline prompt in the app. No partial topic matches allowed.
QUESTIONS = {
    "capital-panaji": ["What is the capital of Goa?", "What is Goa's capital?"],
    "sao-joao": ["How is Sao Joao celebrated in Goa?", "Sao Joao Festival"],
    "basilica": ["Tell me about the Basilica of Bom Jesus in Old Goa"],
    "liberation": ["How did Goa become part of India in 1961?", "When did Goa become part of India?"],
    "statehood": ["When did Goa become a state?"],
    "architecture": ["What is distinctive about Goan architecture?"],
    "konkani": ["What is the official language of Goa?"],
    "portuguese-heritage": ["What influence did Portuguese rule leave in Goa?"],
    "music": ["Mando music"],
    "fish-curry-rice": ["Xit Kodi"],
}
GENERIC_EN_PREFIXES = ("what is ", "what are ", "tell me about ", "tell me about the ", "describe ")
GENERIC_HI_SUFFIXES = (" क्या है", " क्या हैं", " के बारे में बताओ", " के बारे में बताइए", " कौन सी है", " कहाँ है")
GENERIC_MR_SUFFIXES = (" काय आहे", " काय आहेत", " याबद्दल सांगा", " कोणती आहे", " कुठे आहे")


class LocalKnowledgePipeline:
    generator = None
    judge = None
    stt = None
    tts = None
    local_knowledge = True

    def __init__(self, path: str | Path | None = None):
        path = Path(path) if path is not None else Path(__file__).parents[2] / "data/goa_knowledge.json"
        self.passages = json.loads(path.read_text(encoding="utf-8"))
        self.matches: dict[str, set[int]] = {}
        for idx, passage in enumerate(self.passages):
            hi_names, _, mr_names, _ = LOCALIZED[passage["id"]]
            aliases = set(passage["aliases"]) | {passage["title"]} | set(QUESTIONS.get(passage["id"], []))
            aliases.update(hi_names.split("|"))
            aliases.update(mr_names.split("|"))
            for alias in aliases:
                normalized = normalize(alias)
                if not normalized:
                    continue
                variants = {normalized}
                if normalized.isascii():
                    variants.update(prefix + normalized for prefix in GENERIC_EN_PREFIXES)
                else:
                    # Generic explanatory verbs are safe. Location-specific
                    # questions require explicit aliases instead.
                    variants.update(normalized + suffix for suffix in GENERIC_HI_SUFFIXES[:-1])
                    variants.update(normalized + suffix for suffix in GENERIC_MR_SUFFIXES[:-1])
                for variant in variants:
                    self.matches.setdefault(variant, set()).add(idx)

    def run(self, request: RAGRequest) -> RAGResponse:
        started = time.perf_counter()
        query = (request.text or "").strip()
        lang = resolve_language(request.language, query).lang
        response = RAGResponse(
            request_id=request.request_id, ok=True, language=Lang(lang),
            transcript=query or None, answer_mode=request.answer_mode,
        )
        def finish():
            elapsed = (time.perf_counter() - started) * 1000
            response.latency.total_rag_ms = elapsed
            response.latency.end_to_end_ms = elapsed
            if request.want_audio:
                response.audio_unavailable_reason = "Local knowledge mode has no backend speech provider."
            return response

        def refuse(reason: RefusalReason):
            response.refused = True
            response.refusal_reason = reason
            response.answer, response.language_match = refusal_text_with_locale(lang, reason.value)
            if not response.language_match:
                response.language = Lang.en
            return finish()

        if request.audio_base64:
            return refuse(RefusalReason.internal_error)
        with Timer(response.latency, Stage.input_guardrail):
            guard = check_input(query)
        if not guard.allowed:
            return refuse(guard.reason or RefusalReason.unintelligible)
        with Timer(response.latency, Stage.evidence_check):
            indices = self.matches.get(normalize(query), set())
        if len(indices) != 1:
            return refuse(RefusalReason.insufficient_evidence)
        if lang == "kok":
            # No reviewed Konkani translations in the local data.
            return refuse(RefusalReason.insufficient_evidence)
        idx = next(iter(indices))
        passage = self.passages[idx]
        with Timer(response.latency, Stage.generation):
            _, hi, _, mr = LOCALIZED[passage["id"]]
            response.answer = {"en": passage["text"], "hi": hi, "mr": mr}[lang]
        response.evidence = [Evidence(
            doc_id=f"goa:{passage['id']}", text=passage["text"], context=passage["text"],
            lang="en", query_id=-1, passage_index=idx,
            fused_score=1.0, source_name=passage["source_name"], source_url=passage["source_url"])]
        response.sources_used = [1]
        response.answer_origin = AnswerOrigin.goa_knowledge
        response.grounded = True  # fixed local evidence text or its static translation
        response.language_match = True
        return finish()

    def shutdown(self, wait: bool = True) -> None:
        pass

