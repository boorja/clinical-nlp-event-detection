#!/usr/bin/env python3
"""Motor Regex para detección de recidiva local en corpus clínico en español.
"""

from __future__ import annotations

import argparse
import csv
import re
import unicodedata
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import pandas as pd


DEFAULT_METHODS = ["block", "field", "heuristic", "line"]
DEFAULT_ROOT = "task/recidiva"
DEFAULT_OUT = "reports/regex/indices_originales"

SENTENCE_SPAN_RE = re.compile(r"[^.!?\n]+(?:[.!?]+|$)|[^\n]+")
CONTEXT_WINDOW_CHARS = 80
LOCAL_CONTEXT_CHARS = 100
CONFIDENCE_HIGH = 5
CONFIDENCE_MEDIUM = 3


# -----------------------------------------------------------------------------
# Utilidades
# -----------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Motor Regex para recidiva local. Lee task/recidiva y exporta "
            "matches/predicciones/métricas a reports/regex/indices_originales."
        )
    )
    parser.add_argument("--root", default=DEFAULT_ROOT)
    parser.add_argument("--out", default=DEFAULT_OUT)
    parser.add_argument("--methods", nargs="*", default=DEFAULT_METHODS)
    parser.add_argument(
        "--index-suffix",
        default="",
        help="Sufijo opcional del indice, p. ej. _v2 para indice_recidiva_{method}_v2.csv.",
    )
    return parser.parse_args()


def read_csv(path: Path) -> Tuple[List[str], List[Dict[str, str]]]:
    with open(path, "r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)
        fieldnames = list(reader.fieldnames or [])
    return fieldnames, rows


def read_text(path: Path) -> str:
    with open(path, "r", encoding="utf-8", errors="ignore") as handle:
        return handle.read()


def safe_int(value: object) -> Optional[int]:
    try:
        return int(str(value).strip())
    except (TypeError, ValueError):
        return None


def safe_float(value: object) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def normalize_spaces(text: str) -> str: # Colapsa espacios repetidos
    return re.sub(r"\s+", " ", text).strip()


def strip_accents(text: str) -> str: # Quita las tildes
    normalized = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in normalized if not unicodedata.combining(ch))


def normalize_for_reporting(text: str) -> str:
    text = text.lower()
    text = strip_accents(text)
    text = normalize_spaces(text)
    text = re.sub(r"^[\s\.,;:()\[\]\-–—/]+", "", text)
    text = re.sub(r"[\s\.,;:()\[\]\-–—/]+$", "", text)
    return text


def normalize_for_context(text: str) -> str:
    text = text.lower()
    text = strip_accents(text)
    text = normalize_spaces(text)
    return text


def normalize_for_matching(text: str) -> str:
    """Normaliza para regex manteniendo la alineación de offsets lo mejor posible."""
    return strip_accents(text.lower())


def split_sentences_with_spans(text: str) -> List[Tuple[int, int, str]]:
    spans: List[Tuple[int, int, str]] = []
    for match in SENTENCE_SPAN_RE.finditer(text):
        start, end = match.span()
        sentence = text[start:end].strip()
        if sentence:
            spans.append((start, end, sentence))
    if not spans and text.strip():
        spans.append((0, len(text), text.strip()))
    return spans


def find_sentence_for_span(
    sentence_spans: Sequence[Tuple[int, int, str]],
    start: int,
    end: int,
) -> Tuple[int, int, str]:
    for sent_start, sent_end, sentence in sentence_spans:
        if start >= sent_start and end <= sent_end:
            return sent_start, sent_end, sentence
    for sent_start, sent_end, sentence in sentence_spans:
        if not (end <= sent_start or start >= sent_end):
            return sent_start, sent_end, sentence
    return (0, 0, "")


def extract_context_window(text: str, start: int, end: int, pad: int = CONTEXT_WINDOW_CHARS) -> str:
    left = max(0, start - pad)
    right = min(len(text), end + pad)
    return text[left:right].strip()


def relative_span(container: str, fragment: str) -> Tuple[int, int]:
    idx = container.find(fragment)
    if idx >= 0:
        return idx, idx + len(fragment)
    return (0, min(len(container), len(fragment)))


# -----------------------------------------------------------------------------
# Patrones
# -----------------------------------------------------------------------------

LOCORREGIONAL_VARIANTS = r"(?:locoregional|locorregional)"
RECIDIVA_VARIANTS = r"(?:recidiva|reidiva)"

TRIGGER_PATTERNS: Dict[str, List[str]] = {
    "trigger_strict_local": [
        rf"\b{RECIDIVA_VARIANTS}\s+local\b",
        rf"\b{RECIDIVA_VARIANTS}\s+cutanea\b",
        rf"\b{RECIDIVA_VARIANTS}\s+subcutanea\b",
        rf"\b{RECIDIVA_VARIANTS}\s+mamaria\b",
        rf"\b{RECIDIVA_VARIANTS}\s+tumoral\b",
        rf"\b{RECIDIVA_VARIANTS}\s+en\s+mama\b",
        rf"\b{RECIDIVA_VARIANTS}\s+sobre\s+mama\s+irradiada\b",
        r"\brecaida\s+local\b",
        r"\brecaida\s+cutanea\b",
        r"\brecaida\s+subcutanea\b",
        r"\brecaida\s+mamaria\b",
        r"\brecaida\s+en\s+mama\b",
        r"\brecurrencia\s+local\b",
        r"\brecurrencia\s+cutanea\b",
    ],
    "trigger_regional": [
        rf"\b{RECIDIVA_VARIANTS}\s+{LOCORREGIONAL_VARIANTS}\b",
        rf"\b{RECIDIVA_VARIANTS}\s+axilar\b",
        r"\brecaida\s+axilar\b",
        rf"\brecaida\s+{LOCORREGIONAL_VARIANTS}\b",
        rf"\brecurrencia\s+{LOCORREGIONAL_VARIANTS}\b",
    ],
    "trigger_generic": [
        r"\b(?:recidiv|reidiv)(?:a|as|ante|antes)?\b",
        r"\brecaida(?:s)?\b",
        r"\brecurrenc(?:ia|ias)\b",
    ],
}

LOCAL_STRICT_PATTERNS: List[str] = [
    r"\blocal\b",
    r"\bcutane[ao]s?\b",
    r"\bsubcutane[ao]s?\b",
    r"\bpiel\b",
    r"\bcicatriz(?:\s+quirurgica)?\b",
    r"\blecho\s+quirurgic[oa]\b",
    r"\blecho\s+de\s+reseccion\b",
    r"\bpared\s+toracic[ao]\b",
    r"\bpared\s+abdominal\b",
    r"\bpresacr[ao]\b",
    r"\banastomosis\b",
    r"\bretroareolar\b",
    r"\bipsilateral\b",
    r"\bregion\s+de\s+cicatriz\b",
    r"\bmama\s+irradiada\b",
    r"\bsobre\s+mama\s+irradiada\b",
    r"\ben\s+la\s+mama\b",
    r"\ben\s+mama\b",
    r"\bde\s+la\s+mama\b",
    r"\bmunon\s+rectal\b",
    r"\bmesorrectal\b",
    r"\bespacio\s+presacr[ao]\b",
    r"\bfosa\s+iliaca\b",
    r"\bunion\s+recto[\-\s]?sigmoidea\b",
    r"\bzona\s+de\s+la\s+cirugia\b",
    r"\barea\s+de\s+la\s+cirugia\b",
    r"\bproceso\s+primario\b",
]

REGIONAL_PATTERNS: List[str] = [
    rf"\b{LOCORREGIONAL_VARIANTS}\b",
    r"\baxilar\b",
    r"\bsupraclavicular\b",
    r"\bcadena\s+mamaria\s+interna\b",
]

LOCAL_WEAK_PATTERNS: List[str] = [
    r"\bmama\b",
    r"\bmamaria\b",
]

PRIMARY_SITE_FALSE_FRIEND_PATTERNS: List[str] = [
    r"\bca\s+de\s+mama\b",
    r"\bca\s+mama\b",
    r"\bcancer\s+de\s+mama\b",
    r"\bcarcinoma\s+de\s+mama\b",
    r"\bneoplasia\s+de\s+mama\b",
    r"\btumor\s+de\s+mama\b",
    r"\bca\s+lobulillar\s+de\s+mama\b",
    r"\bca\s+ductal\s+de\s+mama\b",
]

REGIONAL_FALSE_FRIEND_PATTERNS: List[str] = [
    r"\bganglionar(?:es)?\s+axilar(?:es)?\b",
    r"\badenopatias?\s+axilar(?:es)?\b",
    r"\bafectacion\s+ganglionar\b",
]

DISTANT_SUPPORT_PATTERNS: List[str] = [
    r"\bmtx\b",
    r"\bmetastas(?:is|ica|icas|ico|icos)?\b",
    r"\bosea\b",
    r"\boseo\b",
    r"\bcerebral\b",
    r"\bencefalic[ao]\b",
    r"\bsnc\b",
    r"\bhepatic[ao]\b",
    r"\bpulmonar\b",
    r"\bpleural\b",
    r"\bperitoneal\b",
    r"\bdistancia\b",
    r"\bganglionar(?:es)?\b",
    r"\bpericardic[ao]\b",
    r"\bcontralateral\b",
]

NEGATION_PATTERNS: List[str] = [
    r"\bno\s+signos\s+de\b",
    r"\bsin\s+signos\s+de\b",
    r"\bsin\s+evidencia\s+de\b",
    r"\bno\s+evidencia\s+de\b",
    r"\bsin\s+datos\s+de\b",
    r"\bno\s+datos\s+de\b",
    r"\bno\s+hay\b",
    r"\bno\s+se\s+observa\b",
    r"\bno\s+se\s+identifica\b",
    r"\bno\s+se\s+aprecia\b",
    r"\bausencia\s+de\b",
    r"\bdescartad[oa]s?\b",
    r"\bnegativ[oa]s?\s+para\b",
    r"\bsin\s+detectarse\b",
]

SPECULATION_PATTERNS: List[str] = [
    r"\ba\s+descartar\b",
    r"\bdescartar\b",
    r"\bposible\b",
    r"\bprobable\b",
    r"\bsospecha\s+de\b",
    r"\bsospecha\b",
    r"\bsugestiv[oa]\s+de\b",
    r"\bdudosa?\b",
    r"\bpendiente\s+de\b",
    r"\bvs\b",
    r"\bdiagnostico\s+diferencial\b",
    r"\bplantean?\s+diagnostico\s+diferencial\b",
]

# "compatible con recidiva" se mueve a apoyo afirmativo débil para no penalizar
# frases que en el corpus suelen estar anotadas como POS.
CONFIRMATORY_PATTERNS: List[str] = [
    r"\bdiagnosticad[oa]\b",
    r"\bconfirmad[oa]\b",
    r"\bconfirmacion\b",
    # r"\banatomia\s+patologica\b",
    r"\bap\b",
    r"\bbiopsia\s+(?:positiva|compatible|confirmatoria)\b",
    r"\bpuncion\s+(?:positiva|compatible|confirmatoria)\b",
    r"\bhistologic[ao]\b",
    r"\bexeresis\b",
    r"\breseccion\b",
    r"\binfiltracion\b",
    r"\bdefinitivamente\b",
    r"\bobjetiva\b",
    r"\bsignos\s+de\s+recidiva\b",
    r"\bcompatible\s+con\s+recidiva(?:\s+(?:local|tumoral|cutanea|subcutanea))?\b",
]

DIAGNOSTIC_ACTION_PATTERNS: List[str] = [
    r"\bpido\s+puncion\b",
    r"\bpido\s+biopsia\b",
    r"\bsolicito\s+(?:puncion|biopsia|estudio)\b",
    r"\bpendiente\s+de\s+(?:biopsia|puncion|ap)\b",
    r"\bpara\s+biopsia\b",
    r"\bpara\s+puncion\b",
]

HISTORICAL_PATTERNS: List[str] = [
    r"\bantecedentes?\b",
    r"\bantecedente\s+personal\b",
    r"\bhistoria\s+de\b",
    r"\bhistoria\s+previa\b",
    r"\bpreviamente\b",
    r"\bprevia\b",
    r"\bprevio\b",
    r"\bhace\s+\d+\s+anos?\b",
    r"\ba\s+los\s+\d+\s+anos?\b",
    r"\ben\s+(?:19|20)\d{2}\b",
    r"\benero\b|\bfebrero\b|\bmarzo\b|\babril\b|\bmayo\b|\bjunio\b|\bjulio\b|\bagosto\b|\bseptiembre\b|\boctubre\b|\bnoviembre\b|\bdiciembre\b",
]

ANTECEDENT_SECTION_PATTERNS: List[str] = [
    r"\bantecedentes?\b",
    r"\bantecedente\s+personal\b",
]

SECTION_HEADER_PATTERNS: List[str] = [
    r"^\s*recidiva\s*:?\s*$",
    r"^\s*recaida\s*:?\s*$",
]


def compile_patterns(patterns: Iterable[str]) -> List[re.Pattern[str]]:
    return [re.compile(pat, flags=re.IGNORECASE | re.UNICODE) for pat in patterns]


COMPILED_TRIGGER_PATTERNS: Dict[str, List[re.Pattern[str]]] = {
    name: compile_patterns(values) for name, values in TRIGGER_PATTERNS.items()
}
COMPILED_LOCAL_STRICT_PATTERNS = compile_patterns(LOCAL_STRICT_PATTERNS)
COMPILED_REGIONAL_PATTERNS = compile_patterns(REGIONAL_PATTERNS)
COMPILED_LOCAL_WEAK_PATTERNS = compile_patterns(LOCAL_WEAK_PATTERNS)
COMPILED_PRIMARY_SITE_FALSE_FRIEND_PATTERNS = compile_patterns(PRIMARY_SITE_FALSE_FRIEND_PATTERNS)
COMPILED_REGIONAL_FALSE_FRIEND_PATTERNS = compile_patterns(REGIONAL_FALSE_FRIEND_PATTERNS)
COMPILED_DISTANT_SUPPORT_PATTERNS = compile_patterns(DISTANT_SUPPORT_PATTERNS)
COMPILED_NEGATION_PATTERNS = compile_patterns(NEGATION_PATTERNS)
COMPILED_SPECULATION_PATTERNS = compile_patterns(SPECULATION_PATTERNS)
COMPILED_CONFIRMATORY_PATTERNS = compile_patterns(CONFIRMATORY_PATTERNS)
COMPILED_DIAGNOSTIC_ACTION_PATTERNS = compile_patterns(DIAGNOSTIC_ACTION_PATTERNS)
COMPILED_HISTORICAL_PATTERNS = compile_patterns(HISTORICAL_PATTERNS)
COMPILED_ANTECEDENT_SECTION_PATTERNS = compile_patterns(ANTECEDENT_SECTION_PATTERNS)
COMPILED_SECTION_HEADER_PATTERNS = compile_patterns(SECTION_HEADER_PATTERNS)


# -----------------------------------------------------------------------------
# Estructuras de datos
# -----------------------------------------------------------------------------

@dataclass
class MatchResult:
    method: str
    doc_name: str
    fold: str
    group: str
    match_id: int
    trigger_family: str
    trigger_rule: str
    matched_text: str
    matched_text_norm: str
    start: int
    end: int
    sentence_start: int
    sentence_end: int
    sentence_text: str
    sentence_text_norm: str
    context_window: str
    local_context_norm: str
    has_negation: bool
    has_speculation: bool
    has_positive_support: bool
    has_historical_context: bool
    has_local_support: bool
    has_strict_local_support: bool
    has_regional_support: bool
    has_primary_site_false_friend: bool
    has_regional_false_friend: bool
    has_distant_support: bool
    has_diagnostic_action: bool
    is_section_header: bool
    predicted_status: str
    confidence_score: int
    confidence_level: str
    decision_reason: str


@dataclass
class DocumentPrediction:
    method: str
    doc_name: str
    fold: str
    group: str
    n_matches: int
    n_pos_matches: int
    n_prob_matches: int
    n_neg_matches: int
    n_hist_matches: int
    n_other_matches: int
    predicted_state: str
    predicted_rec_any: int
    best_confidence_score: int
    best_confidence_level: str
    evidence_text: str
    evidence_reason: str
    gold_state: str
    gold_rec_any: int
    correct_state: int
    correct_rec_any: int


# -----------------------------------------------------------------------------
# Clasificación contextual
# -----------------------------------------------------------------------------

def any_pattern_matches(patterns: Sequence[re.Pattern[str]], text: str) -> bool:
    return any(p.search(text) for p in patterns)


def build_local_context(sentence_norm: str, rel_start: int, rel_end: int, pad: int = LOCAL_CONTEXT_CHARS) -> str:
    left = max(0, rel_start - pad)
    right = min(len(sentence_norm), rel_end + pad)
    return sentence_norm[left:right].strip()


def resolve_support_flags(local_context: str) -> Dict[str, bool]:
    strict_local = any_pattern_matches(COMPILED_LOCAL_STRICT_PATTERNS, local_context)
    regional = any_pattern_matches(COMPILED_REGIONAL_PATTERNS, local_context)
    weak_local = any_pattern_matches(COMPILED_LOCAL_WEAK_PATTERNS, local_context)
    primary_false_friend = any_pattern_matches(COMPILED_PRIMARY_SITE_FALSE_FRIEND_PATTERNS, local_context)
    regional_false_friend = any_pattern_matches(COMPILED_REGIONAL_FALSE_FRIEND_PATTERNS, local_context)

    # "mama" o "mamaria" solo ayudan si no son simplemente el sitio del primario.
    weak_local_effective = weak_local and not primary_false_friend

    # "axilar" en contexto claramente ganglionar no debe comportarse como local.
    regional_effective = regional and not regional_false_friend

    has_local_like_support = strict_local or regional_effective or weak_local_effective
    return {
        "strict_local": strict_local,
        "regional": regional_effective,
        "weak_local_effective": weak_local_effective,
        "primary_false_friend": primary_false_friend,
        "regional_false_friend": regional_false_friend,
        "local_like": has_local_like_support,
    }


def classify_match(
    sentence_text: str,
    matched_text: str,
    trigger_family: str,
) -> Tuple[str, int, str, Dict[str, bool], str]:
    sentence_norm = normalize_for_context(sentence_text)
    matched_norm = normalize_for_context(matched_text)
    rel_start, rel_end = relative_span(sentence_norm, matched_norm)
    local_context = build_local_context(sentence_norm, rel_start, rel_end)
    pre_context = sentence_norm[max(0, rel_start - LOCAL_CONTEXT_CHARS):rel_start]

    neg = any_pattern_matches(COMPILED_NEGATION_PATTERNS, local_context) or any_pattern_matches(
        COMPILED_NEGATION_PATTERNS, pre_context
    )
    spec = any_pattern_matches(COMPILED_SPECULATION_PATTERNS, local_context)
    confirm = any_pattern_matches(COMPILED_CONFIRMATORY_PATTERNS, local_context)
    diagnostic_action = any_pattern_matches(COMPILED_DIAGNOSTIC_ACTION_PATTERNS, local_context)
    hist = any_pattern_matches(COMPILED_HISTORICAL_PATTERNS, local_context)
    antecedent_section = any_pattern_matches(COMPILED_ANTECEDENT_SECTION_PATTERNS, pre_context)
    support = resolve_support_flags(local_context)
    local_like = support["local_like"]
    strict_local = support["strict_local"]
    regional = support["regional"]
    primary_false_friend = support["primary_false_friend"]
    regional_false_friend = support["regional_false_friend"]
    distant = any_pattern_matches(COMPILED_DISTANT_SUPPORT_PATTERNS, local_context)
    header = any_pattern_matches(COMPILED_SECTION_HEADER_PATTERNS, sentence_norm)

    is_strict_trigger = trigger_family == "trigger_strict_local"
    is_regional_trigger = trigger_family == "trigger_regional"

    score = 0
    reasons: List[str] = ["trigger_recidiva"]

    if is_strict_trigger:
        score += 2
        reasons.append("strict_trigger")
    if is_regional_trigger:
        score += 1
        reasons.append("regional_trigger")
    if strict_local:
        score += 2
        reasons.append("strict_local_support")
    if regional:
        score += 1
        reasons.append("regional_support")
    if confirm:
        score += 2
        reasons.append("positive_support")
    if neg:
        score += 1
        reasons.append("negation")
    if spec:
        reasons.append("speculation")
    if diagnostic_action:
        reasons.append("diagnostic_action")
    if hist:
        reasons.append("historical_context")
    if antecedent_section:
        reasons.append("antecedent_section")
    if distant:
        reasons.append("distant_support")
    if primary_false_friend:
        reasons.append("primary_site_false_friend")
    if regional_false_friend:
        reasons.append("regional_false_friend")
    if header:
        reasons.append("section_header")

    # Un trigger explícito estrictamente local se considera clínicamente afirmativo
    # salvo negación o hedge léxico claro.
    explicit_strict_affirmed = is_strict_trigger and not neg and not spec
    explicit_regional_affirmed = is_regional_trigger and not neg and not spec

    if header:
        label = "OTHER"
        reasons.append("header_only")
        score -= 2

    # NEG primero: importante para expresiones como "sin signos de recidiva locoregional".
    elif neg and (local_like or is_strict_trigger or is_regional_trigger):
        label = "NEG"
        reasons.append("local_or_regional_negated")

    # Si el contexto es claramente a distancia y no hay soporte local estricto,
    # no debemos activarlo como recidiva local.
    elif distant and not strict_local and not is_strict_trigger and not local_like:
        label = "OTHER"
        reasons.append("nonlocal_distant_context")
        score -= 2

    # Frases como "recidiva cutánea" o "recidiva local" explícitas suelen ser POS,
    # incluso si después se solicita estudio de extensión.
    elif explicit_strict_affirmed:
        label = "POS"
        reasons.append("explicit_strict_local_recurrence")

    # Soporte confirmatorio suficiente: compatible con recidiva, AP, biopsia, etc.
    elif local_like and confirm and not neg:
        label = "POS"
        reasons.append("local_affirmed")

    # Trigger regional explícito: más conservador que uno estrictamente local.
    # Solo lo elevamos a POS si además hay apoyo confirmatorio o no hay señales
    # de contexto metastásico/ganglionar ambiguo.
    elif explicit_regional_affirmed and not distant and not regional_false_friend:
        label = "POS"
        reasons.append("explicit_regional_recurrence")

    elif (spec or diagnostic_action) and (local_like or is_strict_trigger or is_regional_trigger):
        label = "PROB"
        reasons.append("local_or_regional_speculative")

    elif hist and antecedent_section and local_like and not confirm:
        label = "HIST"
        reasons.append("historical_antecedent_only")
        score -= 1

    # Si hay trigger genérico pero un contexto local estricto claro, mejor PROB que OTHER.
    elif strict_local:
        label = "PROB"
        reasons.append("strict_local_trigger_without_confirmation")
        score -= 1

    # Un trigger solo regional sin confirmación se deja en PROB, no en POS.
    elif regional:
        label = "PROB"
        reasons.append("regional_trigger_without_confirmation")
        score -= 1

    elif local_like:
        label = "PROB"
        reasons.append("weak_local_trigger_without_confirmation")
        score -= 1

    else:
        label = "OTHER"
        reasons.append("generic_trigger_not_local")
        score -= 1

    # Salvaguarda adicional: si solo parece "recidiva de ca mama" sin anclaje local,
    # no debe activar local por la mención de "mama".
    if label in {"POS", "PROB"} and primary_false_friend and not strict_local and not is_regional_trigger:
        label = "OTHER" # DUDA: SOLO DETECTAR RECIDIVA LOCAL O RECIDIVA GENERAL TMB? si
        reasons.append("primary_site_overrides_weak_local")
        score -= 2

    # Contexto axilar/ganglionar ambiguo: evitamos sobreactivar POS.
    if label == "POS" and regional_false_friend and not confirm and not is_strict_trigger:
        label = "PROB"
        reasons.append("regional_ganglionic_context_downgrade")
        score -= 1

    # Contexto claramente metastásico con solo apoyo regional o débil -> PROB/OTHER.
    if label == "POS" and distant and not strict_local and not confirm:
        label = "PROB"
        reasons.append("distant_context_downgrade")
        score -= 1

    if score >= CONFIDENCE_HIGH:
        level = "high"
    elif score >= CONFIDENCE_MEDIUM:
        level = "medium"
    else:
        level = "low"

    flags = {
        "has_negation": neg,
        "has_speculation": spec,
        "has_positive_support": confirm,
        "has_historical_context": hist or antecedent_section,
        "has_local_support": local_like,
        "has_strict_local_support": strict_local,
        "has_regional_support": regional,
        "has_primary_site_false_friend": primary_false_friend,
        "has_regional_false_friend": regional_false_friend,
        "has_distant_support": distant,
        "has_diagnostic_action": diagnostic_action,
        "is_section_header": header,
    }
    return label, score, "|".join(reasons), flags, local_context


# -----------------------------------------------------------------------------
# Extracción de matches
# -----------------------------------------------------------------------------

def iter_trigger_matches(text: str) -> Iterable[Tuple[str, str, re.Match[str]]]:
    for family, compiled_rules in COMPILED_TRIGGER_PATTERNS.items():
        for pattern in compiled_rules:
            for match in pattern.finditer(text):
                yield family, pattern.pattern, match


def deduplicate_trigger_spans(
    candidates: Sequence[Tuple[str, str, re.Match[str]]]
) -> List[Tuple[str, str, int, int, str]]:
    priority = {"trigger_strict_local": 3, "trigger_regional": 2, "trigger_generic": 1}
    normalized = [(family, rule, m.start(), m.end(), m.group(0)) for family, rule, m in candidates]
    normalized.sort(key=lambda x: (x[2], -(priority.get(x[0], 0)), -(x[3] - x[2])))

    kept: List[Tuple[str, str, int, int, str]] = []
    for item in normalized:
        family, rule, start, end, text = item
        overlaps = [i for i, old in enumerate(kept) if not (end <= old[2] or start >= old[3])]
        if not overlaps:
            kept.append(item)
            continue

        replace = False
        for idx in overlaps:
            old = kept[idx]
            old_score = (priority.get(old[0], 0), old[3] - old[2])
            new_score = (priority.get(family, 0), end - start)
            if new_score > old_score:
                kept[idx] = item
                replace = True
        if not replace:
            pass

    unique = {}
    for item in kept:
        unique[(item[2], item[3])] = item
    return sorted(unique.values(), key=lambda x: (x[2], x[3]))


def extract_matches_for_document(
    method: str,
    doc_name: str,
    fold: str,
    group: str,
    text: str,
) -> List[MatchResult]:
    sentence_spans = split_sentences_with_spans(text)
    search_text = normalize_for_matching(text)

    raw_candidates = list(iter_trigger_matches(search_text))
    deduped = deduplicate_trigger_spans(raw_candidates)

    results: List[MatchResult] = []
    for idx, (family, rule, start, end, _matched_text_lower) in enumerate(deduped, start=1):
        raw_match_text = text[start:end]
        sent_start, sent_end, sentence_text = find_sentence_for_span(sentence_spans, start, end)
        label, score, reason, flags, local_context = classify_match(sentence_text, raw_match_text, family)

        results.append(
            MatchResult(
                method=method,
                doc_name=doc_name,
                fold=fold,
                group=group,
                match_id=idx,
                trigger_family=family,
                trigger_rule=rule,
                matched_text=raw_match_text,
                matched_text_norm=normalize_for_reporting(raw_match_text),
                start=start,
                end=end,
                sentence_start=sent_start,
                sentence_end=sent_end,
                sentence_text=sentence_text,
                sentence_text_norm=normalize_for_reporting(sentence_text),
                context_window=extract_context_window(text, start, end),
                local_context_norm=local_context,
                has_negation=flags["has_negation"],
                has_speculation=flags["has_speculation"],
                has_positive_support=flags["has_positive_support"],
                has_historical_context=flags["has_historical_context"],
                has_local_support=flags["has_local_support"],
                has_strict_local_support=flags["has_strict_local_support"],
                has_regional_support=flags["has_regional_support"],
                has_primary_site_false_friend=flags["has_primary_site_false_friend"],
                has_regional_false_friend=flags["has_regional_false_friend"],
                has_distant_support=flags["has_distant_support"],
                has_diagnostic_action=flags["has_diagnostic_action"],
                is_section_header=flags["is_section_header"],
                predicted_status=label,
                confidence_score=score,
                confidence_level=(
                    "high" if score >= CONFIDENCE_HIGH else "medium" if score >= CONFIDENCE_MEDIUM else "low"
                ),
                decision_reason=reason,
            )
        )
    return results


# -----------------------------------------------------------------------------
# Agregación y métricas
# -----------------------------------------------------------------------------

def derive_gold_state(row: Dict[str, str], rec_cols: Sequence[str]) -> str:
    active_labels = {label for label in rec_cols if safe_float(row.get(label, 0.0)) > 0.0}
    if not active_labels:
        return "NONE"
    if "RECIDIVA-LOCAL-POS" in active_labels:
        return "POS"
    if "RECIDIVA-LOCAL-PROB" in active_labels:
        return "PROB"
    if "RECIDIVA-LOCAL-NEG" in active_labels:
        return "NEG"
    if "RECIDIVA-LOCAL" in active_labels:
        return "POS"
    return "MENTION"


def aggregate_document_prediction(
    method: str,
    doc_name: str,
    fold: str,
    group: str,
    matches: Sequence[MatchResult],
    gold_state: str,
    gold_rec_any: int,
) -> DocumentPrediction:
    pos_matches = [m for m in matches if m.predicted_status == "POS"]
    prob_matches = [m for m in matches if m.predicted_status == "PROB"]
    neg_matches = [m for m in matches if m.predicted_status == "NEG"]
    hist_matches = [m for m in matches if m.predicted_status == "HIST"]
    other_matches = [m for m in matches if m.predicted_status == "OTHER"]

    if pos_matches:
        predicted_state = "POS"
        evidence = max(pos_matches, key=lambda m: (m.confidence_score, -m.start))
    elif prob_matches:
        predicted_state = "PROB"
        evidence = max(prob_matches, key=lambda m: (m.confidence_score, -m.start))
    elif neg_matches:
        predicted_state = "NEG"
        evidence = max(neg_matches, key=lambda m: (m.confidence_score, -m.start))
    else:
        predicted_state = "NONE"
        fallback_matches = hist_matches or other_matches
        evidence = max(fallback_matches, key=lambda m: (m.confidence_score, -m.start)) if fallback_matches else None

    if evidence is not None:
        best_score = evidence.confidence_score
        best_level = evidence.confidence_level
        evidence_text = evidence.sentence_text
        evidence_reason = evidence.decision_reason
    else:
        best_score = 0
        best_level = "none"
        evidence_text = ""
        evidence_reason = "no_trigger_detected"

    predicted_rec_any = 1 if (pos_matches or prob_matches or neg_matches) else 0

    return DocumentPrediction(
        method=method,
        doc_name=doc_name,
        fold=fold,
        group=group,
        n_matches=len(matches),
        n_pos_matches=len(pos_matches),
        n_prob_matches=len(prob_matches),
        n_neg_matches=len(neg_matches),
        n_hist_matches=len(hist_matches),
        n_other_matches=len(other_matches),
        predicted_state=predicted_state,
        predicted_rec_any=predicted_rec_any,
        best_confidence_score=best_score,
        best_confidence_level=best_level,
        evidence_text=evidence_text,
        evidence_reason=evidence_reason,
        gold_state=gold_state,
        gold_rec_any=gold_rec_any,
        correct_state=int(predicted_state == gold_state),
        correct_rec_any=int(predicted_rec_any == gold_rec_any),
    )


def compute_binary_metrics(df: pd.DataFrame, gold_col: str, pred_col: str) -> Dict[str, float]:
    y_true = df[gold_col].astype(int)
    y_pred = df[pred_col].astype(int)

    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    accuracy = (tp + tn) / len(df) if len(df) else 0.0

    return {
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "accuracy": accuracy,
    }


def summarize_metrics(predictions_df: pd.DataFrame, group_cols: Sequence[str]) -> pd.DataFrame:
    rows: List[Dict[str, object]] = []
    for keys, subset in predictions_df.groupby(list(group_cols), dropna=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        row = {col: value for col, value in zip(group_cols, keys)}
        binary = compute_binary_metrics(subset, "gold_rec_any", "predicted_rec_any")
        row.update(
            {
                "n_docs": int(len(subset)),
                "gold_positive_docs": int(subset["gold_rec_any"].sum()),
                "pred_positive_docs": int(subset["predicted_rec_any"].sum()),
                "precision": binary["precision"],
                "recall": binary["recall"],
                "f1": binary["f1"],
                "accuracy": binary["accuracy"],
                "tp": binary["tp"],
                "tn": binary["tn"],
                "fp": binary["fp"],
                "fn": binary["fn"],
                "state_accuracy": float(subset["correct_state"].mean()) if len(subset) else 0.0,
            }
        )
        rows.append(row)
    return pd.DataFrame(rows)


# -----------------------------------------------------------------------------
# Lectura del corpus y ejecución
# -----------------------------------------------------------------------------

def analyze_method(root: Path, method: str, index_suffix: str = "") -> Tuple[List[MatchResult], List[DocumentPrediction]]:
    method_dir = root / method
    index_path = root / f"indice_recidiva_{method}{index_suffix}.csv"

    if not method_dir.is_dir():
        raise FileNotFoundError(f"No existe el directorio del método: {method_dir}")
    if not index_path.exists():
        raise FileNotFoundError(f"No existe el índice del método: {index_path}")

    fieldnames, rows = read_csv(index_path)
    required_cols = {"nombre", "grupo", "test_fold", "seq"}
    missing_required = sorted(required_cols - set(fieldnames))
    if missing_required:
        raise ValueError(f"Al método '{method}' le faltan columnas requeridas en el índice: {missing_required}")

    rec_cols = sorted([col for col in fieldnames if col.startswith("RECIDIVA-LOCAL")])
    if not rec_cols:
        raise ValueError(f"El método '{method}' no tiene columnas RECIDIVA-LOCAL* en el índice.")

    all_matches: List[MatchResult] = []
    all_predictions: List[DocumentPrediction] = []

    for row in rows:
        doc_name = str(row["nombre"]).strip()
        group = str(row["grupo"]).strip()
        fold_raw = str(row["test_fold"]).strip()
        fold_int = safe_int(fold_raw)
        fold = fold_raw if fold_int is None else str(fold_int)

        txt_path = method_dir / f"{doc_name}.txt"
        if not txt_path.exists():
            continue

        text = read_text(txt_path)
        matches = extract_matches_for_document(method, doc_name, fold, group, text)
        all_matches.extend(matches)

        gold_state = derive_gold_state(row, rec_cols)
        gold_rec_any = int(any(safe_float(row.get(col, 0.0)) > 0.0 for col in rec_cols))

        prediction = aggregate_document_prediction(
            method=method,
            doc_name=doc_name,
            fold=fold,
            group=group,
            matches=matches,
            gold_state=gold_state,
            gold_rec_any=gold_rec_any,
        )
        all_predictions.append(prediction)

    return all_matches, all_predictions


# -----------------------------------------------------------------------------
# Exportación
# -----------------------------------------------------------------------------

def export_dataframe(rows: List[Dict[str, object]], output_path: Path) -> None:
    df = pd.DataFrame(rows)
    if not df.empty:
        for col in df.columns:
            if pd.api.types.is_float_dtype(df[col]):
                df[col] = df[col].round(6)
    df.to_csv(output_path, index=False)


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------

def main() -> None:
    args = parse_args()
    root = Path(args.root)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    methods = list(args.methods)
    all_matches: List[MatchResult] = []
    all_predictions: List[DocumentPrediction] = []

    for method in methods:
        matches, predictions = analyze_method(root, method, args.index_suffix)
        all_matches.extend(matches)
        all_predictions.extend(predictions)

    matches_rows = [asdict(item) for item in all_matches]
    predictions_rows = [asdict(item) for item in all_predictions]

    export_dataframe(matches_rows, out_dir / "regex_matches.csv")
    export_dataframe(predictions_rows, out_dir / "regex_document_predictions.csv")

    predictions_df = pd.DataFrame(predictions_rows)
    if predictions_df.empty:
        print("No se generaron predicciones. Revisa rutas o contenido del corpus.")
        return

    summarize_metrics(predictions_df, ["method"]).to_csv(out_dir / "regex_metrics_by_method.csv", index=False)
    summarize_metrics(predictions_df, ["method", "fold"]).to_csv(out_dir / "regex_metrics_by_method_fold.csv", index=False)
    summarize_metrics(predictions_df, ["method", "group"]).to_csv(out_dir / "regex_metrics_by_group.csv", index=False)

    errors_df = predictions_df[
        (predictions_df["correct_rec_any"] == 0) | (predictions_df["correct_state"] == 0)
    ].copy()
    if not errors_df.empty:
        errors_df["error_type"] = errors_df.apply(
            lambda row: (
                "FP_binary" if row["gold_rec_any"] == 0 and row["predicted_rec_any"] == 1
                else "FN_binary" if row["gold_rec_any"] == 1 and row["predicted_rec_any"] == 0
                else "State_mismatch"
            ),
            axis=1,
        )
    errors_df.to_csv(out_dir / "regex_error_analysis.csv", index=False)

    print("Regex de recidiva finalizado correctamente.")
    print(f"Directorio de salida: {out_dir}")
    print(f"Métodos analizados: {', '.join(methods)}")
    print("Archivos generados:")
    print(" - regex_matches.csv")
    print(" - regex_document_predictions.csv")
    print(" - regex_metrics_by_method.csv")
    print(" - regex_metrics_by_method_fold.csv")
    print(" - regex_metrics_by_group.csv")
    print(" - regex_error_analysis.csv")


if __name__ == "__main__":
    main()
