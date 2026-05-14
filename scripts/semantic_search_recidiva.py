#!/usr/bin/env python3
"""Busqueda semantica para deteccion de recidiva local.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import math
import os
import re
import statistics
import unicodedata
from dataclasses import asdict, dataclass, replace
from itertools import product
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple


DEFAULT_METHODS = ["block", "field", "heuristic", "line"]
DEFAULT_ROOT = "task/recidiva"
DEFAULT_OUT = "reports/semantic_search_recidiva"
DEFAULT_MODEL = "sentence-transformers/paraphrase-multilingual-mpnet-base-v2"

SENTENCE_SPAN_RE = re.compile(r"[^.!?\n]+(?:[.!?]+|$)|[^\n]+", flags=re.UNICODE)
PARAGRAPH_SPAN_RE = re.compile(r"\S(?:.*?)(?=\n\s*\n|\Z)", flags=re.DOTALL)
WORD_SPAN_RE = re.compile(r"\S+", flags=re.UNICODE)

LEVEL_SENTENCE = "sentence"
LEVEL_PARAGRAPH = "paragraph"
LEVEL_DOCUMENT = "document"
DEFAULT_LEVEL_ORDER = [LEVEL_SENTENCE, LEVEL_PARAGRAPH, LEVEL_DOCUMENT]
DEFAULT_LEVELS = [LEVEL_SENTENCE, LEVEL_PARAGRAPH]
DEFAULT_LEVEL_WEIGHTS = {
    LEVEL_SENTENCE: 1.00,
    LEVEL_PARAGRAPH: 0.95,
    LEVEL_DOCUMENT: 0.85,
}
DEFAULT_LEVEL_THRESHOLDS = {
    LEVEL_SENTENCE: 0.42,
    LEVEL_PARAGRAPH: 0.45,
    LEVEL_DOCUMENT: 0.48,
}
DEFAULT_POS_THRESHOLD = 0.55
DEFAULT_PROB_THRESHOLD = 0.55
DEFAULT_NEG_THRESHOLD = 0.65
DEFAULT_POS_MARGIN = 0.00
DEFAULT_NEG_MARGIN = 0.00
DEFAULT_REQUIRE_ANCHOR_FOR_PRESENCE = True
DEFAULT_CV_RANDOM_SEED = 13
DECISION_MODE_HYBRID = "hybrid"
DECISION_MODE_SEMANTIC = "semantic"
CV_MODE_ROLLING_10 = "rolling-10"
CV_MODE_STRATIFIED_10 = "stratified-10"
CV_SELECTION_CLINICAL_F1 = "clinical_f1"
CV_FOLDS = [str(i) for i in range(10)]
LOCAL_CONTEXT_CHARS = 100
CONFIDENCE_HIGH = 5
CONFIDENCE_MEDIUM = 3

POS_THRESHOLDS = [0.50, 0.55, 0.60, 0.65, 0.70, 0.75]
NEG_THRESHOLDS = [0.50, 0.55, 0.60, 0.65, 0.70]
MARGINS = [0.00, 0.02, 0.03, 0.05]
LEVEL_THRESHOLD_OFFSETS = [-0.03, 0.00, 0.03]

LOCORREGIONAL_VARIANTS = r"(?:locoregional|locorregional)"
RECIDIVA_VARIANTS = r"(?:recidiva|reidiva|recivida|reciidva|recidva|recidvia)"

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
        r"\btumoracion\s+axilar\b",
    ],
    "trigger_local_affirmed": [
        r"\bletalid\w*\b",
        r"\bconglomerado\s+adenopatic[oa]\w*(?:\s+\w+){0,8}\s+axilar(?:es)?\b",
        r"\bconglomerado\s+axilar(?:es)?(?:\s+\w+){0,8}\s+adenopatic[oa]\w*\b",
    ],
    "trigger_local_suspicious": [
        r"\blesion\s+en\s+region\s+axilar\b",
        r"\beritema\s+en\s+lecho\b",
        r"\bsospecha\s+(?:de\s+)?progresion\s+local\b",
        r"\bprogresion\s+local\s+sospechos[ao]\b",
        r"\bsospechos[ao]\s+de\s+malignidad\b",
    ],
    "trigger_generic": [
        r"\b(?:recidiv\w*|reidiv\w*|recivid\w*|reciidv\w*|recidv\w*|recidvi\w*)\b",
        r"\brecaida(?:s)?\b",
        r"\brecurrenc(?:ia|ias)\b",
    ],
}

LOCAL_STRICT_PATTERNS: List[str] = [
    r"\blocal\b",
    r"\bcutane[ao]s?\b",
    r"\bsubcutane[ao]s?\b",
    r"\bpiel\b",
    r"\bletalid\w*\b",
    r"\bcicatriz(?:\s+quirurgica)?\b",
    r"\blecho\s+quirurgic[oa]\b",
    r"\blecho\s+de\s+reseccion\b",
    r"\bpared\s+toracic[ao]\b",
    r"\bpared\s+costal\b",
    r"\bpared\s+abdominal\b",
    r"\bpresacr[ao]\b",
    r"\bparaesternal\b",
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

CONFIRMATORY_PATTERNS: List[str] = [
    r"\bdiagnosticad[oa]\b",
    r"\bconfirmad[oa]\b",
    r"\bconfirmacion\b",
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
    r"\brecomienda\s+valoracion\s+ecografica\b",
    r"\bcito\s+con\s+eco\b",
    r"\bpendiente\s+de\s+(?:biopsia|puncion|ap)\b",
    r"\bpendiente\s+(?:biopsia|puncion|ap)\b",
    r"\bpara\s+biopsia\b",
    r"\bpara\s+puncion\b",
]

LOCAL_EXPLICIT_NEGATION_PATTERNS: List[str] = [
    r"\bsin\s+(?:signos|datos|evidencia)\s+de\s+(?:enfermedad|lesiones?|masas?|nodulos?)\s+(?:local|locorregional)\b",
    r"\b(?:cicatriz|lecho|anastomosis|munon|mesorrecto|presacro|pared\s+toracica|pared\s+abdominal)"
    r".{0,60}\bsin\s+(?:signos|datos|evidencia)\s+de\s+(?:enfermedad|lesiones?|masas?|nodulos?)\b",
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
    return [re.compile(pattern, flags=re.IGNORECASE | re.UNICODE) for pattern in patterns]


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
COMPILED_LOCAL_EXPLICIT_NEGATION_PATTERNS = compile_patterns(LOCAL_EXPLICIT_NEGATION_PATTERNS)
COMPILED_HISTORICAL_PATTERNS = compile_patterns(HISTORICAL_PATTERNS)
COMPILED_ANTECEDENT_SECTION_PATTERNS = compile_patterns(ANTECEDENT_SECTION_PATTERNS)
COMPILED_SECTION_HEADER_PATTERNS = compile_patterns(SECTION_HEADER_PATTERNS)

RECURRENCE_ANCHOR_RE = re.compile(
    r"\b(recidiv\w*|reidiv\w*|recivid\w*|reciidv\w*|recidv\w*|recidvi\w*|reca[ií]d\w*|recurren\w*)\b",
    flags=re.IGNORECASE | re.UNICODE,
)
LOCAL_CONTEXT_RE = re.compile(
    r"\b(local|locorregional|loco[- ]?regional|axilar|axila|cicatriz|cicatricial|"
    r"cut[aá]ne\w*|subcut[aá]ne\w*|piel|lecho|pared|anastomosis|mama|mamaria|"
    r"tor[aá]cic\w*|costal|abdominal|presacr\w*|mesorrectal|mu[nñ][oó]n|"
    r"retroareolar|ipsilateral|paraesternal|supraclavicular|ganglionar|regional)\b",
    flags=re.IGNORECASE | re.UNICODE,
)
FALSE_FRIEND_RE = re.compile(
    r"\b(enfermedad localizada|cambios postquir[úu]rgicos|mastectom[ií]a|"
    r"tumoraci[oó]n primaria|proceso tumoral|lesi[oó]n primaria|"
    r"sin evidencia de neoplasia|m[aá]rgenes quir[uú]rgicos sin evidencia|"
    r"ganglionar(?:es)?\s+axilar(?:es)?|adenopat[ií]as?\s+axilar(?:es)?)\b",
    flags=re.IGNORECASE | re.UNICODE,
)


# -----------------------------------------------------------------------------
# Estructuras
# -----------------------------------------------------------------------------

@dataclass(frozen=True)
class SemanticQuery:
    query_id: str
    polarity: str
    query_text: str
    weight: float = 1.0


@dataclass(frozen=True)
class Chunk:
    level: str
    chunk_id: int
    start: int
    end: int
    text: str
    n_words: int


@dataclass(frozen=True)
class LexicalEvidence:
    lexical_state: str
    lexical_confidence_score: int
    lexical_confidence_level: str
    lexical_reason: str
    lexical_evidence_text: str
    lexical_start: int
    lexical_end: int
    has_lexical_negation: bool
    has_lexical_speculation: bool
    has_lexical_positive_support: bool
    has_lexical_historical_context: bool
    has_lexical_local_support: bool
    has_lexical_strict_local_support: bool
    has_lexical_regional_support: bool
    has_lexical_primary_site_false_friend: bool
    has_lexical_regional_false_friend: bool
    has_lexical_distant_support: bool
    has_lexical_diagnostic_action: bool
    is_lexical_section_header: bool
    lexical_trigger_family: str


@dataclass
class Candidate:
    method: str
    doc_name: str
    fold: str
    group: str
    rank_in_level: int
    level: str
    chunk_id: int
    query_id: str
    query_polarity: str
    query_text: str
    similarity: float
    level_threshold: float
    level_weight: float
    query_weight: float
    decision_score: float
    above_threshold: int
    chunk_start: int
    chunk_end: int
    chunk_n_words: int
    chunk_text: str
    has_recurrence_anchor: bool
    has_local_context: bool
    has_false_friend: bool
    anchor_pass: bool
    anchor_reason: str


@dataclass
class DocumentPrediction:
    method: str
    doc_name: str
    fold: str
    group: str
    predicted_state: str
    predicted_rec_any: int
    gold_mention_any: int
    predicted_mention_any: int
    correct_mention_any: int
    gold_clinical_positive: int
    predicted_clinical_positive: int
    correct_clinical_positive: int
    mention_confidence: float
    presence_confidence: float
    # Compatibilidad: son confianzas heuristicas, no probabilidades calibradas.
    mention_probability: float
    presence_probability: float
    best_pos_score: float
    best_prob_score: float
    best_neg_score: float
    best_presence_score: float
    score_margin_presence_vs_neg: float
    best_similarity: float
    best_level: str
    best_query_id: str
    best_query_polarity: str
    best_query_text: str
    evidence_text: str
    evidence_start: int
    evidence_end: int
    anchor_pass: bool
    anchor_reason: str
    has_recurrence_anchor: bool
    has_local_context: bool
    has_false_friend: bool
    presence_anchor_pass: bool
    presence_anchor_reason: str
    presence_has_recurrence_anchor: bool
    presence_has_local_context: bool
    presence_has_false_friend: bool
    decision_reason: str
    gold_state: str
    gold_rec_any: int
    correct_state: int
    correct_rec_any: int
    decision_mode: str
    semantic_state_before_hybrid: str
    hybrid_source: str
    lexical_state: str
    lexical_confidence_score: int
    lexical_confidence_level: str
    lexical_reason: str
    lexical_evidence_text: str
    has_lexical_negation: bool
    has_lexical_speculation: bool
    has_lexical_positive_support: bool
    has_lexical_historical_context: bool
    has_lexical_local_support: bool
    has_lexical_strict_local_support: bool
    has_lexical_regional_support: bool
    has_lexical_primary_site_false_friend: bool
    has_lexical_regional_false_friend: bool
    has_lexical_distant_support: bool
    has_lexical_diagnostic_action: bool
    is_lexical_section_header: bool
    semantic_negation_allowed: bool
    semantic_negation_reason: str
    lexical_trigger_family: str


@dataclass
class DocumentScoring:
    method: str
    doc_name: str
    fold: str
    original_fold: str
    group: str
    lexical_evidence: LexicalEvidence
    gold_state: str
    candidates: List[Candidate]


@dataclass(frozen=True)
class CompactCandidate:
    candidate: Candidate
    above_threshold: int
    decision_score: float


@dataclass(frozen=True)
class CompactDecisionDoc:
    gold_state: str
    gold_mention_any: int
    gold_clinical_positive: int
    lexical_state: str
    pos_candidate: Optional[CompactCandidate]
    prob_candidate: Optional[CompactCandidate]
    neg_candidate: Optional[CompactCandidate]
    pos_rescue_allowed: bool
    prob_rescue_allowed: bool
    semantic_negation_allowed: bool


# -----------------------------------------------------------------------------
# CLI y utilidades
# -----------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Fase 3: busqueda semantica con Sentence Transformers para recidiva local. "
            "Lee task/recidiva y exporta evidencias/predicciones/metricas a reports."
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
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument(
        "--queries-file",
        default=None,
        help="CSV opcional con columnas query_id,polarity,query_text,weight.",
    )
    parser.add_argument("--device", default="auto", help="Dispositivo: auto, cpu, mps o cuda.")
    parser.add_argument("--batch-size", type=int, default=16, help="Batch size de embeddings.")
    parser.add_argument("--doc-batch-size", type=int, default=64, help="Documentos procesados por bloque.")
    parser.add_argument(
        "--levels",
        nargs="+",
        choices=DEFAULT_LEVEL_ORDER,
        default=DEFAULT_LEVELS,
        help="Niveles de fragmentacion a evaluar.",
    )
    parser.add_argument("--limit-docs", type=int, default=None, help="Opcional: limita documentos por metodo para pruebas.")
    parser.add_argument("--max-sentence-words", type=int, default=80)
    parser.add_argument("--max-paragraph-words", type=int, default=220)
    parser.add_argument("--paragraph-stride-words", type=int, default=80)
    parser.add_argument("--max-document-words", type=int, default=450)
    parser.add_argument("--sentence-threshold", type=float, default=DEFAULT_LEVEL_THRESHOLDS[LEVEL_SENTENCE])
    parser.add_argument("--paragraph-threshold", type=float, default=DEFAULT_LEVEL_THRESHOLDS[LEVEL_PARAGRAPH])
    parser.add_argument("--document-threshold", type=float, default=DEFAULT_LEVEL_THRESHOLDS[LEVEL_DOCUMENT])
    parser.add_argument("--pos-threshold", type=float, default=DEFAULT_POS_THRESHOLD)
    parser.add_argument("--prob-threshold", type=float, default=DEFAULT_PROB_THRESHOLD)
    parser.add_argument("--neg-threshold", type=float, default=DEFAULT_NEG_THRESHOLD)
    parser.add_argument("--pos-margin", type=float, default=DEFAULT_POS_MARGIN)
    parser.add_argument("--neg-margin", type=float, default=DEFAULT_NEG_MARGIN)
    parser.add_argument(
        "--decision-mode",
        choices=[DECISION_MODE_HYBRID, DECISION_MODE_SEMANTIC],
        default=DECISION_MODE_HYBRID,
        help="Modo de decision documental: hybrid combina regex clinica y semantica; semantic reproduce v3.",
    )
    parser.add_argument(
        "--require-anchor-for-presence",
        action=argparse.BooleanOptionalAction,
        default=DEFAULT_REQUIRE_ANCHOR_FOR_PRESENCE,
        help="Exige anclaje lexico clinico para aceptar predicciones POS/PROB.",
    )
    parser.add_argument(
        "--cv-mode",
        choices=[CV_MODE_ROLLING_10, CV_MODE_STRATIFIED_10],
        default=CV_MODE_STRATIFIED_10,
        help="Modo de validacion cruzada. stratified-10 genera folds estratificados; rolling-10 usa test_fold original.",
    )
    parser.add_argument(
        "--cv-random-seed",
        type=int,
        default=DEFAULT_CV_RANDOM_SEED,
        help="Semilla determinista para asignar folds en --cv-mode stratified-10.",
    )
    parser.add_argument(
        "--cv-selection-metric",
        choices=[CV_SELECTION_CLINICAL_F1],
        default=CV_SELECTION_CLINICAL_F1,
        help="Metrica usada para elegir umbrales en validacion.",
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


def strip_accents(text: str) -> str:
    normalized = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in normalized if not unicodedata.combining(ch))


def normalize_spaces(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def normalize_for_context(text: str) -> str:
    text = text.lower()
    text = strip_accents(text)
    return normalize_spaces(text)


def normalize_for_matching(text: str) -> str:
    return strip_accents(text.lower())


def clean_chunk_text(text: str) -> str:
    return normalize_spaces(text)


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


def relative_span(container: str, fragment: str) -> Tuple[int, int]:
    idx = container.find(fragment)
    if idx >= 0:
        return idx, idx + len(fragment)
    return (0, min(len(container), len(fragment)))


def build_local_context(sentence_norm: str, rel_start: int, rel_end: int, pad: int = LOCAL_CONTEXT_CHARS) -> str:
    left = max(0, rel_start - pad)
    right = min(len(sentence_norm), rel_end + pad)
    return sentence_norm[left:right].strip()


def any_pattern_matches(patterns: Sequence[re.Pattern[str]], text: str) -> bool:
    return any(pattern.search(text) for pattern in patterns)


# -----------------------------------------------------------------------------
# Queries
# -----------------------------------------------------------------------------

def default_queries() -> List[SemanticQuery]:
    return [
        SemanticQuery("pos_recidiva_local", "POS", "recidiva local confirmada del tumor"),
        SemanticQuery("pos_recaida_local", "POS", "recaida local o locorregional de la enfermedad"),
        SemanticQuery("pos_recidiva_cutanea", "POS", "recidiva cutanea subcutanea o en cicatriz quirurgica"),
        SemanticQuery("pos_recidiva_lecho", "POS", "recurrencia tumoral en lecho quirurgico"),
        SemanticQuery("pos_biopsia_recidiva", "POS", "biopsia compatible con recidiva tumoral local"),
        SemanticQuery("pos_recidiva_axilar", "POS", "recidiva axilar confirmada"),
        SemanticQuery("pos_recaida_axilar", "POS", "nueva recaida axilar"),
        SemanticQuery("prob_sospecha_recidiva_local", "PROB", "sospecha de recidiva local"),
        SemanticQuery("prob_descartar_recidiva_local", "PROB", "lesion a descartar recidiva local"),
        SemanticQuery("prob_posible_recaida_local", "PROB", "posible recaida local o locorregional"),
        SemanticQuery("prob_sospecha_axilar", "PROB", "sospecha de recidiva axilar"),
        SemanticQuery("prob_descartar_axilar", "PROB", "descartar recidiva axilar"),
        # Query secundaria: util para algunos positivos, pero demasiado amplia si pesa igual que recidiva explicita.
        SemanticQuery("prob_progresion_local", "PROB", "probable progresion local de la enfermedad", weight=0.6),
        SemanticQuery("neg_sin_recidiva", "NEG", "sin evidencia de recidiva local"),
        SemanticQuery("neg_no_signos_recidiva", "NEG", "no hay signos de recurrencia locorregional"),
        SemanticQuery("neg_descarta_recidiva", "NEG", "se descarta recidiva tumoral local"),
    ]


def load_queries(path: Path) -> List[SemanticQuery]:
    fieldnames, rows = read_csv(path)
    required = {"query_id", "polarity", "query_text"}
    missing = sorted(required - set(fieldnames))
    if missing:
        raise ValueError(f"Al fichero de queries le faltan columnas requeridas: {missing}")

    queries: List[SemanticQuery] = []
    valid_polarities = {"POS", "PROB", "NEG"}
    for idx, row in enumerate(rows, start=2):
        query_id = str(row.get("query_id", "")).strip()
        polarity = str(row.get("polarity", "")).strip().upper()
        query_text = str(row.get("query_text", "")).strip()
        weight = safe_float(row.get("weight", 1.0)) if str(row.get("weight", "")).strip() else 1.0
        if not query_id or not query_text:
            raise ValueError(f"Query incompleta en {path}:{idx}")
        if polarity not in valid_polarities:
            raise ValueError(f"Polaridad no valida en {path}:{idx}: {polarity}")
        queries.append(SemanticQuery(query_id, polarity, query_text, weight))

    if not queries:
        raise ValueError(f"El fichero de queries no contiene filas: {path}")
    return queries


def write_query_config(queries: Sequence[SemanticQuery], out_dir: Path) -> None:
    rows = [asdict(query) for query in queries]
    write_csv(rows, out_dir / "semantic_queries.csv", ["query_id", "polarity", "query_text", "weight"])


# -----------------------------------------------------------------------------
# Chunking
# -----------------------------------------------------------------------------

def count_words(text: str) -> int:
    return len(WORD_SPAN_RE.findall(text))


def word_spans(text: str) -> List[Tuple[int, int]]:
    return [match.span() for match in WORD_SPAN_RE.finditer(text)]


def chunk_long_span(
    level: str,
    text: str,
    start: int,
    end: int,
    max_words: int,
    stride_words: int,
    first_chunk_id: int,
) -> List[Chunk]:
    fragment = text[start:end]
    spans = word_spans(fragment)
    if not spans:
        return []

    if len(spans) <= max_words:
        cleaned = clean_chunk_text(fragment)
        return [Chunk(level, first_chunk_id, start, end, cleaned, len(spans))] if cleaned else []

    chunks: List[Chunk] = []
    step = max(1, max_words - stride_words)
    chunk_id = first_chunk_id
    for word_start_idx in range(0, len(spans), step):
        word_end_idx = min(len(spans), word_start_idx + max_words)
        local_start = spans[word_start_idx][0]
        local_end = spans[word_end_idx - 1][1]
        abs_start = start + local_start
        abs_end = start + local_end
        cleaned = clean_chunk_text(text[abs_start:abs_end])
        if cleaned:
            chunks.append(Chunk(level, chunk_id, abs_start, abs_end, cleaned, word_end_idx - word_start_idx))
            chunk_id += 1
        if word_end_idx >= len(spans):
            break
    return chunks


def split_sentences(text: str, max_words: int) -> List[Chunk]:
    chunks: List[Chunk] = []
    chunk_id = 1
    for match in SENTENCE_SPAN_RE.finditer(text):
        sentence = clean_chunk_text(match.group(0))
        if not sentence:
            continue
        parts = chunk_long_span(
            LEVEL_SENTENCE,
            text,
            match.start(),
            match.end(),
            max_words=max_words,
            stride_words=max_words // 3,
            first_chunk_id=chunk_id,
        )
        chunks.extend(parts)
        chunk_id += len(parts)
    if not chunks and text.strip():
        return [
            Chunk(
                LEVEL_SENTENCE,
                1,
                0,
                len(text),
                clean_chunk_text(text),
                count_words(text),
            )
        ]
    return chunks


def split_paragraphs(text: str, max_words: int, stride_words: int) -> List[Chunk]:
    chunks: List[Chunk] = []
    chunk_id = 1
    for match in PARAGRAPH_SPAN_RE.finditer(text):
        paragraph = clean_chunk_text(match.group(0))
        if not paragraph:
            continue
        parts = chunk_long_span(
            LEVEL_PARAGRAPH,
            text,
            match.start(),
            match.end(),
            max_words=max_words,
            stride_words=stride_words,
            first_chunk_id=chunk_id,
        )
        chunks.extend(parts)
        chunk_id += len(parts)
    return chunks


def build_document_chunk(text: str, max_words: int) -> List[Chunk]:
    spans = word_spans(text)
    if not spans:
        return []
    word_end_idx = min(len(spans), max_words)
    start = spans[0][0]
    end = spans[word_end_idx - 1][1]
    cleaned = clean_chunk_text(text[start:end])
    if not cleaned:
        return []
    return [Chunk(LEVEL_DOCUMENT, 1, start, end, cleaned, word_end_idx)]


def build_chunks(
    text: str,
    max_sentence_words: int,
    max_paragraph_words: int,
    paragraph_stride_words: int,
    max_document_words: int,
    levels: Sequence[str],
) -> List[Chunk]:
    chunks: List[Chunk] = []
    enabled = set(levels)
    if LEVEL_SENTENCE in enabled:
        chunks.extend(split_sentences(text, max_sentence_words))
    if LEVEL_PARAGRAPH in enabled:
        chunks.extend(split_paragraphs(text, max_paragraph_words, paragraph_stride_words))
    if LEVEL_DOCUMENT in enabled:
        chunks.extend(build_document_chunk(text, max_document_words))
    return chunks


# -----------------------------------------------------------------------------
# Gold labels y metricas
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


def empty_lexical_evidence(reason: str = "no_trigger_detected") -> LexicalEvidence:
    return LexicalEvidence(
        lexical_state="NONE",
        lexical_confidence_score=0,
        lexical_confidence_level="none",
        lexical_reason=reason,
        lexical_evidence_text="",
        lexical_start=-1,
        lexical_end=-1,
        has_lexical_negation=False,
        has_lexical_speculation=False,
        has_lexical_positive_support=False,
        has_lexical_historical_context=False,
        has_lexical_local_support=False,
        has_lexical_strict_local_support=False,
        has_lexical_regional_support=False,
        has_lexical_primary_site_false_friend=False,
        has_lexical_regional_false_friend=False,
        has_lexical_distant_support=False,
        has_lexical_diagnostic_action=False,
        is_lexical_section_header=False,
        lexical_trigger_family="",
    )


def resolve_support_flags(local_context: str) -> Dict[str, bool]:
    strict_local = any_pattern_matches(COMPILED_LOCAL_STRICT_PATTERNS, local_context)
    regional = any_pattern_matches(COMPILED_REGIONAL_PATTERNS, local_context)
    weak_local = any_pattern_matches(COMPILED_LOCAL_WEAK_PATTERNS, local_context)
    primary_false_friend = any_pattern_matches(COMPILED_PRIMARY_SITE_FALSE_FRIEND_PATTERNS, local_context)
    regional_false_friend = any_pattern_matches(COMPILED_REGIONAL_FALSE_FRIEND_PATTERNS, local_context)

    weak_local_effective = weak_local and not primary_false_friend
    regional_effective = regional and not regional_false_friend
    return {
        "strict_local": strict_local,
        "regional": regional_effective,
        "weak_local_effective": weak_local_effective,
        "primary_false_friend": primary_false_friend,
        "regional_false_friend": regional_false_friend,
        "local_like": strict_local or regional_effective or weak_local_effective,
    }


def classify_lexical_match(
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
    is_local_affirmed_trigger = trigger_family == "trigger_local_affirmed"
    is_local_suspicious_trigger = trigger_family == "trigger_local_suspicious"

    score = 0
    reasons: List[str] = ["trigger_recidiva"]

    if is_strict_trigger:
        score += 2
        reasons.append("strict_trigger")
    if is_regional_trigger:
        score += 1
        reasons.append("regional_trigger")
    if is_local_affirmed_trigger:
        score += 3
        reasons.append("local_affirmed_trigger")
    if is_local_suspicious_trigger:
        score += 2
        reasons.append("local_suspicious_trigger")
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

    explicit_strict_affirmed = is_strict_trigger and not neg and not spec
    explicit_regional_affirmed = is_regional_trigger and not neg and not spec
    explicit_local_affirmed = is_local_affirmed_trigger and not neg and not spec

    if header:
        label = "OTHER"
        reasons.append("header_only")
        score -= 2
    elif neg and (
        local_like
        or is_strict_trigger
        or is_regional_trigger
        or is_local_affirmed_trigger
        or is_local_suspicious_trigger
    ):
        label = "NEG"
        reasons.append("local_or_regional_negated")
    elif distant and not strict_local and not is_strict_trigger and not local_like:
        label = "OTHER"
        reasons.append("nonlocal_distant_context")
        score -= 2
    elif explicit_local_affirmed:
        label = "POS"
        reasons.append("explicit_local_affirmed_finding")
    elif explicit_strict_affirmed:
        label = "POS"
        reasons.append("explicit_strict_local_recurrence")
    elif is_local_suspicious_trigger and not neg and local_like:
        label = "PROB"
        reasons.append("local_suspicious_finding")
    elif is_local_suspicious_trigger and not neg:
        label = "OTHER"
        reasons.append("suspicious_finding_without_local_context")
        score -= 1
    elif local_like and confirm and not neg:
        label = "POS"
        reasons.append("local_affirmed")
    elif explicit_regional_affirmed and not distant and not regional_false_friend:
        label = "POS"
        reasons.append("explicit_regional_recurrence")
    elif is_local_affirmed_trigger and not neg:
        label = "PROB"
        reasons.append("local_affirmed_finding_with_uncertainty")
    elif (spec or diagnostic_action) and (local_like or is_strict_trigger or is_regional_trigger):
        label = "PROB"
        reasons.append("local_or_regional_speculative")
    elif hist and antecedent_section and local_like and not confirm:
        label = "HIST"
        reasons.append("historical_antecedent_only")
        score -= 1
    elif strict_local:
        label = "PROB"
        reasons.append("strict_local_trigger_without_confirmation")
        score -= 1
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

    if label in {"POS", "PROB"} and primary_false_friend and not strict_local and not is_regional_trigger:
        label = "OTHER"
        reasons.append("primary_site_overrides_weak_local")
        score -= 2

    if label == "POS" and regional_false_friend and not confirm and not is_strict_trigger:
        label = "PROB"
        reasons.append("regional_ganglionic_context_downgrade")
        score -= 1

    if label == "POS" and distant and not strict_local and not confirm:
        label = "PROB"
        reasons.append("distant_context_downgrade")
        score -= 1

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


def confidence_level(score: int) -> str:
    if score >= CONFIDENCE_HIGH:
        return "high"
    if score >= CONFIDENCE_MEDIUM:
        return "medium"
    return "low"


def build_lexical_evidence(
    state: str,
    score: int,
    reason: str,
    evidence_text: str,
    start: int,
    end: int,
    flags: Dict[str, bool],
    trigger_family: str,
) -> LexicalEvidence:
    return LexicalEvidence(
        lexical_state=state,
        lexical_confidence_score=score,
        lexical_confidence_level=confidence_level(score),
        lexical_reason=reason,
        lexical_evidence_text=clean_chunk_text(evidence_text),
        lexical_start=start,
        lexical_end=end,
        has_lexical_negation=flags["has_negation"],
        has_lexical_speculation=flags["has_speculation"],
        has_lexical_positive_support=flags["has_positive_support"],
        has_lexical_historical_context=flags["has_historical_context"],
        has_lexical_local_support=flags["has_local_support"],
        has_lexical_strict_local_support=flags["has_strict_local_support"],
        has_lexical_regional_support=flags["has_regional_support"],
        has_lexical_primary_site_false_friend=flags["has_primary_site_false_friend"],
        has_lexical_regional_false_friend=flags["has_regional_false_friend"],
        has_lexical_distant_support=flags["has_distant_support"],
        has_lexical_diagnostic_action=flags["has_diagnostic_action"],
        is_lexical_section_header=flags["is_section_header"],
        lexical_trigger_family=trigger_family,
    )


def iter_trigger_matches(text: str) -> Iterable[Tuple[str, str, re.Match[str]]]:
    for family, compiled_rules in COMPILED_TRIGGER_PATTERNS.items():
        for pattern in compiled_rules:
            for match in pattern.finditer(text):
                yield family, pattern.pattern, match


def deduplicate_trigger_spans(
    candidates: Sequence[Tuple[str, str, re.Match[str]]]
) -> List[Tuple[str, str, int, int, str]]:
    priority = {
        "trigger_strict_local": 5,
        "trigger_local_affirmed": 4,
        "trigger_regional": 3,
        "trigger_local_suspicious": 2,
        "trigger_generic": 1,
    }
    normalized = [(family, rule, match.start(), match.end(), match.group(0)) for family, rule, match in candidates]
    normalized.sort(key=lambda item: (item[2], -(priority.get(item[0], 0)), -(item[3] - item[2])))

    kept: List[Tuple[str, str, int, int, str]] = []
    for item in normalized:
        family, _rule, start, end, _text = item
        overlaps = [idx for idx, old in enumerate(kept) if not (end <= old[2] or start >= old[3])]
        if not overlaps:
            kept.append(item)
            continue
        for idx in overlaps:
            old = kept[idx]
            old_score = (priority.get(old[0], 0), old[3] - old[2])
            new_score = (priority.get(family, 0), end - start)
            if new_score > old_score:
                kept[idx] = item

    unique: Dict[Tuple[int, int], Tuple[str, str, int, int, str]] = {}
    for item in kept:
        unique[(item[2], item[3])] = item
    return sorted(unique.values(), key=lambda item: (item[2], item[3]))


def extract_lexical_evidences(text: str) -> List[LexicalEvidence]:
    if not text.strip():
        return []

    sentence_spans = split_sentences_with_spans(text)
    search_text = normalize_for_matching(text)
    raw_candidates = list(iter_trigger_matches(search_text))
    deduped = deduplicate_trigger_spans(raw_candidates)

    evidences: List[LexicalEvidence] = []
    for family, _rule, start, end, _matched_text_norm in deduped:
        raw_match_text = text[start:end]
        sent_start, sent_end, sentence_text = find_sentence_for_span(sentence_spans, start, end)
        label, score, reason, flags, _local_context = classify_lexical_match(sentence_text, raw_match_text, family)
        evidences.append(
            build_lexical_evidence(
                state=label,
                score=score,
                reason=reason,
                evidence_text=sentence_text,
                start=sent_start,
                end=sent_end,
                flags=flags,
                trigger_family=family,
            )
        )
    return evidences


def select_best_lexical_evidence(evidences: Sequence[LexicalEvidence]) -> LexicalEvidence:
    if not evidences:
        return empty_lexical_evidence()

    for state in ("POS", "PROB", "NEG"):
        matching = [evidence for evidence in evidences if evidence.lexical_state == state]
        if matching:
            return max(matching, key=lambda evidence: (evidence.lexical_confidence_score, -evidence.lexical_start))

    fallback = [evidence for evidence in evidences if evidence.lexical_state in {"HIST", "OTHER"}]
    if fallback:
        return max(fallback, key=lambda evidence: (evidence.lexical_confidence_score, -evidence.lexical_start))
    return empty_lexical_evidence()


def semantic_rescue_allowed(candidate: Optional[Candidate], require_anchor_for_presence: bool) -> bool:
    if candidate is None:
        return False
    if require_anchor_for_presence and not candidate.anchor_pass:
        return False

    lexical = select_best_lexical_evidence(extract_lexical_evidences(candidate.chunk_text))
    if lexical.lexical_state == "NEG":
        return False
    if lexical.has_lexical_negation:
        return False
    if lexical.has_lexical_primary_site_false_friend or lexical.has_lexical_regional_false_friend:
        return False
    if lexical.has_lexical_distant_support and not lexical.has_lexical_strict_local_support:
        return False
    return candidate.anchor_pass or lexical.lexical_state in {"POS", "PROB"}


def semantic_negation_allowed(candidate: Optional[Candidate]) -> Tuple[bool, str]:
    if candidate is None:
        return False, "no_negative_candidate"

    text = candidate.chunk_text or ""
    context = normalize_for_context(text)
    lexical = select_best_lexical_evidence(extract_lexical_evidences(text))

    if lexical.lexical_state == "NEG":
        return True, "lexical_negation"
    if lexical.lexical_state in {"POS", "PROB"}:
        return False, "lexical_presence_overrides_negative_similarity"

    has_recurrence_anchor = bool(RECURRENCE_ANCHOR_RE.search(context))
    has_negation = any_pattern_matches(COMPILED_NEGATION_PATTERNS, context)
    if has_recurrence_anchor and has_negation:
        return True, "recurrence_anchor_negated"

    if any_pattern_matches(COMPILED_LOCAL_EXPLICIT_NEGATION_PATTERNS, context):
        return True, "specific_local_negation"

    if has_negation:
        return False, "generic_negation_without_recurrence_anchor"
    return False, "negative_similarity_without_explicit_clinical_negation"


def evaluate_clinical_anchor(text: str) -> Dict[str, object]:
    """Evalua si un fragmento contiene anclajes minimos para recidiva local."""
    evidence = text or ""
    has_recurrence_anchor = bool(RECURRENCE_ANCHOR_RE.search(evidence))
    has_local_context = bool(LOCAL_CONTEXT_RE.search(evidence))
    has_false_friend = bool(FALSE_FRIEND_RE.search(evidence))
    lexical = select_best_lexical_evidence(extract_lexical_evidences(evidence))

    if lexical.lexical_state in {"POS", "PROB"}:
        anchor_pass = True
        anchor_reason = f"lexical_{lexical.lexical_state.lower()}"
    elif lexical.lexical_state == "NEG":
        anchor_pass = False
        anchor_reason = "lexical_negated_recurrence"
    elif has_false_friend and not has_recurrence_anchor:
        anchor_pass = False
        anchor_reason = "false_friend_without_recurrence_anchor"
    elif has_recurrence_anchor and has_local_context:
        anchor_pass = True
        anchor_reason = "recurrence_anchor_with_local_context"
    elif has_recurrence_anchor:
        anchor_pass = False
        anchor_reason = "recurrence_anchor_without_local_context"
    elif has_local_context:
        anchor_pass = False
        anchor_reason = "local_context_without_recurrence_anchor"
    else:
        anchor_pass = False
        anchor_reason = "missing_recurrence_and_local_context"

    return {
        "has_recurrence_anchor": has_recurrence_anchor,
        "has_local_context": has_local_context,
        "has_false_friend": has_false_friend,
        "anchor_pass": anchor_pass,
        "anchor_reason": anchor_reason,
    }


def score_to_probability(similarity: float, threshold: float) -> float:
    if threshold <= 0:
        return max(0.0, min(1.0, similarity))
    if similarity >= threshold:
        denom = max(1e-9, 1.0 - threshold)
        value = 0.5 + 0.5 * ((similarity - threshold) / denom)
    else:
        value = 0.5 * max(0.0, similarity) / threshold
    return round(max(0.0, min(1.0, value)), 6)


def compute_binary_metrics(rows: Sequence[Dict[str, object]], gold_col: str, pred_col: str) -> Dict[str, float]:
    tp = tn = fp = fn = 0
    for row in rows:
        y_true = int(row[gold_col])
        y_pred = int(row[pred_col])
        if y_true == 1 and y_pred == 1:
            tp += 1
        elif y_true == 0 and y_pred == 0:
            tn += 1
        elif y_true == 0 and y_pred == 1:
            fp += 1
        elif y_true == 1 and y_pred == 0:
            fn += 1

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    accuracy = (tp + tn) / len(rows) if rows else 0.0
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


def summarize_metrics(rows: Sequence[Dict[str, object]], group_cols: Sequence[str]) -> List[Dict[str, object]]:
    grouped: Dict[Tuple[object, ...], List[Dict[str, object]]] = {}
    for row in rows:
        key = tuple(row[col] for col in group_cols)
        grouped.setdefault(key, []).append(row)

    summary_rows: List[Dict[str, object]] = []
    for key in sorted(grouped.keys(), key=lambda values: tuple(str(value) for value in values)):
        subset = grouped[key]
        summary = {col: value for col, value in zip(group_cols, key)}
        mention_metrics = compute_binary_metrics(subset, "gold_mention_any", "predicted_mention_any")
        clinical_metrics = compute_binary_metrics(
            subset,
            "gold_clinical_positive",
            "predicted_clinical_positive",
        )
        state_accuracy = (
            sum(int(row["correct_state"]) for row in subset) / len(subset)
            if subset
            else 0.0
        )
        summary.update(
            {
                "n_docs": len(subset),
                "gold_mention_docs": sum(int(row["gold_mention_any"]) for row in subset),
                "pred_mention_docs": sum(int(row["predicted_mention_any"]) for row in subset),
                "gold_clinical_positive_docs": sum(int(row["gold_clinical_positive"]) for row in subset),
                "pred_clinical_positive_docs": sum(int(row["predicted_clinical_positive"]) for row in subset),
                "gold_positive_docs": sum(int(row["gold_clinical_positive"]) for row in subset),
                "pred_positive_docs": sum(int(row["predicted_clinical_positive"]) for row in subset),
                "mention_precision": mention_metrics["precision"],
                "mention_recall": mention_metrics["recall"],
                "mention_f1": mention_metrics["f1"],
                "mention_accuracy": mention_metrics["accuracy"],
                "mention_tp": mention_metrics["tp"],
                "mention_tn": mention_metrics["tn"],
                "mention_fp": mention_metrics["fp"],
                "mention_fn": mention_metrics["fn"],
                "clinical_precision": clinical_metrics["precision"],
                "clinical_recall": clinical_metrics["recall"],
                "clinical_f1": clinical_metrics["f1"],
                "clinical_accuracy": clinical_metrics["accuracy"],
                "clinical_tp": clinical_metrics["tp"],
                "clinical_tn": clinical_metrics["tn"],
                "clinical_fp": clinical_metrics["fp"],
                "clinical_fn": clinical_metrics["fn"],
                "precision": clinical_metrics["precision"],
                "recall": clinical_metrics["recall"],
                "f1": clinical_metrics["f1"],
                "accuracy": clinical_metrics["accuracy"],
                "tp": clinical_metrics["tp"],
                "tn": clinical_metrics["tn"],
                "fp": clinical_metrics["fp"],
                "fn": clinical_metrics["fn"],
                "state_accuracy": state_accuracy,
            }
        )
        summary_rows.append(summary)
    return summary_rows


# -----------------------------------------------------------------------------
# Modelo y recuperacion
# -----------------------------------------------------------------------------

def resolve_torch_device(device: Optional[str]) -> str:
    requested = (device or "auto").strip().lower()
    if requested != "auto":
        return requested

    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    try:
        import torch
    except ImportError:
        return "cpu"

    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def load_sentence_transformer(model_name: str, device: Optional[str]):
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise SystemExit(
            "No se pudo importar sentence_transformers. Instala las dependencias, por ejemplo:\n"
            "  .venv/bin/python -m pip install sentence-transformers torch\n"
            "y vuelve a ejecutar este script con .venv/bin/python."
        ) from exc

    resolved_device = resolve_torch_device(device)
    model = SentenceTransformer(model_name, device=resolved_device)
    return model, resolved_device


def encode_texts(model, texts: Sequence[str], batch_size: int):
    import numpy as np

    embeddings = model.encode(
        list(texts),
        batch_size=batch_size,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    embeddings = np.asarray(embeddings, dtype=np.float32)
    embeddings = np.nan_to_num(embeddings, nan=0.0, posinf=1.0, neginf=-1.0)
    embeddings = np.clip(embeddings, -1.0, 1.0)
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    norms = np.where(norms > 0.0, norms, 1.0).astype(np.float32)
    return embeddings / norms


def cosine_similarity_matrix(left_embeddings, right_embeddings):
    import numpy as np

    left = np.asarray(left_embeddings, dtype=np.float64)
    right = np.asarray(right_embeddings, dtype=np.float64)
    left = np.nan_to_num(left, nan=0.0, posinf=1.0, neginf=-1.0)
    right = np.nan_to_num(right, nan=0.0, posinf=1.0, neginf=-1.0)
    left = np.clip(left, -1.0, 1.0)
    right = np.clip(right, -1.0, 1.0)

    left_norms = np.linalg.norm(left, axis=1, keepdims=True)
    right_norms = np.linalg.norm(right, axis=1, keepdims=True)
    left = left / np.where(left_norms > 0.0, left_norms, 1.0)
    right = right / np.where(right_norms > 0.0, right_norms, 1.0)

    with np.errstate(all="ignore"):
        similarities = np.einsum("ij,kj->ik", left, right, optimize=True)
    similarities = np.nan_to_num(similarities, nan=0.0, posinf=1.0, neginf=-1.0)
    return np.clip(similarities, -1.0, 1.0)


def better_polarity_candidate(candidate: Candidate, old: Optional[Candidate]) -> bool:
    if old is None:
        return True
    if candidate.above_threshold != old.above_threshold:
        return candidate.above_threshold > old.above_threshold
    return candidate.decision_score > old.decision_score


def select_prediction(
    method: str,
    doc_name: str,
    fold: str,
    group: str,
    best_by_polarity: Dict[str, Candidate],
    best_any: Optional[Candidate],
    lexical_evidence: LexicalEvidence,
    gold_state: str,
    pos_threshold: float,
    prob_threshold: float,
    neg_threshold: float,
    pos_margin: float,
    neg_margin: float,
    require_anchor_for_presence: bool,
    decision_mode: str,
) -> DocumentPrediction:
    def usable_score(candidate: Optional[Candidate]) -> float:
        if candidate is None or not candidate.above_threshold:
            return 0.0
        return float(candidate.decision_score)

    pos_candidate = best_by_polarity.get("POS")
    prob_candidate = best_by_polarity.get("PROB")
    neg_candidate = best_by_polarity.get("NEG")

    best_pos_score = usable_score(pos_candidate)
    best_prob_score = usable_score(prob_candidate)
    best_neg_score = usable_score(neg_candidate)

    if best_pos_score >= best_prob_score:
        presence_candidate = pos_candidate
        presence_state = "POS"
        presence_threshold = pos_threshold
        best_presence_score = best_pos_score
    else:
        presence_candidate = prob_candidate
        presence_state = "PROB"
        presence_threshold = prob_threshold
        best_presence_score = best_prob_score

    score_margin_presence_vs_neg = best_presence_score - best_neg_score
    presence_anchor_pass = bool(presence_candidate.anchor_pass) if presence_candidate is not None else False
    presence_anchor_reason = presence_candidate.anchor_reason if presence_candidate is not None else "no_presence_evidence"
    presence_has_recurrence_anchor = (
        bool(presence_candidate.has_recurrence_anchor) if presence_candidate is not None else False
    )
    presence_has_local_context = bool(presence_candidate.has_local_context) if presence_candidate is not None else False
    presence_has_false_friend = bool(presence_candidate.has_false_friend) if presence_candidate is not None else False

    if best_neg_score >= neg_threshold and best_neg_score > best_presence_score + neg_margin:
        best = neg_candidate
        predicted_state = "NEG"
        reason = "negative_score_dominates"
    elif best_presence_score >= presence_threshold and best_presence_score > best_neg_score + pos_margin:
        best = presence_candidate
        if best is not None and (best.anchor_pass or not require_anchor_for_presence):
            predicted_state = presence_state
            reason = "presence_score_with_anchor" if best.anchor_pass else "presence_score_anchor_not_required"
        else:
            predicted_state = "NONE"
            reason = "presence_score_without_required_anchor"
    else:
        best = max(
            [item for item in [pos_candidate, prob_candidate, neg_candidate, best_any] if item is not None],
            key=lambda item: item.decision_score,
            default=None,
        )
        predicted_state = "NONE"
        reason = "below_threshold_or_ambiguous"

    semantic_state_before_hybrid = predicted_state
    semantic_negation_allowed_flag, semantic_negation_reason = semantic_negation_allowed(neg_candidate)
    hybrid_source = DECISION_MODE_SEMANTIC
    if decision_mode == DECISION_MODE_HYBRID:
        if lexical_evidence.lexical_state in {"POS", "PROB"}:
            predicted_state = lexical_evidence.lexical_state
            hybrid_source = "lexical_presence"
            reason = lexical_evidence.lexical_reason
        elif lexical_evidence.lexical_state == "NEG":
            predicted_state = "NEG"
            hybrid_source = "lexical_negation"
            reason = lexical_evidence.lexical_reason
        elif semantic_state_before_hybrid in {"POS", "PROB"} and semantic_rescue_allowed(
            presence_candidate,
            require_anchor_for_presence=require_anchor_for_presence,
        ):
            predicted_state = semantic_state_before_hybrid
            hybrid_source = "semantic_rescue"
            reason = f"semantic_rescue:{reason}"
        elif semantic_state_before_hybrid == "NEG":
            if semantic_negation_allowed_flag:
                predicted_state = "NEG"
                hybrid_source = "semantic_negation"
                reason = f"semantic_negation:{reason}:{semantic_negation_reason}"
            else:
                predicted_state = "NONE"
                hybrid_source = "semantic_negation_blocked"
                reason = f"semantic_negation_blocked:{semantic_negation_reason}"
        else:
            predicted_state = "NONE"
            hybrid_source = "hybrid_none"
            reason = "hybrid_no_lexical_or_semantic_presence"

    gold_mention_any = int(gold_state != "NONE")
    predicted_mention_any = int(predicted_state != "NONE")
    gold_clinical_positive = int(gold_state in {"POS", "PROB"})
    predicted_clinical_positive = int(predicted_state in {"POS", "PROB"})

    # Compatibilidad: *_rec_any pasa a representar positividad clinica, no cualquier mencion.
    gold_rec_any = gold_clinical_positive
    predicted_rec_any = predicted_clinical_positive

    if best is None:
        mention_confidence = 0.0
        presence_confidence = 0.0
        best_similarity = 0.0
        best_level = ""
        best_query_id = ""
        best_query_polarity = ""
        best_query_text = ""
        evidence_text = ""
        evidence_start = -1
        evidence_end = -1
        anchor_pass = False
        anchor_reason = "no_evidence"
        has_recurrence_anchor = False
        has_local_context = False
        has_false_friend = False
    else:
        mention_confidence = score_to_probability(best.similarity, best.level_threshold)
        presence_confidence = (
            score_to_probability(presence_candidate.similarity, presence_candidate.level_threshold)
            if presence_candidate is not None
            else 0.0
        )
        best_similarity = best.similarity
        best_level = best.level
        best_query_id = best.query_id
        best_query_polarity = best.query_polarity
        best_query_text = best.query_text
        evidence_text = best.chunk_text
        evidence_start = best.chunk_start
        evidence_end = best.chunk_end
        anchor_pass = best.anchor_pass
        anchor_reason = best.anchor_reason
        has_recurrence_anchor = best.has_recurrence_anchor
        has_local_context = best.has_local_context
        has_false_friend = best.has_false_friend

    if decision_mode == DECISION_MODE_HYBRID and hybrid_source.startswith("lexical_"):
        evidence_text = lexical_evidence.lexical_evidence_text
        evidence_start = lexical_evidence.lexical_start
        evidence_end = lexical_evidence.lexical_end
        anchor_pass = lexical_evidence.lexical_state in {"POS", "PROB"}
        anchor_reason = lexical_evidence.lexical_reason
        has_recurrence_anchor = lexical_evidence.lexical_state != "NONE"
        has_local_context = lexical_evidence.has_lexical_local_support
        has_false_friend = (
            lexical_evidence.has_lexical_primary_site_false_friend
            or lexical_evidence.has_lexical_regional_false_friend
        )

    return DocumentPrediction(
        method=method,
        doc_name=doc_name,
        fold=fold,
        group=group,
        predicted_state=predicted_state,
        predicted_rec_any=predicted_rec_any,
        gold_mention_any=gold_mention_any,
        predicted_mention_any=predicted_mention_any,
        correct_mention_any=int(predicted_mention_any == gold_mention_any),
        gold_clinical_positive=gold_clinical_positive,
        predicted_clinical_positive=predicted_clinical_positive,
        correct_clinical_positive=int(predicted_clinical_positive == gold_clinical_positive),
        mention_confidence=mention_confidence,
        presence_confidence=presence_confidence,
        mention_probability=mention_confidence,
        presence_probability=presence_confidence,
        best_pos_score=best_pos_score,
        best_prob_score=best_prob_score,
        best_neg_score=best_neg_score,
        best_presence_score=best_presence_score,
        score_margin_presence_vs_neg=score_margin_presence_vs_neg,
        best_similarity=best_similarity,
        best_level=best_level,
        best_query_id=best_query_id,
        best_query_polarity=best_query_polarity,
        best_query_text=best_query_text,
        evidence_text=evidence_text,
        evidence_start=evidence_start,
        evidence_end=evidence_end,
        anchor_pass=anchor_pass,
        anchor_reason=anchor_reason,
        has_recurrence_anchor=has_recurrence_anchor,
        has_local_context=has_local_context,
        has_false_friend=has_false_friend,
        presence_anchor_pass=presence_anchor_pass,
        presence_anchor_reason=presence_anchor_reason,
        presence_has_recurrence_anchor=presence_has_recurrence_anchor,
        presence_has_local_context=presence_has_local_context,
        presence_has_false_friend=presence_has_false_friend,
        decision_reason=reason,
        gold_state=gold_state,
        gold_rec_any=gold_rec_any,
        correct_state=int(predicted_state == gold_state),
        correct_rec_any=int(predicted_rec_any == gold_rec_any),
        decision_mode=decision_mode,
        semantic_state_before_hybrid=semantic_state_before_hybrid,
        hybrid_source=hybrid_source,
        lexical_state=lexical_evidence.lexical_state,
        lexical_confidence_score=lexical_evidence.lexical_confidence_score,
        lexical_confidence_level=lexical_evidence.lexical_confidence_level,
        lexical_reason=lexical_evidence.lexical_reason,
        lexical_evidence_text=lexical_evidence.lexical_evidence_text,
        has_lexical_negation=lexical_evidence.has_lexical_negation,
        has_lexical_speculation=lexical_evidence.has_lexical_speculation,
        has_lexical_positive_support=lexical_evidence.has_lexical_positive_support,
        has_lexical_historical_context=lexical_evidence.has_lexical_historical_context,
        has_lexical_local_support=lexical_evidence.has_lexical_local_support,
        has_lexical_strict_local_support=lexical_evidence.has_lexical_strict_local_support,
        has_lexical_regional_support=lexical_evidence.has_lexical_regional_support,
        has_lexical_primary_site_false_friend=lexical_evidence.has_lexical_primary_site_false_friend,
        has_lexical_regional_false_friend=lexical_evidence.has_lexical_regional_false_friend,
        has_lexical_distant_support=lexical_evidence.has_lexical_distant_support,
        has_lexical_diagnostic_action=lexical_evidence.has_lexical_diagnostic_action,
        is_lexical_section_header=lexical_evidence.is_lexical_section_header,
        semantic_negation_allowed=semantic_negation_allowed_flag,
        semantic_negation_reason=semantic_negation_reason,
        lexical_trigger_family=lexical_evidence.lexical_trigger_family,
    )


def process_document_batch(
    docs: Sequence[Dict[str, object]],
    queries: Sequence[SemanticQuery],
    query_embeddings,
    model,
    thresholds: Dict[str, float],
    level_weights: Dict[str, float],
    batch_size: int,
) -> List[DocumentScoring]:
    flat_chunks: List[Tuple[int, Chunk]] = []
    texts: List[str] = []
    for doc_idx, doc in enumerate(docs):
        for chunk in doc["chunks"]:  # type: ignore[index]
            flat_chunks.append((doc_idx, chunk))
            texts.append(chunk.text)

    raw_candidates_by_doc: Dict[int, List[Candidate]] = {idx: [] for idx in range(len(docs))}

    if texts:
        chunk_embeddings = encode_texts(model, texts, batch_size=batch_size)
        similarities = cosine_similarity_matrix(chunk_embeddings, query_embeddings)

        for chunk_idx, (doc_idx, chunk) in enumerate(flat_chunks):
            doc = docs[doc_idx]
            anchor_flags = evaluate_clinical_anchor(chunk.text)
            for query_idx, query in enumerate(queries):
                similarity = float(similarities[chunk_idx, query_idx])
                threshold = thresholds[chunk.level]
                level_weight = level_weights[chunk.level]
                decision_score = similarity * level_weight * query.weight
                candidate = Candidate(
                    method=str(doc["method"]),
                    doc_name=str(doc["doc_name"]),
                    fold=str(doc["fold"]),
                    group=str(doc["group"]),
                    rank_in_level=0,
                    level=chunk.level,
                    chunk_id=chunk.chunk_id,
                    query_id=query.query_id,
                    query_polarity=query.polarity,
                    query_text=query.query_text,
                    similarity=similarity,
                    level_threshold=threshold,
                    level_weight=level_weight,
                    query_weight=query.weight,
                    decision_score=decision_score,
                    above_threshold=int(similarity >= threshold),
                    chunk_start=chunk.start,
                    chunk_end=chunk.end,
                    chunk_n_words=chunk.n_words,
                    chunk_text=chunk.text,
                    has_recurrence_anchor=bool(anchor_flags["has_recurrence_anchor"]),
                    has_local_context=bool(anchor_flags["has_local_context"]),
                    has_false_friend=bool(anchor_flags["has_false_friend"]),
                    anchor_pass=bool(anchor_flags["anchor_pass"]),
                    anchor_reason=str(anchor_flags["anchor_reason"]),
                )
                raw_candidates_by_doc.setdefault(doc_idx, []).append(candidate)

    scoring_rows: List[DocumentScoring] = []
    for doc_idx, doc in enumerate(docs):
        scoring_rows.append(
            DocumentScoring(
                method=str(doc["method"]),
                doc_name=str(doc["doc_name"]),
                fold=str(doc["fold"]),
                original_fold=str(doc["fold"]),
                group=str(doc["group"]),
                lexical_evidence=doc.get("lexical_evidence", empty_lexical_evidence()),  # type: ignore[arg-type]
                gold_state=str(doc["gold_state"]),
                candidates=raw_candidates_by_doc.get(doc_idx, []),
            )
        )

    return scoring_rows


# -----------------------------------------------------------------------------
# Lectura de corpus y ejecucion
# -----------------------------------------------------------------------------

def build_documents_for_method(
    root: Path,
    method: str,
    rows: Sequence[Dict[str, str]],
    rec_cols: Sequence[str],
    args: argparse.Namespace,
) -> List[Dict[str, object]]:
    method_dir = root / method
    docs: List[Dict[str, object]] = []

    for row in rows:
        doc_name = str(row["nombre"]).strip()
        group = str(row["grupo"]).strip()
        fold_raw = str(row["test_fold"]).strip()
        fold_int = safe_int(fold_raw)
        fold = fold_raw if fold_int is None else str(fold_int)
        txt_path = method_dir / f"{doc_name}.txt"
        text = read_text(txt_path) if txt_path.exists() else ""
        lexical_evidence = select_best_lexical_evidence(extract_lexical_evidences(text))
        chunks = build_chunks(
            text,
            max_sentence_words=args.max_sentence_words,
            max_paragraph_words=args.max_paragraph_words,
            paragraph_stride_words=args.paragraph_stride_words,
            max_document_words=args.max_document_words,
            levels=args.levels,
        )
        gold_state = derive_gold_state(row, rec_cols)
        docs.append(
            {
                "method": method,
                "doc_name": doc_name,
                "fold": fold,
                "group": group,
                "lexical_evidence": lexical_evidence,
                "chunks": chunks,
                "gold_state": gold_state,
            }
        )
        if args.limit_docs is not None and len(docs) >= args.limit_docs:
            break

    return docs


def iter_batches(items: Sequence[Dict[str, object]], batch_size: int) -> Iterable[Sequence[Dict[str, object]]]:
    for start in range(0, len(items), batch_size):
        yield items[start:start + batch_size]


def analyze_method(
    root: Path,
    method: str,
    model,
    queries: Sequence[SemanticQuery],
    query_embeddings,
    thresholds: Dict[str, float],
    level_weights: Dict[str, float],
    args: argparse.Namespace,
) -> List[DocumentScoring]:
    method_dir = root / method
    index_path = root / f"indice_recidiva_{method}{args.index_suffix}.csv"

    if not method_dir.is_dir():
        raise FileNotFoundError(f"No existe el directorio del metodo: {method_dir}")
    if not index_path.exists():
        raise FileNotFoundError(f"No existe el indice del metodo: {index_path}")

    fieldnames, rows = read_csv(index_path)
    required_cols = {"nombre", "grupo", "test_fold", "seq"}
    missing_required = sorted(required_cols - set(fieldnames))
    if missing_required:
        raise ValueError(f"Al metodo '{method}' le faltan columnas requeridas: {missing_required}")

    rec_cols = sorted([col for col in fieldnames if col.startswith("RECIDIVA-LOCAL")])
    if not rec_cols:
        raise ValueError(f"El metodo '{method}' no tiene columnas RECIDIVA-LOCAL* en el indice.")

    docs = build_documents_for_method(root, method, rows, rec_cols, args)
    all_scoring: List[DocumentScoring] = []

    total_batches = math.ceil(len(docs) / max(1, args.doc_batch_size))
    for batch_idx, doc_batch in enumerate(iter_batches(docs, max(1, args.doc_batch_size)), start=1):
        scoring_rows = process_document_batch(
            docs=doc_batch,
            queries=queries,
            query_embeddings=query_embeddings,
            model=model,
            thresholds=thresholds,
            level_weights=level_weights,
            batch_size=args.batch_size,
        )
        all_scoring.extend(scoring_rows)
        print(f"[{method}] batch {batch_idx}/{total_batches}: {len(scoring_rows)} documentos", flush=True)

    return all_scoring


# -----------------------------------------------------------------------------
# Exportacion
# -----------------------------------------------------------------------------

def format_value(value: object) -> object:
    if isinstance(value, float):
        return round(value, 6)
    return value


def write_csv(rows: Sequence[Dict[str, object]], output_path: Path, fieldnames: Optional[Sequence[str]] = None) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        discovered: List[str] = []
        seen = set()
        for row in rows:
            for key in row.keys():
                if key not in seen:
                    seen.add(key)
                    discovered.append(key)
        fieldnames = discovered

    with open(output_path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fieldnames))
        writer.writeheader()
        for row in rows:
            writer.writerow({key: format_value(row.get(key, "")) for key in fieldnames})


def cv_fold_source(cv_mode: str) -> str:
    if cv_mode == CV_MODE_ROLLING_10:
        return "original_test_fold"
    if cv_mode == CV_MODE_STRATIFIED_10:
        return "stratified_generated"
    raise ValueError(f"Modo CV no soportado: {cv_mode}")


def build_run_config_rows(args: argparse.Namespace, thresholds: Dict[str, float], level_weights: Dict[str, float]) -> List[Dict[str, object]]:
    rows = [
        {"key": "model", "value": args.model},
        {"key": "queries_file", "value": args.queries_file or "default_queries"},
        {"key": "requested_device", "value": args.device},
        {"key": "methods", "value": ",".join(args.methods)},
        {"key": "index_suffix", "value": args.index_suffix},
        {"key": "cv_mode", "value": args.cv_mode},
        {"key": "cv_selection_metric", "value": args.cv_selection_metric},
        {"key": "cv_fold_source", "value": cv_fold_source(args.cv_mode)},
        {"key": "cv_n_splits", "value": len(CV_FOLDS)},
        {"key": "cv_random_seed", "value": args.cv_random_seed if args.cv_mode == CV_MODE_STRATIFIED_10 else ""},
        {"key": "levels", "value": ",".join(args.levels)},
        {"key": "limit_docs", "value": args.limit_docs if args.limit_docs is not None else ""},
        {"key": "batch_size", "value": args.batch_size},
        {"key": "doc_batch_size", "value": args.doc_batch_size},
        {"key": "max_sentence_words", "value": args.max_sentence_words},
        {"key": "max_paragraph_words", "value": args.max_paragraph_words},
        {"key": "paragraph_stride_words", "value": args.paragraph_stride_words},
        {"key": "max_document_words", "value": args.max_document_words},
        {"key": "pos_threshold", "value": args.pos_threshold},
        {"key": "prob_threshold", "value": args.prob_threshold},
        {"key": "neg_threshold", "value": args.neg_threshold},
        {"key": "pos_margin", "value": args.pos_margin},
        {"key": "neg_margin", "value": args.neg_margin},
        {"key": "decision_mode", "value": args.decision_mode},
        {"key": "require_anchor_for_presence", "value": args.require_anchor_for_presence},
    ]
    for level in DEFAULT_LEVEL_ORDER:
        rows.append({"key": f"threshold_{level}", "value": thresholds[level]})
        rows.append({"key": f"level_weight_{level}", "value": level_weights[level]})
    return rows


def level_threshold_grid(base_threshold: float) -> List[float]:
    values = {
        round(max(0.0, min(1.0, base_threshold + offset)), 2)
        for offset in LEVEL_THRESHOLD_OFFSETS
    }
    return sorted(values)


def iter_level_threshold_sets(
    args: argparse.Namespace,
    base_thresholds: Dict[str, float],
) -> Iterable[Dict[str, float]]:
    active_levels = [level for level in DEFAULT_LEVEL_ORDER if level in set(args.levels)]
    grids = [level_threshold_grid(base_thresholds[level]) for level in active_levels]
    for values in product(*grids):
        thresholds = dict(base_thresholds)
        thresholds.update({level: value for level, value in zip(active_levels, values)})
        yield thresholds


def candidate_for_level_thresholds(candidate: Candidate, level_thresholds: Dict[str, float]) -> Candidate:
    threshold = level_thresholds[candidate.level]
    return replace(
        candidate,
        level_threshold=threshold,
        above_threshold=int(candidate.similarity >= threshold),
    )


def compact_candidate_for_level_thresholds(
    candidate: Candidate,
    level_thresholds: Dict[str, float],
) -> CompactCandidate:
    threshold = level_thresholds[candidate.level]
    return CompactCandidate(
        candidate=candidate,
        above_threshold=int(candidate.similarity >= threshold),
        decision_score=candidate.decision_score,
    )


def better_compact_candidate(candidate: CompactCandidate, old: Optional[CompactCandidate]) -> bool:
    if old is None:
        return True
    if candidate.above_threshold != old.above_threshold:
        return candidate.above_threshold > old.above_threshold
    return candidate.decision_score > old.decision_score


def compact_candidate_score(candidate: Optional[CompactCandidate]) -> float:
    if candidate is None or not candidate.above_threshold:
        return 0.0
    return float(candidate.decision_score)


def build_compact_decision_docs(
    scoring_rows: Sequence[DocumentScoring],
    level_thresholds: Dict[str, float],
    args: argparse.Namespace,
) -> List[CompactDecisionDoc]:
    compact_docs: List[CompactDecisionDoc] = []
    for scoring in scoring_rows:
        best_by_polarity: Dict[str, CompactCandidate] = {}
        for raw_candidate in scoring.candidates:
            candidate = compact_candidate_for_level_thresholds(raw_candidate, level_thresholds)
            old_polarity = best_by_polarity.get(raw_candidate.query_polarity)
            if better_compact_candidate(candidate, old_polarity):
                best_by_polarity[raw_candidate.query_polarity] = candidate

        pos_candidate = best_by_polarity.get("POS")
        prob_candidate = best_by_polarity.get("PROB")
        neg_candidate = best_by_polarity.get("NEG")
        semantic_negation_allowed_flag, _semantic_negation_reason = semantic_negation_allowed(
            neg_candidate.candidate if neg_candidate is not None else None
        )
        compact_docs.append(
            CompactDecisionDoc(
                gold_state=scoring.gold_state,
                gold_mention_any=int(scoring.gold_state != "NONE"),
                gold_clinical_positive=int(scoring.gold_state in {"POS", "PROB"}),
                lexical_state=scoring.lexical_evidence.lexical_state,
                pos_candidate=pos_candidate,
                prob_candidate=prob_candidate,
                neg_candidate=neg_candidate,
                pos_rescue_allowed=semantic_rescue_allowed(
                    pos_candidate.candidate if pos_candidate is not None else None,
                    require_anchor_for_presence=args.require_anchor_for_presence,
                ),
                prob_rescue_allowed=semantic_rescue_allowed(
                    prob_candidate.candidate if prob_candidate is not None else None,
                    require_anchor_for_presence=args.require_anchor_for_presence,
                ),
                semantic_negation_allowed=semantic_negation_allowed_flag,
            )
        )
    return compact_docs


def predict_compact_state(
    doc: CompactDecisionDoc,
    pos_threshold: float,
    neg_threshold: float,
    margin: float,
    args: argparse.Namespace,
) -> str:
    pos_candidate = doc.pos_candidate
    prob_candidate = doc.prob_candidate
    neg_candidate = doc.neg_candidate

    best_pos_score = compact_candidate_score(pos_candidate)
    best_prob_score = compact_candidate_score(prob_candidate)
    best_neg_score = compact_candidate_score(neg_candidate)

    if best_pos_score >= best_prob_score:
        presence_candidate = pos_candidate
        presence_state = "POS"
        presence_threshold = pos_threshold
        best_presence_score = best_pos_score
    else:
        presence_candidate = prob_candidate
        presence_state = "PROB"
        presence_threshold = pos_threshold
        best_presence_score = best_prob_score

    if best_neg_score >= neg_threshold and best_neg_score > best_presence_score + margin:
        semantic_state = "NEG"
    elif best_presence_score >= presence_threshold and best_presence_score > best_neg_score + margin:
        if presence_candidate is not None and (
            presence_candidate.candidate.anchor_pass or not args.require_anchor_for_presence
        ):
            semantic_state = presence_state
        else:
            semantic_state = "NONE"
    else:
        semantic_state = "NONE"

    if args.decision_mode != DECISION_MODE_HYBRID:
        return semantic_state

    if doc.lexical_state in {"POS", "PROB"}:
        return doc.lexical_state
    if doc.lexical_state == "NEG":
        return "NEG"
    if semantic_state in {"POS", "PROB"}:
        rescue_allowed = doc.pos_rescue_allowed if semantic_state == "POS" else doc.prob_rescue_allowed
        return semantic_state if rescue_allowed else "NONE"
    if semantic_state == "NEG":
        return "NEG" if doc.semantic_negation_allowed else "NONE"
    return "NONE"


def binary_metrics_from_counts(tp: int, tn: int, fp: int, fn: int) -> Dict[str, float]:
    total = tp + tn + fp + fn
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    accuracy = (tp + tn) / total if total else 0.0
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


def summarize_compact_metrics(
    compact_docs: Sequence[CompactDecisionDoc],
    pos_threshold: float,
    neg_threshold: float,
    margin: float,
    args: argparse.Namespace,
) -> Dict[str, object]:
    mention_tp = mention_tn = mention_fp = mention_fn = 0
    clinical_tp = clinical_tn = clinical_fp = clinical_fn = 0
    correct_state = 0

    for doc in compact_docs:
        predicted_state = predict_compact_state(
            doc,
            pos_threshold=pos_threshold,
            neg_threshold=neg_threshold,
            margin=margin,
            args=args,
        )
        predicted_mention_any = int(predicted_state != "NONE")
        predicted_clinical_positive = int(predicted_state in {"POS", "PROB"})

        if doc.gold_mention_any == 1 and predicted_mention_any == 1:
            mention_tp += 1
        elif doc.gold_mention_any == 0 and predicted_mention_any == 0:
            mention_tn += 1
        elif doc.gold_mention_any == 0 and predicted_mention_any == 1:
            mention_fp += 1
        elif doc.gold_mention_any == 1 and predicted_mention_any == 0:
            mention_fn += 1

        if doc.gold_clinical_positive == 1 and predicted_clinical_positive == 1:
            clinical_tp += 1
        elif doc.gold_clinical_positive == 0 and predicted_clinical_positive == 0:
            clinical_tn += 1
        elif doc.gold_clinical_positive == 0 and predicted_clinical_positive == 1:
            clinical_fp += 1
        elif doc.gold_clinical_positive == 1 and predicted_clinical_positive == 0:
            clinical_fn += 1

        correct_state += int(predicted_state == doc.gold_state)

    mention_metrics = binary_metrics_from_counts(mention_tp, mention_tn, mention_fp, mention_fn)
    clinical_metrics = binary_metrics_from_counts(clinical_tp, clinical_tn, clinical_fp, clinical_fn)
    n_docs = len(compact_docs)
    return {
        "n_docs": n_docs,
        "mention_precision": mention_metrics["precision"],
        "mention_recall": mention_metrics["recall"],
        "mention_f1": mention_metrics["f1"],
        "mention_accuracy": mention_metrics["accuracy"],
        "clinical_precision": clinical_metrics["precision"],
        "clinical_recall": clinical_metrics["recall"],
        "clinical_f1": clinical_metrics["f1"],
        "clinical_accuracy": clinical_metrics["accuracy"],
        "state_accuracy": correct_state / n_docs if n_docs else 0.0,
    }


def recompute_prediction_from_scoring(
    scoring: DocumentScoring,
    level_thresholds: Dict[str, float],
    pos_threshold: float,
    neg_threshold: float,
    margin: float,
    args: argparse.Namespace,
) -> DocumentPrediction:
    best_by_polarity: Dict[str, Candidate] = {}
    best_any: Optional[Candidate] = None

    for raw_candidate in scoring.candidates:
        candidate = candidate_for_level_thresholds(raw_candidate, level_thresholds)
        old_polarity = best_by_polarity.get(candidate.query_polarity)
        if better_polarity_candidate(candidate, old_polarity):
            best_by_polarity[candidate.query_polarity] = candidate
        if best_any is None or candidate.decision_score > best_any.decision_score:
            best_any = candidate

    return select_prediction(
        method=scoring.method,
        doc_name=scoring.doc_name,
        fold=scoring.fold,
        group=scoring.group,
        best_by_polarity=best_by_polarity,
        best_any=best_any,
        lexical_evidence=scoring.lexical_evidence,
        gold_state=scoring.gold_state,
        pos_threshold=pos_threshold,
        prob_threshold=pos_threshold,
        neg_threshold=neg_threshold,
        pos_margin=margin,
        neg_margin=margin,
        require_anchor_for_presence=args.require_anchor_for_presence,
        decision_mode=args.decision_mode,
    )


def cv_selection_tuple(metrics: Dict[str, object], selection_metric: str) -> Tuple[float, float, float, float]:
    if selection_metric != CV_SELECTION_CLINICAL_F1:
        raise ValueError(f"Metrica de seleccion CV no soportada: {selection_metric}")
    return (
        safe_float(metrics.get("clinical_f1", 0.0)),
        safe_float(metrics.get("clinical_recall", 0.0)),
        safe_float(metrics.get("clinical_precision", 0.0)),
        safe_float(metrics.get("state_accuracy", 0.0)),
    )


def rolling_cv_split(test_fold: str) -> Tuple[str, str, List[str]]:
    test_int = safe_int(test_fold)
    if test_int is None:
        raise ValueError(f"Fold no numerico en rolling-10: {test_fold}")
    test_fold_norm = str(test_int)
    val_fold = str((test_int + 1) % 10)
    train_folds = [fold for fold in CV_FOLDS if fold not in {test_fold_norm, val_fold}]
    return test_fold_norm, val_fold, train_folds


def clinical_stratum(gold_state: str) -> str:
    return "CLIN_POS" if gold_state in {"POS", "PROB"} else gold_state


def stable_assignment_key(scoring: DocumentScoring, seed: int) -> str:
    raw = f"{seed}|{scoring.method}|{scoring.doc_name}|{scoring.original_fold}|{scoring.group}"
    return hashlib.md5(raw.encode("utf-8")).hexdigest()


def assignment_row(
    scoring: DocumentScoring,
    cv_fold: str,
    cv_mode: str,
    stratum_size: int,
) -> Dict[str, object]:
    stratum = clinical_stratum(scoring.gold_state)
    return {
        "method": scoring.method,
        "doc_name": scoring.doc_name,
        "original_fold": scoring.original_fold,
        "cv_fold": cv_fold,
        "gold_state": scoring.gold_state,
        "clinical_stratum": stratum,
        "group": scoring.group,
        "stratum_key": f"{stratum}|{scoring.group}",
        "stratum_size": stratum_size,
        "stratum_lt_n_splits": int(stratum_size < len(CV_FOLDS)),
        "cv_mode": cv_mode,
        "cv_fold_source": cv_fold_source(cv_mode),
    }


def build_cv_assignments_for_method(
    method_rows: Sequence[DocumentScoring],
    args: argparse.Namespace,
) -> Tuple[List[Tuple[DocumentScoring, Dict[str, object]]], List[Dict[str, object]]]:
    if args.cv_mode == CV_MODE_ROLLING_10:
        assigned: List[Tuple[DocumentScoring, Dict[str, object]]] = []
        rows: List[Dict[str, object]] = []
        for scoring in method_rows:
            fold_int = safe_int(scoring.original_fold)
            if fold_int is None or str(fold_int) not in set(CV_FOLDS):
                raise ValueError(
                    f"Fold original no valido para rolling-10: method={scoring.method} "
                    f"doc={scoring.doc_name} fold={scoring.original_fold}"
                )
            cv_fold = str(fold_int)
            cv_scoring = replace(scoring, fold=cv_fold)
            row = assignment_row(cv_scoring, cv_fold, args.cv_mode, stratum_size=0)
            row["stratum_size"] = ""
            row["stratum_lt_n_splits"] = ""
            assigned.append((cv_scoring, row))
            rows.append(row)
        return assigned, rows

    if args.cv_mode != CV_MODE_STRATIFIED_10:
        raise ValueError(f"Modo CV no soportado: {args.cv_mode}")

    strata: Dict[Tuple[str, str], List[DocumentScoring]] = {}
    for scoring in method_rows:
        key = (clinical_stratum(scoring.gold_state), scoring.group)
        strata.setdefault(key, []).append(scoring)

    fold_sizes = {fold: 0 for fold in CV_FOLDS}
    assigned: List[Tuple[DocumentScoring, Dict[str, object]]] = []
    rows: List[Dict[str, object]] = []

    def stratum_order(item: Tuple[Tuple[str, str], List[DocumentScoring]]) -> Tuple[int, int, str, str]:
        (stratum, group), items = item
        is_background = int(stratum == "NONE")
        return (is_background, len(items), stratum, group)

    for (_stratum, _group), items in sorted(strata.items(), key=stratum_order):
        ordered = sorted(items, key=lambda scoring: stable_assignment_key(scoring, args.cv_random_seed))
        start_idx = min(range(len(CV_FOLDS)), key=lambda idx: (fold_sizes[CV_FOLDS[idx]], idx))
        for offset, scoring in enumerate(ordered):
            if _stratum == "NONE":
                cv_fold = min(CV_FOLDS, key=lambda fold: (fold_sizes[fold], int(fold)))
            else:
                cv_fold = CV_FOLDS[(start_idx + offset) % len(CV_FOLDS)]
            fold_sizes[cv_fold] += 1
            cv_scoring = replace(scoring, fold=cv_fold)
            row = assignment_row(cv_scoring, cv_fold, args.cv_mode, stratum_size=len(items))
            assigned.append((cv_scoring, row))
            rows.append(row)

    assigned.sort(key=lambda item: (item[0].method, item[1]["cv_fold"], item[0].doc_name))
    rows.sort(key=lambda row: (str(row["method"]), str(row["cv_fold"]), str(row["doc_name"])))
    return assigned, rows


def threshold_fields(level_thresholds: Dict[str, float]) -> Dict[str, float]:
    return {
        f"{level}_threshold": level_thresholds[level]
        for level in DEFAULT_LEVEL_ORDER
    }


def tune_cv_thresholds_for_split(
    method: str,
    test_fold: str,
    val_fold: str,
    train_folds: Sequence[str],
    validation_scoring: Sequence[DocumentScoring],
    base_thresholds: Dict[str, float],
    args: argparse.Namespace,
) -> Tuple[Dict[str, object], Dict[str, float], float, float, float]:
    best_key: Optional[Tuple[float, float, float, float]] = None
    best_row: Optional[Dict[str, object]] = None
    best_level_thresholds: Optional[Dict[str, float]] = None
    best_pos_threshold = args.pos_threshold
    best_neg_threshold = args.neg_threshold
    best_margin = args.pos_margin

    for level_thresholds in iter_level_threshold_sets(args, base_thresholds):
        compact_docs = build_compact_decision_docs(
            validation_scoring,
            level_thresholds=level_thresholds,
            args=args,
        )
        for pos_threshold in POS_THRESHOLDS:
            for neg_threshold in NEG_THRESHOLDS:
                for margin in MARGINS:
                    metrics = summarize_compact_metrics(
                        compact_docs,
                        pos_threshold=pos_threshold,
                        neg_threshold=neg_threshold,
                        margin=margin,
                        args=args,
                    )
                    selection_key = cv_selection_tuple(metrics, args.cv_selection_metric)
                    if best_key is None or selection_key > best_key:
                        best_key = selection_key
                        best_level_thresholds = dict(level_thresholds)
                        best_pos_threshold = pos_threshold
                        best_neg_threshold = neg_threshold
                        best_margin = margin
                        best_row = {
                            "method": method,
                            "cv_split": test_fold,
                            "test_fold": test_fold,
                            "val_fold": val_fold,
                            "train_folds": ",".join(train_folds),
                            "selection_metric": args.cv_selection_metric,
                            "selection_score": selection_key[0],
                            **threshold_fields(level_thresholds),
                            "pos_threshold": pos_threshold,
                            "prob_threshold": pos_threshold,
                            "neg_threshold": neg_threshold,
                            "margin": margin,
                            "val_n_docs": metrics.get("n_docs", 0),
                            "val_clinical_precision": metrics.get("clinical_precision", 0.0),
                            "val_clinical_recall": metrics.get("clinical_recall", 0.0),
                            "val_clinical_f1": metrics.get("clinical_f1", 0.0),
                            "val_mention_precision": metrics.get("mention_precision", 0.0),
                            "val_mention_recall": metrics.get("mention_recall", 0.0),
                            "val_mention_f1": metrics.get("mention_f1", 0.0),
                            "val_state_accuracy": metrics.get("state_accuracy", 0.0),
                        }

    if best_row is None or best_level_thresholds is None:
        best_level_thresholds = dict(base_thresholds)
        best_row = {
            "method": method,
            "cv_split": test_fold,
            "test_fold": test_fold,
            "val_fold": val_fold,
            "train_folds": ",".join(train_folds),
            "selection_metric": args.cv_selection_metric,
            "selection_score": 0.0,
            **threshold_fields(best_level_thresholds),
            "pos_threshold": best_pos_threshold,
            "prob_threshold": best_pos_threshold,
            "neg_threshold": best_neg_threshold,
            "margin": best_margin,
            "val_n_docs": 0,
            "val_clinical_precision": 0.0,
            "val_clinical_recall": 0.0,
            "val_clinical_f1": 0.0,
            "val_mention_precision": 0.0,
            "val_mention_recall": 0.0,
            "val_mention_f1": 0.0,
            "val_state_accuracy": 0.0,
        }

    return best_row, best_level_thresholds, best_pos_threshold, best_neg_threshold, best_margin


def build_cv_outputs(
    scoring_rows: Sequence[DocumentScoring],
    base_thresholds: Dict[str, float],
    args: argparse.Namespace,
) -> Tuple[List[Dict[str, object]], List[Dict[str, object]], List[Dict[str, object]]]:
    scoring_by_method: Dict[str, List[DocumentScoring]] = {}
    for scoring in scoring_rows:
        scoring_by_method.setdefault(scoring.method, []).append(scoring)

    threshold_rows: List[Dict[str, object]] = []
    prediction_rows: List[Dict[str, object]] = []
    assignment_rows: List[Dict[str, object]] = []

    for method in sorted(
        scoring_by_method.keys(),
        key=lambda item: (args.methods.index(item) if item in args.methods else len(args.methods), item),
    ):
        method_rows = scoring_by_method[method]
        assigned_rows, method_assignment_rows = build_cv_assignments_for_method(method_rows, args)
        assignment_rows.extend(method_assignment_rows)
        print(
            f"[cv] method={method} mode={args.cv_mode} docs={len(method_rows)} splits=10",
            flush=True,
        )
        for test_fold in CV_FOLDS:
            test_fold_norm, val_fold, train_folds = rolling_cv_split(test_fold)
            validation_scoring = [row for row, _assignment in assigned_rows if row.fold == val_fold]
            test_scoring = [row for row, _assignment in assigned_rows if row.fold == test_fold_norm]
            print(
                (
                    f"[cv] method={method} split={test_fold_norm} "
                    f"test={test_fold_norm} val={val_fold} "
                    f"n_val={len(validation_scoring)} n_test={len(test_scoring)}"
                ),
                flush=True,
            )
            threshold_row, level_thresholds, pos_threshold, neg_threshold, margin = tune_cv_thresholds_for_split(
                method=method,
                test_fold=test_fold_norm,
                val_fold=val_fold,
                train_folds=train_folds,
                validation_scoring=validation_scoring,
                base_thresholds=base_thresholds,
                args=args,
            )
            threshold_row.update(
                {
                    "cv_mode": args.cv_mode,
                    "cv_fold_source": cv_fold_source(args.cv_mode),
                }
            )
            threshold_rows.append(threshold_row)

            for scoring in test_scoring:
                prediction = recompute_prediction_from_scoring(
                    scoring,
                    level_thresholds=level_thresholds,
                    pos_threshold=pos_threshold,
                    neg_threshold=neg_threshold,
                    margin=margin,
                    args=args,
                )
                row = asdict(prediction)
                row.update(
                    {
                        "cv_split": test_fold_norm,
                        "cv_test_fold": test_fold_norm,
                        "cv_val_fold": val_fold,
                        "cv_train_folds": ",".join(train_folds),
                        "original_fold": scoring.original_fold,
                        "cv_fold": test_fold_norm,
                        "clinical_stratum": clinical_stratum(scoring.gold_state),
                        "cv_mode": args.cv_mode,
                        "cv_fold_source": cv_fold_source(args.cv_mode),
                        **threshold_fields(level_thresholds),
                        "cv_pos_threshold": pos_threshold,
                        "cv_prob_threshold": pos_threshold,
                        "cv_neg_threshold": neg_threshold,
                        "cv_margin": margin,
                    }
                )
                prediction_rows.append(row)
            print(
                (
                    f"[cv] method={method} split={test_fold_norm} completado "
                    f"val_f1={safe_float(threshold_row.get('val_clinical_f1', 0.0)):.4f} "
                    f"test_docs={len(test_scoring)}"
                ),
                flush=True,
            )

    return threshold_rows, prediction_rows, assignment_rows


def summarize_cv_metrics_by_method(fold_metric_rows: Sequence[Dict[str, object]]) -> List[Dict[str, object]]:
    grouped: Dict[str, List[Dict[str, object]]] = {}
    for row in fold_metric_rows:
        grouped.setdefault(str(row["method"]), []).append(row)

    metric_cols = [
        "clinical_precision",
        "clinical_recall",
        "clinical_f1",
        "clinical_accuracy",
        "mention_precision",
        "mention_recall",
        "mention_f1",
        "mention_accuracy",
        "state_accuracy",
        "precision",
        "recall",
        "f1",
        "accuracy",
    ]
    rows: List[Dict[str, object]] = []
    for method, items in sorted(grouped.items(), key=lambda item: item[0]):
        row: Dict[str, object] = {
            "method": method,
            "n_folds": len(items),
            "n_docs": sum(int(item.get("n_docs", 0)) for item in items),
        }
        for col in metric_cols:
            values = [safe_float(item.get(col, 0.0)) for item in items]
            row[f"{col}_mean"] = statistics.mean(values) if values else 0.0
            row[f"{col}_std"] = statistics.stdev(values) if len(values) > 1 else 0.0
        rows.append(row)
    return rows


def export_cv_outputs(
    out_dir: Path,
    args: argparse.Namespace,
    scoring_rows: Sequence[DocumentScoring],
    base_thresholds: Dict[str, float],
) -> None:
    if args.cv_mode not in {CV_MODE_ROLLING_10, CV_MODE_STRATIFIED_10}:
        raise ValueError(f"Modo CV no soportado: {args.cv_mode}")

    print(f"Iniciando validacion cruzada {args.cv_mode}...", flush=True)
    threshold_rows, cv_prediction_rows, assignment_rows = build_cv_outputs(
        scoring_rows=scoring_rows,
        base_thresholds=base_thresholds,
        args=args,
    )
    print("Exportando salidas CV...", flush=True)
    write_csv(threshold_rows, out_dir / "semantic_cv_thresholds.csv")
    write_csv(cv_prediction_rows, out_dir / "semantic_cv_document_predictions.csv")
    write_csv(assignment_rows, out_dir / "semantic_cv_fold_assignments.csv")
    fold_metric_rows = summarize_metrics(cv_prediction_rows, ["method", "fold"]) if cv_prediction_rows else []
    write_csv(fold_metric_rows, out_dir / "semantic_cv_metrics_by_method_fold.csv")
    write_csv(
        summarize_cv_metrics_by_method(fold_metric_rows),
        out_dir / "semantic_cv_metrics_by_method.csv",
    )
    print(f"Validacion cruzada {args.cv_mode} finalizada.", flush=True)


def export_metadata(
    out_dir: Path,
    args: argparse.Namespace,
    queries: Sequence[SemanticQuery],
    thresholds: Dict[str, float],
    level_weights: Dict[str, float],
) -> None:
    print("Exportando configuracion de ejecucion...", flush=True)
    write_query_config(queries, out_dir)
    write_csv(build_run_config_rows(args, thresholds, level_weights), out_dir / "semantic_run_config.csv")


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------

def main() -> None:
    args = parse_args()
    root = Path(args.root)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    thresholds = {
        LEVEL_SENTENCE: args.sentence_threshold,
        LEVEL_PARAGRAPH: args.paragraph_threshold,
        LEVEL_DOCUMENT: args.document_threshold,
    }
    level_weights = dict(DEFAULT_LEVEL_WEIGHTS)
    queries = load_queries(Path(args.queries_file)) if args.queries_file else default_queries()

    model, resolved_device = load_sentence_transformer(args.model, args.device)
    print(f"Dispositivo Torch/SentenceTransformer: {resolved_device}", flush=True)
    query_embeddings = encode_texts(model, [query.query_text for query in queries], batch_size=args.batch_size)

    all_scoring: List[DocumentScoring] = []
    for method in args.methods:
        scoring_rows = analyze_method(
            root=root,
            method=method,
            model=model,
            queries=queries,
            query_embeddings=query_embeddings,
            thresholds=thresholds,
            level_weights=level_weights,
            args=args,
        )
        all_scoring.extend(scoring_rows)

    export_metadata(
        out_dir=out_dir,
        args=args,
        queries=queries,
        thresholds=thresholds,
        level_weights=level_weights,
    )
    export_cv_outputs(
        out_dir=out_dir,
        args=args,
        scoring_rows=all_scoring,
        base_thresholds=thresholds,
    )

    print("Busqueda semantica de recidiva finalizada correctamente.")
    print(f"Directorio de salida: {out_dir}")
    print(f"Modelo: {args.model}")
    print(f"Dispositivo: {resolved_device}")
    print(f"Metodos analizados: {', '.join(args.methods)}")
    print("Archivos generados:")
    print(" - semantic_queries.csv")
    print(" - semantic_run_config.csv")
    print(" - semantic_cv_thresholds.csv")
    print(" - semantic_cv_document_predictions.csv")
    print(" - semantic_cv_fold_assignments.csv")
    print(" - semantic_cv_metrics_by_method_fold.csv")
    print(" - semantic_cv_metrics_by_method.csv")


if __name__ == "__main__":
    main()
