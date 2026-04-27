#!/usr/bin/env python3
"""Busqueda semantica para deteccion de recidiva local.

Implementa la fase 3 de la metodologia:
- fragmentacion por frase, parrafo/campo y documento;
- queries clinicas de presencia, negacion y sospecha;
- embeddings con Sentence Transformers;
- similitud coseno y decision por umbrales especificos de nivel;
- exportacion de evidencias, predicciones y metricas comparables con regex.
"""

from __future__ import annotations

import argparse
import csv
import heapq
import math
import re
import unicodedata
from dataclasses import asdict, dataclass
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


@dataclass
class DocumentPrediction:
    method: str
    doc_name: str
    fold: str
    group: str
    predicted_state: str
    predicted_rec_any: int
    mention_probability: float
    presence_probability: float
    best_similarity: float
    best_level: str
    best_query_id: str
    best_query_polarity: str
    best_query_text: str
    evidence_text: str
    evidence_start: int
    evidence_end: int
    decision_reason: str
    gold_state: str
    gold_rec_any: int
    correct_state: int
    correct_rec_any: int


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
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument(
        "--queries-file",
        default=None,
        help="CSV opcional con columnas query_id,polarity,query_text,weight.",
    )
    parser.add_argument("--device", default=None, help="Dispositivo para SentenceTransformer, p. ej. cpu, mps o cuda.")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size de embeddings.")
    parser.add_argument("--doc-batch-size", type=int, default=128, help="Documentos procesados por bloque.")
    parser.add_argument("--top-k", type=int, default=3, help="Evidencias exportadas por documento y nivel.")
    parser.add_argument("--max-sentence-words", type=int, default=80)
    parser.add_argument("--max-paragraph-words", type=int, default=220)
    parser.add_argument("--paragraph-stride-words", type=int, default=80)
    parser.add_argument("--max-document-words", type=int, default=450)
    parser.add_argument("--sentence-threshold", type=float, default=DEFAULT_LEVEL_THRESHOLDS[LEVEL_SENTENCE])
    parser.add_argument("--paragraph-threshold", type=float, default=DEFAULT_LEVEL_THRESHOLDS[LEVEL_PARAGRAPH])
    parser.add_argument("--document-threshold", type=float, default=DEFAULT_LEVEL_THRESHOLDS[LEVEL_DOCUMENT])
    parser.add_argument(
        "--positive-margin",
        type=float,
        default=0.02,
        help="Margen para priorizar POS/PROB sobre NEG cuando las similitudes son casi iguales.",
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


def clean_chunk_text(text: str) -> str:
    return normalize_spaces(text)


def sort_fold_values(values: Iterable[str]) -> List[str]:
    def fold_key(value: str) -> Tuple[int, object]:
        stripped = str(value).strip()
        if stripped.isdigit():
            return (0, int(stripped))
        return (1, stripped)

    return sorted(set(values), key=fold_key)


# -----------------------------------------------------------------------------
# Queries
# -----------------------------------------------------------------------------

def default_queries() -> List[SemanticQuery]:
    return [
        SemanticQuery("pos_recidiva_local", "POS", "recidiva local confirmada del tumor"),
        SemanticQuery("pos_recaida_local", "POS", "recaida local o locorregional de la enfermedad"),
        SemanticQuery("pos_recidiva_cutanea", "POS", "recidiva cutanea subcutanea o en cicatriz quirurgica"),
        SemanticQuery("pos_recidiva_lecho", "POS", "recurrencia tumoral en lecho quirurgico o anastomosis"),
        SemanticQuery("pos_biopsia_recidiva", "POS", "biopsia compatible con recidiva tumoral local"),
        SemanticQuery("prob_sospecha_recidiva", "PROB", "sospecha de posible recidiva local"),
        SemanticQuery("prob_descartar_recidiva", "PROB", "lesion a descartar recidiva locorregional"),
        SemanticQuery("prob_progresion_local", "PROB", "probable progresion local de la enfermedad"),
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
) -> List[Chunk]:
    chunks: List[Chunk] = []
    chunks.extend(split_sentences(text, max_sentence_words))
    chunks.extend(split_paragraphs(text, max_paragraph_words, paragraph_stride_words))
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


def score_to_probability(similarity: float, threshold: float) -> float:
    if threshold <= 0:
        return max(0.0, min(1.0, similarity))
    if similarity >= threshold:
        denom = max(1e-9, 1.0 - threshold)
        value = 0.5 + 0.5 * ((similarity - threshold) / denom)
    else:
        value = 0.5 * max(0.0, similarity) / threshold
    return round(max(0.0, min(1.0, value)), 6)


def compute_binary_metrics(rows: Sequence[Dict[str, object]]) -> Dict[str, float]:
    tp = tn = fp = fn = 0
    for row in rows:
        y_true = int(row["gold_rec_any"])
        y_pred = int(row["predicted_rec_any"])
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
        metrics = compute_binary_metrics(subset)
        state_accuracy = (
            sum(int(row["correct_state"]) for row in subset) / len(subset)
            if subset
            else 0.0
        )
        summary.update(
            {
                "n_docs": len(subset),
                "gold_positive_docs": sum(int(row["gold_rec_any"]) for row in subset),
                "pred_positive_docs": sum(int(row["predicted_rec_any"]) for row in subset),
                "precision": metrics["precision"],
                "recall": metrics["recall"],
                "f1": metrics["f1"],
                "accuracy": metrics["accuracy"],
                "tp": metrics["tp"],
                "tn": metrics["tn"],
                "fp": metrics["fp"],
                "fn": metrics["fn"],
                "state_accuracy": state_accuracy,
            }
        )
        summary_rows.append(summary)
    return summary_rows


# -----------------------------------------------------------------------------
# Modelo y recuperacion
# -----------------------------------------------------------------------------

def load_sentence_transformer(model_name: str, device: Optional[str]):
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise SystemExit(
            "No se pudo importar sentence_transformers. Instala las dependencias, por ejemplo:\n"
            "  .venv/bin/python -m pip install sentence-transformers torch\n"
            "y vuelve a ejecutar este script con .venv/bin/python."
        ) from exc

    if device:
        return SentenceTransformer(model_name, device=device)
    return SentenceTransformer(model_name)


def encode_texts(model, texts: Sequence[str], batch_size: int):
    return model.encode(
        list(texts),
        batch_size=batch_size,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )


def push_candidate(
    heaps: Dict[Tuple[int, str], List[Tuple[float, int, Candidate]]],
    key: Tuple[int, str],
    candidate: Candidate,
    top_k: int,
    counter: int,
) -> int:
    heap = heaps.setdefault(key, [])
    item = (candidate.similarity, counter, candidate)
    if len(heap) < top_k:
        heapq.heappush(heap, item)
    elif item[0] > heap[0][0]:
        heapq.heapreplace(heap, item)
    return counter + 1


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
    gold_state: str,
    gold_rec_any: int,
    positive_margin: float,
) -> DocumentPrediction:
    eligible = {
        polarity: candidate
        for polarity, candidate in best_by_polarity.items()
        if candidate.above_threshold
    }

    if eligible:
        pos_candidate = eligible.get("POS")
        prob_candidate = eligible.get("PROB")
        neg_candidate = eligible.get("NEG")
        presence_candidate = max(
            [item for item in [pos_candidate, prob_candidate] if item is not None],
            key=lambda item: item.decision_score,
            default=None,
        )
        if presence_candidate is not None and (
            neg_candidate is None
            or presence_candidate.decision_score + positive_margin >= neg_candidate.decision_score
        ):
            best = presence_candidate
            predicted_state = best.query_polarity
            reason = "semantic_presence_above_threshold"
        else:
            best = max(eligible.values(), key=lambda item: item.decision_score)
            predicted_state = best.query_polarity
            reason = "semantic_negation_above_threshold" if predicted_state == "NEG" else "semantic_above_threshold"
    else:
        best = best_any
        predicted_state = "NONE"
        reason = "no_similarity_above_level_threshold"

    predicted_rec_any = 1 if predicted_state != "NONE" else 0

    if best is None:
        mention_probability = 0.0
        presence_probability = 0.0
        best_similarity = 0.0
        best_level = ""
        best_query_id = ""
        best_query_polarity = ""
        best_query_text = ""
        evidence_text = ""
        evidence_start = -1
        evidence_end = -1
    else:
        mention_probability = score_to_probability(best.similarity, best.level_threshold)
        presence_candidates = [
            candidate
            for polarity, candidate in best_by_polarity.items()
            if polarity in {"POS", "PROB"}
        ]
        presence_best = max(presence_candidates, key=lambda item: item.decision_score, default=None)
        presence_probability = (
            score_to_probability(presence_best.similarity, presence_best.level_threshold)
            if presence_best is not None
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

    return DocumentPrediction(
        method=method,
        doc_name=doc_name,
        fold=fold,
        group=group,
        predicted_state=predicted_state,
        predicted_rec_any=predicted_rec_any,
        mention_probability=mention_probability,
        presence_probability=presence_probability,
        best_similarity=best_similarity,
        best_level=best_level,
        best_query_id=best_query_id,
        best_query_polarity=best_query_polarity,
        best_query_text=best_query_text,
        evidence_text=evidence_text,
        evidence_start=evidence_start,
        evidence_end=evidence_end,
        decision_reason=reason,
        gold_state=gold_state,
        gold_rec_any=gold_rec_any,
        correct_state=int(predicted_state == gold_state),
        correct_rec_any=int(predicted_rec_any == gold_rec_any),
    )


def process_document_batch(
    docs: Sequence[Dict[str, object]],
    queries: Sequence[SemanticQuery],
    query_embeddings,
    model,
    thresholds: Dict[str, float],
    level_weights: Dict[str, float],
    top_k: int,
    batch_size: int,
    positive_margin: float,
) -> Tuple[List[Candidate], List[DocumentPrediction]]:
    import numpy as np

    flat_chunks: List[Tuple[int, Chunk]] = []
    texts: List[str] = []
    for doc_idx, doc in enumerate(docs):
        for chunk in doc["chunks"]:  # type: ignore[index]
            flat_chunks.append((doc_idx, chunk))
            texts.append(chunk.text)

    heaps: Dict[Tuple[int, str], List[Tuple[float, int, Candidate]]] = {}
    best_by_doc_polarity: Dict[Tuple[int, str], Candidate] = {}
    best_by_doc: Dict[int, Candidate] = {}
    counter = 0

    if texts:
        chunk_embeddings = encode_texts(model, texts, batch_size=batch_size)
        similarities = np.matmul(chunk_embeddings, query_embeddings.T)

        for chunk_idx, (doc_idx, chunk) in enumerate(flat_chunks):
            doc = docs[doc_idx]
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
                )
                counter = push_candidate(
                    heaps,
                    (doc_idx, chunk.level),
                    candidate,
                    top_k=top_k,
                    counter=counter,
                )

                polarity_key = (doc_idx, query.polarity)
                old_polarity = best_by_doc_polarity.get(polarity_key)
                if better_polarity_candidate(candidate, old_polarity):
                    best_by_doc_polarity[polarity_key] = candidate

                old_doc = best_by_doc.get(doc_idx)
                if old_doc is None or candidate.decision_score > old_doc.decision_score:
                    best_by_doc[doc_idx] = candidate

    match_rows: List[Candidate] = []
    for key in sorted(heaps.keys(), key=lambda item: (item[0], item[1])):
        items = sorted(heaps[key], key=lambda item: item[0], reverse=True)
        for rank, (_, _, candidate) in enumerate(items, start=1):
            candidate.rank_in_level = rank
            match_rows.append(candidate)

    prediction_rows: List[DocumentPrediction] = []
    for doc_idx, doc in enumerate(docs):
        best_by_polarity = {
            polarity: candidate
            for (candidate_doc_idx, polarity), candidate in best_by_doc_polarity.items()
            if candidate_doc_idx == doc_idx
        }
        prediction_rows.append(
            select_prediction(
                method=str(doc["method"]),
                doc_name=str(doc["doc_name"]),
                fold=str(doc["fold"]),
                group=str(doc["group"]),
                best_by_polarity=best_by_polarity,
                best_any=best_by_doc.get(doc_idx),
                gold_state=str(doc["gold_state"]),
                gold_rec_any=int(doc["gold_rec_any"]),
                positive_margin=positive_margin,
            )
        )

    return match_rows, prediction_rows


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
        chunks = build_chunks(
            text,
            max_sentence_words=args.max_sentence_words,
            max_paragraph_words=args.max_paragraph_words,
            paragraph_stride_words=args.paragraph_stride_words,
            max_document_words=args.max_document_words,
        )
        gold_state = derive_gold_state(row, rec_cols)
        gold_rec_any = int(any(safe_float(row.get(col, 0.0)) > 0.0 for col in rec_cols))
        docs.append(
            {
                "method": method,
                "doc_name": doc_name,
                "fold": fold,
                "group": group,
                "chunks": chunks,
                "gold_state": gold_state,
                "gold_rec_any": gold_rec_any,
            }
        )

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
) -> Tuple[List[Candidate], List[DocumentPrediction]]:
    method_dir = root / method
    index_path = root / f"indice_recidiva_{method}.csv"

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
    all_matches: List[Candidate] = []
    all_predictions: List[DocumentPrediction] = []

    total_batches = math.ceil(len(docs) / max(1, args.doc_batch_size))
    for batch_idx, doc_batch in enumerate(iter_batches(docs, max(1, args.doc_batch_size)), start=1):
        matches, predictions = process_document_batch(
            docs=doc_batch,
            queries=queries,
            query_embeddings=query_embeddings,
            model=model,
            thresholds=thresholds,
            level_weights=level_weights,
            top_k=args.top_k,
            batch_size=args.batch_size,
            positive_margin=args.positive_margin,
        )
        all_matches.extend(matches)
        all_predictions.extend(predictions)
        print(f"[{method}] batch {batch_idx}/{total_batches}: {len(predictions)} documentos")

    return all_matches, all_predictions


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


def build_run_config_rows(args: argparse.Namespace, thresholds: Dict[str, float], level_weights: Dict[str, float]) -> List[Dict[str, object]]:
    rows = [
        {"key": "model", "value": args.model},
        {"key": "queries_file", "value": args.queries_file or "default_queries"},
        {"key": "methods", "value": ",".join(args.methods)},
        {"key": "top_k", "value": args.top_k},
        {"key": "batch_size", "value": args.batch_size},
        {"key": "doc_batch_size", "value": args.doc_batch_size},
        {"key": "max_sentence_words", "value": args.max_sentence_words},
        {"key": "max_paragraph_words", "value": args.max_paragraph_words},
        {"key": "paragraph_stride_words", "value": args.paragraph_stride_words},
        {"key": "max_document_words", "value": args.max_document_words},
        {"key": "positive_margin", "value": args.positive_margin},
    ]
    for level in DEFAULT_LEVEL_ORDER:
        rows.append({"key": f"threshold_{level}", "value": thresholds[level]})
        rows.append({"key": f"level_weight_{level}", "value": level_weights[level]})
    return rows


def export_outputs(
    out_dir: Path,
    args: argparse.Namespace,
    queries: Sequence[SemanticQuery],
    thresholds: Dict[str, float],
    level_weights: Dict[str, float],
    matches: Sequence[Candidate],
    predictions: Sequence[DocumentPrediction],
) -> None:
    match_rows = [asdict(item) for item in matches]
    prediction_rows = [asdict(item) for item in predictions]

    write_csv(match_rows, out_dir / "semantic_matches.csv")
    write_csv(prediction_rows, out_dir / "semantic_document_predictions.csv")
    write_csv(summarize_metrics(prediction_rows, ["method"]), out_dir / "semantic_metrics_by_method.csv")
    write_csv(
        summarize_metrics(prediction_rows, ["method", "fold"]),
        out_dir / "semantic_metrics_by_method_fold.csv",
    )
    write_csv(
        summarize_metrics(prediction_rows, ["method", "group"]),
        out_dir / "semantic_metrics_by_group.csv",
    )

    error_rows: List[Dict[str, object]] = []
    for row in prediction_rows:
        if int(row["correct_rec_any"]) == 1 and int(row["correct_state"]) == 1:
            continue
        error_type = (
            "FP_binary"
            if int(row["gold_rec_any"]) == 0 and int(row["predicted_rec_any"]) == 1
            else "FN_binary"
            if int(row["gold_rec_any"]) == 1 and int(row["predicted_rec_any"]) == 0
            else "State_mismatch"
        )
        enriched = dict(row)
        enriched["error_type"] = error_type
        error_rows.append(enriched)
    write_csv(error_rows, out_dir / "semantic_error_analysis.csv")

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

    model = load_sentence_transformer(args.model, args.device)
    query_embeddings = encode_texts(model, [query.query_text for query in queries], batch_size=args.batch_size)

    all_matches: List[Candidate] = []
    all_predictions: List[DocumentPrediction] = []
    for method in args.methods:
        matches, predictions = analyze_method(
            root=root,
            method=method,
            model=model,
            queries=queries,
            query_embeddings=query_embeddings,
            thresholds=thresholds,
            level_weights=level_weights,
            args=args,
        )
        all_matches.extend(matches)
        all_predictions.extend(predictions)

    export_outputs(
        out_dir=out_dir,
        args=args,
        queries=queries,
        thresholds=thresholds,
        level_weights=level_weights,
        matches=all_matches,
        predictions=all_predictions,
    )

    print("Busqueda semantica de recidiva finalizada correctamente.")
    print(f"Directorio de salida: {out_dir}")
    print(f"Modelo: {args.model}")
    print(f"Metodos analizados: {', '.join(args.methods)}")
    print("Archivos generados:")
    print(" - semantic_matches.csv")
    print(" - semantic_document_predictions.csv")
    print(" - semantic_metrics_by_method.csv")
    print(" - semantic_metrics_by_method_fold.csv")
    print(" - semantic_metrics_by_group.csv")
    print(" - semantic_error_analysis.csv")
    print(" - semantic_queries.csv")
    print(" - semantic_run_config.csv")


if __name__ == "__main__":
    main()
