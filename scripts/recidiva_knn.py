#!/usr/bin/env python3
"""Utilidades comunes para KNN semantico de recidiva local."""

from __future__ import annotations

import csv
import hashlib
import math
import re
import statistics
import unicodedata
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple


DEFAULT_METHODS = ["block", "field", "heuristic", "line"]
DEFAULT_ROOT = "task/recidiva"
DEFAULT_MODEL = "sentence-transformers/paraphrase-multilingual-mpnet-base-v2"

CV_FOLDS = [str(i) for i in range(10)]
CV_MODE_ROLLING_10 = "rolling-10"
CV_MODE_STRATIFIED_10 = "stratified-10"

STATE_ORDER = ["POS", "PROB", "NEG", "NONE"]
CLINICAL_STATES = {"POS", "PROB"}
KNN_K_VALUES = [3, 5, 7]
KNN_MIN_SIMILARITIES = [0.60, 0.65, 0.70, 0.75]
KNN_POSITIVE_MARGINS = [0.05, 0.10, 0.15]
KNN_MIN_POSITIVE_NEIGHBORS = [1, 2]
KNN_MIN_DOC_POSITIVE_CHUNKS = [1]
SELECTION_CLINICAL_F1 = "clinical_f1"
SELECTION_CLINICAL_FBETA = "clinical_fbeta"
SELECTION_PRECISION_CONSTRAINED_FBETA = "precision_constrained_fbeta"
DEFAULT_SELECTION_METRIC = SELECTION_PRECISION_CONSTRAINED_FBETA
DEFAULT_FBETA_BETA = 0.5
DEFAULT_MIN_CLINICAL_PRECISION = 0.20

HARD_NEGATIVE_TERMS = [
    "recid",
    "recaid",
    "progres",
    "captaci",
    "hipercapt",
    "lesion",
    "nodul",
    "masa",
    "adenopat",
    "metastas",
    "sospech",
    "compatible",
]

SENTENCE_SPAN_RE = re.compile(r"[^.!?\n]+(?:[.!?]+|$)|[^\n]+", flags=re.UNICODE)
WORD_SPAN_RE = re.compile(r"\S+", flags=re.UNICODE)
ANN_LABEL_TO_STATE = {
    "RECIDIVA-LOCAL": "POS",
    "RECIDIVA-LOCAL-POS": "POS",
    "RECIDIVA-LOCAL-PROB": "PROB",
    "RECIDIVA-LOCAL-NEG": "NEG",
}


@dataclass
class Chunk:
    chunk_id: int
    start: int
    end: int
    text: str
    n_words: int


@dataclass
class DocRecord:
    method: str
    doc_name: str
    fold: str
    original_fold: str
    group: str
    text: str
    gold_state: str
    chunks: List[Chunk]
    regex_state: str = "NONE"
    regex_evidence_text: str = ""
    regex_reason: str = ""


@dataclass(frozen=True)
class KnnExample:
    method: str
    doc_name: str
    fold: str
    state: str
    text: str
    start: int
    end: int
    source: str


@dataclass
class PreparedBank:
    examples: List[KnnExample]
    embeddings: object


@dataclass
class ChunkPrediction:
    predicted_state: str
    score: float
    evidence_text: str
    evidence_start: int
    evidence_end: int
    neighbor_doc_name: str
    neighbor_state: str
    neighbor_similarity: float
    n_neighbors_used: int
    votes: Dict[str, float]
    raw_predicted_state: str = "NONE"
    positive_vote: float = 0.0
    nonclinical_vote: float = 0.0
    margin: float = 0.0
    positive_neighbors: int = 0
    passed_constraints: bool = True


@dataclass(frozen=True)
class KnnDecisionConfig:
    k: int
    min_similarity: float
    positive_margin: float
    min_positive_neighbors: int
    min_doc_positive_chunks: int


def read_csv(path: Path) -> Tuple[List[str], List[Dict[str, str]]]:
    with open(path, "r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)
        fieldnames = list(reader.fieldnames or [])
    return fieldnames, rows


def write_csv(rows: Sequence[Dict[str, object]], output_path: Path, fieldnames: Optional[Sequence[str]] = None) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        discovered: List[str] = []
        seen = set()
        for row in rows:
            for key in row:
                if key not in seen:
                    seen.add(key)
                    discovered.append(key)
        fieldnames = discovered
    with open(output_path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fieldnames))
        writer.writeheader()
        for row in rows:
            writer.writerow({key: format_value(row.get(key, "")) for key in fieldnames})


def format_value(value: object) -> object:
    if isinstance(value, float):
        return round(value, 6)
    return value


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


def clean_text(text: str) -> str:
    return normalize_spaces(text)


def split_sentences_with_spans(text: str) -> List[Tuple[int, int, str]]:
    spans: List[Tuple[int, int, str]] = []
    for match in SENTENCE_SPAN_RE.finditer(text):
        sentence = clean_text(match.group(0))
        if sentence:
            spans.append((match.start(), match.end(), sentence))
    if not spans and text.strip():
        spans.append((0, len(text), clean_text(text)))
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


def word_spans(text: str) -> List[Tuple[int, int]]:
    return [match.span() for match in WORD_SPAN_RE.finditer(text)]


def chunk_long_span(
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
        cleaned = clean_text(fragment)
        return [Chunk(first_chunk_id, start, end, cleaned, len(spans))] if cleaned else []

    chunks: List[Chunk] = []
    step = max(1, max_words - stride_words)
    chunk_id = first_chunk_id
    for word_start_idx in range(0, len(spans), step):
        word_end_idx = min(len(spans), word_start_idx + max_words)
        local_start = spans[word_start_idx][0]
        local_end = spans[word_end_idx - 1][1]
        abs_start = start + local_start
        abs_end = start + local_end
        cleaned = clean_text(text[abs_start:abs_end])
        if cleaned:
            chunks.append(Chunk(chunk_id, abs_start, abs_end, cleaned, word_end_idx - word_start_idx))
            chunk_id += 1
        if word_end_idx >= len(spans):
            break
    return chunks


def split_sentence_chunks(text: str, max_words: int) -> List[Chunk]:
    chunks: List[Chunk] = []
    chunk_id = 1
    for start, end, sentence in split_sentences_with_spans(text):
        if not sentence:
            continue
        parts = chunk_long_span(
            text,
            start,
            end,
            max_words=max_words,
            stride_words=max(1, max_words // 3),
            first_chunk_id=chunk_id,
        )
        chunks.extend(parts)
        chunk_id += len(parts)
    return chunks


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


def load_documents_for_method(
    root: Path,
    method: str,
    index_suffix: str,
    max_sentence_words: int,
    limit_docs: Optional[int] = None,
) -> List[DocRecord]:
    method_dir = root / method
    index_path = root / f"indice_recidiva_{method}{index_suffix}.csv"
    if not method_dir.is_dir():
        raise FileNotFoundError(f"No existe el directorio del metodo: {method_dir}")
    if not index_path.exists():
        raise FileNotFoundError(f"No existe el indice del metodo: {index_path}")

    fieldnames, rows = read_csv(index_path)
    required = {"nombre", "grupo", "test_fold", "seq"}
    missing = sorted(required - set(fieldnames))
    if missing:
        raise ValueError(f"Al metodo '{method}' le faltan columnas requeridas: {missing}")
    rec_cols = sorted([col for col in fieldnames if col.startswith("RECIDIVA-LOCAL")])
    if not rec_cols:
        raise ValueError(f"El metodo '{method}' no tiene columnas RECIDIVA-LOCAL* en el indice.")

    docs: List[DocRecord] = []
    for row in rows:
        doc_name = str(row["nombre"]).strip()
        fold_raw = str(row["test_fold"]).strip()
        fold_int = safe_int(fold_raw)
        fold = fold_raw if fold_int is None else str(fold_int)
        text_path = method_dir / f"{doc_name}.txt"
        text = read_text(text_path) if text_path.exists() else ""
        docs.append(
            DocRecord(
                method=method,
                doc_name=doc_name,
                fold=fold,
                original_fold=fold,
                group=str(row["grupo"]).strip(),
                text=text,
                gold_state=derive_gold_state(row, rec_cols),
                chunks=split_sentence_chunks(text, max_words=max_sentence_words),
            )
        )
        if limit_docs is not None and len(docs) >= limit_docs:
            break
    return docs


def load_all_documents(
    root: Path,
    methods: Sequence[str],
    index_suffix: str,
    max_sentence_words: int,
    limit_docs: Optional[int],
) -> List[DocRecord]:
    docs: List[DocRecord] = []
    for method in methods:
        docs.extend(load_documents_for_method(root, method, index_suffix, max_sentence_words, limit_docs))
    return docs


def parse_ann_spans(path: Path) -> List[Tuple[str, int, int]]:
    if not path.exists():
        return []
    spans: List[Tuple[str, int, int]] = []
    with open(path, "r", encoding="utf-8", errors="ignore") as handle:
        for line in handle:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 2 or not parts[0].startswith("T"):
                continue
            fields = parts[1].split()
            if not fields:
                continue
            label = fields[0]
            if label not in ANN_LABEL_TO_STATE:
                continue
            numbers = [int(value) for value in re.findall(r"\d+", " ".join(fields[1:]))]
            if len(numbers) < 2:
                continue
            starts = numbers[0::2]
            ends = numbers[1::2]
            spans.append((ANN_LABEL_TO_STATE[label], min(starts), max(ends)))
    return spans


def annotation_examples(doc: DocRecord, root: Path) -> List[KnnExample]:
    ann_path = root / doc.method / f"{doc.doc_name}.ann"
    sentence_spans = split_sentences_with_spans(doc.text)
    examples: List[KnnExample] = []
    seen = set()
    for state, start, end in parse_ann_spans(ann_path):
        sent_start, sent_end, sentence = find_sentence_for_span(sentence_spans, start, end)
        if not sentence:
            continue
        key = (doc.doc_name, state, sent_start, sent_end, sentence)
        if key in seen:
            continue
        seen.add(key)
        examples.append(
            KnnExample(
                method=doc.method,
                doc_name=doc.doc_name,
                fold=doc.fold,
                state=state,
                text=sentence,
                start=sent_start,
                end=sent_end,
                source="ann_sentence",
            )
        )
    return examples


def stable_key(*parts: object) -> str:
    raw = "|".join(str(part) for part in parts)
    return hashlib.md5(raw.encode("utf-8")).hexdigest()


def normalized_for_matching(text: str) -> str:
    return strip_accents(text).lower()


def is_hard_negative_chunk(chunk: Chunk) -> bool:
    normalized = normalized_for_matching(chunk.text)
    return any(term in normalized for term in HARD_NEGATIVE_TERMS)


def build_knn_examples(
    docs: Sequence[DocRecord],
    root: Path,
    train_folds: Sequence[str],
    none_ratio: int,
    max_none_per_doc: int,
    hard_negative_ratio: int,
    max_hard_negative_per_doc: int,
    seed: int,
) -> List[KnnExample]:
    train_fold_set = set(train_folds)
    train_docs = [doc for doc in docs if doc.fold in train_fold_set]
    ann_examples: List[KnnExample] = []
    for doc in train_docs:
        ann_examples.extend(annotation_examples(doc, root))

    none_candidates: List[KnnExample] = []
    for doc in train_docs:
        if doc.gold_state != "NONE":
            continue
        ordered_chunks = sorted(
            doc.chunks,
            key=lambda chunk: stable_key(seed, doc.method, doc.doc_name, chunk.chunk_id, chunk.text),
        )
        for chunk in ordered_chunks[:max(0, max_none_per_doc)]:
            none_candidates.append(
                KnnExample(
                    method=doc.method,
                    doc_name=doc.doc_name,
                    fold=doc.fold,
                    state="NONE",
                    text=chunk.text,
                    start=chunk.start,
                    end=chunk.end,
                    source="none_chunk",
                )
            )

    target_none = min(len(none_candidates), max(1, len(ann_examples) * max(0, none_ratio)))
    none_examples = sorted(
        none_candidates,
        key=lambda example: stable_key(seed, example.method, example.doc_name, example.start, example.text),
    )[:target_none]

    existing_none_keys = {(example.doc_name, example.start, example.end, example.text) for example in none_examples}
    hard_negative_candidates: List[KnnExample] = []
    for doc in train_docs:
        if doc.gold_state != "NONE":
            continue
        ordered_chunks = sorted(
            [chunk for chunk in doc.chunks if is_hard_negative_chunk(chunk)],
            key=lambda chunk: stable_key(seed, "hard", doc.method, doc.doc_name, chunk.chunk_id, chunk.text),
        )
        for chunk in ordered_chunks[:max(0, max_hard_negative_per_doc)]:
            key = (doc.doc_name, chunk.start, chunk.end, chunk.text)
            if key in existing_none_keys:
                continue
            hard_negative_candidates.append(
                KnnExample(
                    method=doc.method,
                    doc_name=doc.doc_name,
                    fold=doc.fold,
                    state="NONE",
                    text=chunk.text,
                    start=chunk.start,
                    end=chunk.end,
                    source="hard_none_chunk",
                )
            )

    target_hard_none = min(
        len(hard_negative_candidates),
        max(0, len(ann_examples) * max(0, hard_negative_ratio)),
    )
    hard_negative_examples = sorted(
        hard_negative_candidates,
        key=lambda example: stable_key(seed, "hard", example.method, example.doc_name, example.start, example.text),
    )[:target_hard_none]
    return ann_examples + none_examples + hard_negative_examples


def resolve_torch_device(requested_device: str) -> str:
    if requested_device != "auto":
        return requested_device
    try:
        import torch
    except ImportError:
        return "cpu"
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_sentence_model(model_name: str, device: str):
    import warnings

    warnings.filterwarnings(
        "ignore",
        message=r"urllib3 v2 only supports OpenSSL.*",
        category=Warning,
    )
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise RuntimeError(
            "Falta sentence-transformers. Instala las dependencias y vuelve a ejecutar el script."
        ) from exc
    resolved_device = resolve_torch_device(device)
    return SentenceTransformer(model_name, device=resolved_device), resolved_device


class EmbeddingCache:
    def __init__(self, model, batch_size: int):
        self.model = model
        self.batch_size = batch_size
        self._cache: Dict[str, object] = {}

    def encode(self, texts: Sequence[str]):
        import numpy as np

        normalized = [clean_text(text) for text in texts]
        missing = [text for text in dict.fromkeys(normalized) if text not in self._cache]
        if missing:
            if len(missing) >= self.batch_size:
                print(f"[embeddings] codificando textos nuevos={len(missing)}", flush=True)
            embeddings = self.model.encode(
                missing,
                batch_size=self.batch_size,
                convert_to_numpy=True,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
            embeddings = np.asarray(embeddings, dtype=np.float32)
            embeddings = np.nan_to_num(embeddings, nan=0.0, posinf=1.0, neginf=-1.0)
            norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
            embeddings = embeddings / np.where(norms > 0.0, norms, 1.0)
            embeddings = np.nan_to_num(embeddings, nan=0.0, posinf=1.0, neginf=-1.0)
            embeddings = np.clip(embeddings, -1.0, 1.0)
            for text, embedding in zip(missing, embeddings):
                self._cache[text] = embedding
            if len(missing) >= self.batch_size:
                print(f"[embeddings] codificados textos nuevos={len(missing)}", flush=True)
        matrix = np.asarray([self._cache[text] for text in normalized], dtype=np.float32)
        return np.nan_to_num(matrix, nan=0.0, posinf=1.0, neginf=-1.0)


def prepare_bank(examples: Sequence[KnnExample], embeddings: EmbeddingCache) -> PreparedBank:
    matrix = embeddings.encode([example.text for example in examples]) if examples else None
    if matrix is not None:
        import numpy as np

        matrix = np.asarray(matrix, dtype=np.float32)
        matrix = np.nan_to_num(matrix, nan=0.0, posinf=1.0, neginf=-1.0)
        matrix = np.clip(matrix, -1.0, 1.0)
    return PreparedBank(list(examples), matrix)


def classify_chunk(
    chunk: Chunk,
    bank: PreparedBank,
    embeddings: EmbeddingCache,
    k: int,
    min_similarity: float,
    positive_margin: float,
    min_positive_neighbors: int,
) -> ChunkPrediction:
    import numpy as np

    if not bank.examples or bank.embeddings is None:
        return ChunkPrediction("NONE", 0.0, "", -1, -1, "", "", 0.0, 0, {state: 0.0 for state in STATE_ORDER})

    chunk_embedding = np.asarray(embeddings.encode([chunk.text])[0], dtype=np.float64)
    chunk_embedding = np.nan_to_num(chunk_embedding, nan=0.0, posinf=1.0, neginf=-1.0)
    chunk_embedding = np.clip(chunk_embedding, -1.0, 1.0)
    bank_embeddings = np.asarray(bank.embeddings, dtype=np.float64)
    bank_embeddings = np.nan_to_num(bank_embeddings, nan=0.0, posinf=1.0, neginf=-1.0)
    bank_embeddings = np.clip(bank_embeddings, -1.0, 1.0)
    with np.errstate(all="ignore"):
        similarities = np.asarray(bank_embeddings @ chunk_embedding, dtype=np.float64)
    similarities = np.nan_to_num(similarities, nan=-1.0, posinf=1.0, neginf=-1.0)
    similarities = np.clip(similarities, -1.0, 1.0)
    order = np.argsort(-similarities)
    votes = {state: 0.0 for state in STATE_ORDER}
    selected: List[Tuple[int, float]] = []
    for idx in order:
        similarity = float(similarities[idx])
        if similarity < min_similarity:
            continue
        selected.append((int(idx), similarity))
        if len(selected) >= k:
            break

    if not selected:
        top_idx = int(order[0]) if len(order) else -1
        top_example = bank.examples[top_idx] if top_idx >= 0 else None
        top_similarity = float(similarities[top_idx]) if top_idx >= 0 else 0.0
        return ChunkPrediction(
            predicted_state="NONE",
            score=0.0,
            evidence_text=top_example.text if top_example else "",
            evidence_start=chunk.start,
            evidence_end=chunk.end,
            neighbor_doc_name=top_example.doc_name if top_example else "",
            neighbor_state=top_example.state if top_example else "",
            neighbor_similarity=top_similarity,
            n_neighbors_used=0,
            votes=votes,
            raw_predicted_state="NONE",
            positive_vote=0.0,
            nonclinical_vote=0.0,
            margin=0.0,
            positive_neighbors=0,
            passed_constraints=False,
        )

    positive_neighbors = 0
    for idx, similarity in selected:
        state = bank.examples[idx].state
        votes[state] += max(0.0, similarity)
        if state in CLINICAL_STATES:
            positive_neighbors += 1
    raw_predicted_state = max(STATE_ORDER, key=lambda state: (votes[state], -STATE_ORDER.index(state)))
    positive_vote = votes["POS"] + votes["PROB"]
    nonclinical_vote = votes["NEG"] + votes["NONE"]
    margin = positive_vote - nonclinical_vote
    passed_constraints = True
    predicted_state = raw_predicted_state
    if raw_predicted_state in CLINICAL_STATES:
        passed_constraints = (
            margin >= positive_margin
            and positive_neighbors >= min_positive_neighbors
        )
        if not passed_constraints:
            predicted_state = "NEG" if votes["NEG"] > 0.0 and votes["NEG"] >= votes["NONE"] else "NONE"
    top_idx, top_similarity = selected[0]
    top_example = bank.examples[top_idx]
    return ChunkPrediction(
        predicted_state=predicted_state,
        score=votes[predicted_state],
        evidence_text=chunk.text,
        evidence_start=chunk.start,
        evidence_end=chunk.end,
        neighbor_doc_name=top_example.doc_name,
        neighbor_state=top_example.state,
        neighbor_similarity=top_similarity,
        n_neighbors_used=len(selected),
        votes=votes,
        raw_predicted_state=raw_predicted_state,
        positive_vote=positive_vote,
        nonclinical_vote=nonclinical_vote,
        margin=margin,
        positive_neighbors=positive_neighbors,
        passed_constraints=passed_constraints,
    )


def aggregate_doc_prediction(
    doc: DocRecord,
    bank: PreparedBank,
    embeddings: EmbeddingCache,
    k: int,
    min_similarity: float,
    positive_margin: float,
    min_positive_neighbors: int,
    min_doc_positive_chunks: int,
    combine_regex: bool,
) -> Dict[str, object]:
    chunk_predictions = [
        classify_chunk(
            chunk,
            bank,
            embeddings,
            k=k,
            min_similarity=min_similarity,
            positive_margin=positive_margin,
            min_positive_neighbors=min_positive_neighbors,
        )
        for chunk in doc.chunks
    ]
    if not chunk_predictions:
        semantic = ChunkPrediction("NONE", 0.0, "", -1, -1, "", "", 0.0, 0, {state: 0.0 for state in STATE_ORDER})
    else:
        positive_predictions = [
            item for item in chunk_predictions if item.predicted_state in CLINICAL_STATES
        ]
        if len(positive_predictions) >= min_doc_positive_chunks:
            semantic = max(
                positive_predictions,
                key=lambda item: (
                    int(item.predicted_state == "POS"),
                    int(item.predicted_state == "PROB"),
                    item.score,
                    item.margin,
                    item.neighbor_similarity,
                ),
            )
        else:
            nonclinical_predictions = [
                item for item in chunk_predictions if item.predicted_state not in CLINICAL_STATES
            ]
            if nonclinical_predictions:
                semantic = max(
                    nonclinical_predictions,
                    key=lambda item: (
                        int(item.predicted_state == "NEG"),
                        item.score,
                        item.neighbor_similarity,
                    ),
                )
            else:
                best_positive = max(
                    positive_predictions,
                    key=lambda item: (item.score, item.margin, item.neighbor_similarity),
                )
                semantic = replace(
                    best_positive,
                    predicted_state="NONE",
                    score=0.0,
                    passed_constraints=False,
                )

    predicted_state = semantic.predicted_state
    decision_source = "semantic_knn"
    evidence_text = semantic.evidence_text
    evidence_start = semantic.evidence_start
    evidence_end = semantic.evidence_end
    decision_reason = "semantic_knn_weighted_vote"
    doc_positive_chunks = sum(1 for item in chunk_predictions if item.predicted_state in CLINICAL_STATES)
    if semantic.raw_predicted_state in CLINICAL_STATES and not semantic.passed_constraints:
        decision_reason = "semantic_knn_conservative_constraints"
    elif doc_positive_chunks < min_doc_positive_chunks and semantic.raw_predicted_state in CLINICAL_STATES:
        decision_reason = "semantic_knn_doc_positive_chunk_constraint"

    if combine_regex and doc.regex_state != "NONE":
        predicted_state = doc.regex_state
        decision_source = "regex"
        evidence_text = doc.regex_evidence_text
        evidence_start = -1
        evidence_end = -1
        decision_reason = doc.regex_reason or "regex_prediction"

    gold_mention_any = int(doc.gold_state != "NONE")
    predicted_mention_any = int(predicted_state != "NONE")
    gold_clinical_positive = int(doc.gold_state in CLINICAL_STATES)
    predicted_clinical_positive = int(predicted_state in CLINICAL_STATES)

    return {
        "method": doc.method,
        "doc_name": doc.doc_name,
        "fold": doc.fold,
        "group": doc.group,
        "predicted_state": predicted_state,
        "predicted_rec_any": predicted_clinical_positive,
        "gold_mention_any": gold_mention_any,
        "predicted_mention_any": predicted_mention_any,
        "correct_mention_any": int(gold_mention_any == predicted_mention_any),
        "gold_clinical_positive": gold_clinical_positive,
        "predicted_clinical_positive": predicted_clinical_positive,
        "correct_clinical_positive": int(gold_clinical_positive == predicted_clinical_positive),
        "gold_state": doc.gold_state,
        "gold_rec_any": gold_clinical_positive,
        "correct_state": int(predicted_state == doc.gold_state),
        "correct_rec_any": int(predicted_clinical_positive == gold_clinical_positive),
        "decision_source": decision_source,
        "decision_reason": decision_reason,
        "semantic_state_before_regex_sentence": semantic.predicted_state,
        "regex_state": doc.regex_state,
        "evidence_text": evidence_text,
        "evidence_start": evidence_start,
        "evidence_end": evidence_end,
        "knn_k": k,
        "knn_min_similarity": min_similarity,
        "knn_positive_margin": positive_margin,
        "knn_min_positive_neighbors": min_positive_neighbors,
        "knn_min_doc_positive_chunks": min_doc_positive_chunks,
        "knn_score": semantic.score,
        "knn_n_neighbors_used": semantic.n_neighbors_used,
        "knn_neighbor_doc_name": semantic.neighbor_doc_name,
        "knn_neighbor_state": semantic.neighbor_state,
        "knn_neighbor_similarity": semantic.neighbor_similarity,
        "knn_raw_predicted_state": semantic.raw_predicted_state,
        "knn_positive_vote": semantic.positive_vote,
        "knn_nonclinical_vote": semantic.nonclinical_vote,
        "knn_margin": semantic.margin,
        "knn_positive_neighbors": semantic.positive_neighbors,
        "knn_doc_positive_chunks": doc_positive_chunks,
        "knn_decision_passed_constraints": int(semantic.passed_constraints),
        "knn_vote_pos": semantic.votes.get("POS", 0.0),
        "knn_vote_prob": semantic.votes.get("PROB", 0.0),
        "knn_vote_neg": semantic.votes.get("NEG", 0.0),
        "knn_vote_none": semantic.votes.get("NONE", 0.0),
    }


def compute_binary_metrics(rows: Sequence[Dict[str, object]], gold_col: str, pred_col: str) -> Dict[str, float]:
    tp = tn = fp = fn = 0
    for row in rows:
        gold = int(row.get(gold_col, 0))
        pred = int(row.get(pred_col, 0))
        if gold == 1 and pred == 1:
            tp += 1
        elif gold == 0 and pred == 0:
            tn += 1
        elif gold == 0 and pred == 1:
            fp += 1
        elif gold == 1 and pred == 0:
            fn += 1
    total = tp + tn + fp + fn
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    accuracy = (tp + tn) / total if total else 0.0
    return {"tp": tp, "tn": tn, "fp": fp, "fn": fn, "precision": precision, "recall": recall, "f1": f1, "accuracy": accuracy}


def summarize_metrics(rows: Sequence[Dict[str, object]], group_cols: Sequence[str]) -> List[Dict[str, object]]:
    groups: Dict[Tuple[object, ...], List[Dict[str, object]]] = {}
    for row in rows:
        key = tuple(row.get(col, "") for col in group_cols)
        groups.setdefault(key, []).append(row)

    output: List[Dict[str, object]] = []
    for key, subset in sorted(groups.items(), key=lambda item: tuple(str(part) for part in item[0])):
        mention = compute_binary_metrics(subset, "gold_mention_any", "predicted_mention_any")
        clinical = compute_binary_metrics(subset, "gold_clinical_positive", "predicted_clinical_positive")
        n_docs = len(subset)
        row = {col: value for col, value in zip(group_cols, key)}
        row.update(
            {
                "n_docs": n_docs,
                "gold_positive_docs": int(sum(int(item["gold_clinical_positive"]) for item in subset)),
                "pred_positive_docs": int(sum(int(item["predicted_clinical_positive"]) for item in subset)),
                "mention_precision": mention["precision"],
                "mention_recall": mention["recall"],
                "mention_f1": mention["f1"],
                "mention_accuracy": mention["accuracy"],
                "clinical_precision": clinical["precision"],
                "clinical_recall": clinical["recall"],
                "clinical_f1": clinical["f1"],
                "clinical_fbeta_0_5": clinical_fbeta_from_values(
                    clinical["precision"],
                    clinical["recall"],
                    DEFAULT_FBETA_BETA,
                ),
                "clinical_accuracy": clinical["accuracy"],
                "precision": clinical["precision"],
                "recall": clinical["recall"],
                "f1": clinical["f1"],
                "accuracy": clinical["accuracy"],
                "tp": clinical["tp"],
                "tn": clinical["tn"],
                "fp": clinical["fp"],
                "fn": clinical["fn"],
                "state_accuracy": (
                    sum(int(item["correct_state"]) for item in subset) / n_docs if n_docs else 0.0
                ),
            }
        )
        output.append(row)
    return output


def clinical_fbeta_from_values(precision: float, recall: float, beta: float) -> float:
    if precision <= 0.0 and recall <= 0.0:
        return 0.0
    beta_sq = beta * beta
    denominator = (beta_sq * precision) + recall
    if denominator <= 0.0:
        return 0.0
    return (1.0 + beta_sq) * precision * recall / denominator


def add_selection_metrics(metrics: Dict[str, object], beta: float) -> Dict[str, object]:
    out = dict(metrics)
    precision = safe_float(out.get("clinical_precision", 0.0))
    recall = safe_float(out.get("clinical_recall", 0.0))
    out["clinical_fbeta"] = clinical_fbeta_from_values(precision, recall, beta)
    return out


def summarize_cv_metrics_by_method(fold_metric_rows: Sequence[Dict[str, object]]) -> List[Dict[str, object]]:
    by_method: Dict[str, List[Dict[str, object]]] = {}
    for row in fold_metric_rows:
        by_method.setdefault(str(row["method"]), []).append(row)

    metric_names = [
        "clinical_precision",
        "clinical_recall",
        "clinical_f1",
        "clinical_fbeta_0_5",
        "clinical_accuracy",
        "mention_f1",
        "state_accuracy",
    ]
    rows: List[Dict[str, object]] = []
    for method, items in sorted(by_method.items()):
        row: Dict[str, object] = {"method": method, "n_folds": len(items)}
        for name in metric_names:
            values = [safe_float(item.get(name, 0.0)) for item in items]
            row[f"{name}_mean"] = statistics.mean(values) if values else 0.0
            row[f"{name}_std"] = statistics.pstdev(values) if len(values) > 1 else 0.0
            row[f"{name}_min"] = min(values) if values else 0.0
            row[f"{name}_max"] = max(values) if values else 0.0
        rows.append(row)
    return rows


def clinical_stratum(gold_state: str) -> str:
    return "CLIN_POS" if gold_state in CLINICAL_STATES else gold_state


def assign_cv_folds_for_method(docs: Sequence[DocRecord], cv_mode: str, seed: int) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    if cv_mode == CV_MODE_ROLLING_10:
        for doc in docs:
            fold_int = safe_int(doc.original_fold)
            if fold_int is None or str(fold_int) not in set(CV_FOLDS):
                raise ValueError(f"Fold original no valido: method={doc.method} doc={doc.doc_name}")
            doc.fold = str(fold_int)
            rows.append(assignment_row(doc, doc.fold, cv_mode, ""))
        return rows

    if cv_mode != CV_MODE_STRATIFIED_10:
        raise ValueError(f"Modo CV no soportado: {cv_mode}")

    strata: Dict[Tuple[str, str], List[DocRecord]] = {}
    for doc in docs:
        strata.setdefault((clinical_stratum(doc.gold_state), doc.group), []).append(doc)

    fold_sizes = {fold: 0 for fold in CV_FOLDS}
    for (stratum, group), items in sorted(strata.items(), key=lambda item: (item[0][0] == "NONE", len(item[1]), item[0])):
        ordered = sorted(items, key=lambda doc: stable_key(seed, doc.method, doc.doc_name, doc.original_fold, doc.group))
        start_idx = min(range(len(CV_FOLDS)), key=lambda idx: (fold_sizes[CV_FOLDS[idx]], idx))
        for offset, doc in enumerate(ordered):
            if stratum == "NONE":
                fold = min(CV_FOLDS, key=lambda candidate: (fold_sizes[candidate], int(candidate)))
            else:
                fold = CV_FOLDS[(start_idx + offset) % len(CV_FOLDS)]
            fold_sizes[fold] += 1
            doc.fold = fold
            rows.append(assignment_row(doc, fold, cv_mode, len(items)))
    rows.sort(key=lambda row: (str(row["method"]), str(row["cv_fold"]), str(row["doc_name"])))
    return rows


def assignment_row(doc: DocRecord, cv_fold: str, cv_mode: str, stratum_size: object) -> Dict[str, object]:
    size_value = stratum_size if isinstance(stratum_size, int) else ""
    return {
        "method": doc.method,
        "doc_name": doc.doc_name,
        "original_fold": doc.original_fold,
        "cv_fold": cv_fold,
        "gold_state": doc.gold_state,
        "clinical_stratum": clinical_stratum(doc.gold_state),
        "group": doc.group,
        "stratum_key": f"{clinical_stratum(doc.gold_state)}|{doc.group}",
        "stratum_size": size_value,
        "stratum_lt_n_splits": int(size_value < len(CV_FOLDS)) if isinstance(size_value, int) else "",
        "cv_mode": cv_mode,
        "cv_fold_source": "stratified_generated" if cv_mode == CV_MODE_STRATIFIED_10 else "original_test_fold",
    }


def selection_tuple(
    metrics: Dict[str, object],
    selection_metric: str,
    min_clinical_precision: float,
) -> Tuple[float, float, float, float, float]:
    precision = safe_float(metrics.get("clinical_precision", 0.0))
    recall = safe_float(metrics.get("clinical_recall", 0.0))
    f1 = safe_float(metrics.get("clinical_f1", 0.0))
    fbeta = safe_float(metrics.get("clinical_fbeta", 0.0))
    state_accuracy = safe_float(metrics.get("state_accuracy", 0.0))
    if selection_metric == SELECTION_CLINICAL_F1:
        return (f1, recall, precision, state_accuracy, 0.0)
    if selection_metric == SELECTION_CLINICAL_FBETA:
        return (fbeta, precision, recall, state_accuracy, 0.0)
    if selection_metric == SELECTION_PRECISION_CONSTRAINED_FBETA:
        precision_ok = 1.0 if precision >= min_clinical_precision else 0.0
        return (precision_ok, fbeta, precision, recall, state_accuracy)
    raise ValueError(f"Metrica de seleccion no soportada: {selection_metric}")


def evaluate_docs(
    docs: Sequence[DocRecord],
    examples: Sequence[KnnExample],
    embeddings: EmbeddingCache,
    k: int,
    min_similarity: float,
    positive_margin: float,
    min_positive_neighbors: int,
    min_doc_positive_chunks: int,
    combine_regex: bool,
) -> List[Dict[str, object]]:
    bank = prepare_bank(examples, embeddings)
    return evaluate_docs_with_bank(
        docs,
        bank=bank,
        embeddings=embeddings,
        k=k,
        min_similarity=min_similarity,
        positive_margin=positive_margin,
        min_positive_neighbors=min_positive_neighbors,
        min_doc_positive_chunks=min_doc_positive_chunks,
        combine_regex=combine_regex,
    )


def evaluate_docs_with_bank(
    docs: Sequence[DocRecord],
    bank: PreparedBank,
    embeddings: EmbeddingCache,
    k: int,
    min_similarity: float,
    positive_margin: float,
    min_positive_neighbors: int,
    min_doc_positive_chunks: int,
    combine_regex: bool,
) -> List[Dict[str, object]]:
    return [
        aggregate_doc_prediction(
            doc,
            bank=bank,
            embeddings=embeddings,
            k=k,
            min_similarity=min_similarity,
            positive_margin=positive_margin,
            min_positive_neighbors=min_positive_neighbors,
            min_doc_positive_chunks=min_doc_positive_chunks,
            combine_regex=combine_regex,
        )
        for doc in docs
    ]


def tune_knn_for_outer_split(
    method_docs: Sequence[DocRecord],
    root: Path,
    outer_test_fold: str,
    embeddings: EmbeddingCache,
    none_ratio: int,
    max_none_per_doc: int,
    hard_negative_ratio: int,
    max_hard_negative_per_doc: int,
    seed: int,
    combine_regex: bool,
    inner_folds: int,
    k_values: Sequence[int],
    min_similarity_values: Sequence[float],
    positive_margin_values: Sequence[float],
    min_positive_neighbor_values: Sequence[int],
    min_doc_positive_chunk_values: Sequence[int],
    selection_metric: str,
    fbeta_beta: float,
    min_clinical_precision: float,
) -> Tuple[Dict[str, object], KnnDecisionConfig]:
    outer_train_folds = [fold for fold in CV_FOLDS if fold != outer_test_fold]
    requested_inner_folds = max(1, min(len(outer_train_folds), inner_folds))
    preferred_val_fold = str((int(outer_test_fold) + 1) % len(CV_FOLDS))
    if preferred_val_fold in outer_train_folds:
        ordered_inner_folds = [preferred_val_fold] + [
            fold for fold in outer_train_folds if fold != preferred_val_fold
        ]
    else:
        ordered_inner_folds = list(outer_train_folds)
    selected_inner_folds = ordered_inner_folds[:requested_inner_folds]

    best_key: Optional[Tuple[float, float, float, float, float]] = None
    best_config = KnnDecisionConfig(
        k=int(k_values[0]),
        min_similarity=float(min_similarity_values[0]),
        positive_margin=float(positive_margin_values[0]),
        min_positive_neighbors=int(min_positive_neighbor_values[0]),
        min_doc_positive_chunks=int(min_doc_positive_chunk_values[0]),
    )
    best_metrics: Dict[str, object] = {}

    print(
        f"[tune] method={method_docs[0].method if method_docs else ''} "
        f"outer={outer_test_fold} preparando inner folds "
        f"({len(selected_inner_folds)}/9)...",
        flush=True,
    )
    inner_payloads: List[Tuple[str, List[DocRecord], PreparedBank]] = []
    for inner_idx, inner_val_fold in enumerate(selected_inner_folds, start=1):
        inner_train_folds = [fold for fold in outer_train_folds if fold != inner_val_fold]
        val_docs = [doc for doc in method_docs if doc.fold == inner_val_fold]
        print(
            f"[tune] outer={outer_test_fold} inner={inner_idx}/{len(selected_inner_folds)} "
            f"val={inner_val_fold} construyendo banco...",
            flush=True,
        )
        examples = build_knn_examples(
            method_docs,
            root=root,
            train_folds=inner_train_folds,
            none_ratio=none_ratio,
            max_none_per_doc=max_none_per_doc,
            hard_negative_ratio=hard_negative_ratio,
            max_hard_negative_per_doc=max_hard_negative_per_doc,
            seed=seed,
        )
        bank = prepare_bank(examples, embeddings)
        inner_payloads.append((inner_val_fold, val_docs, bank))
        print(
            f"[tune] outer={outer_test_fold} inner={inner_idx}/{len(selected_inner_folds)} "
            f"val={inner_val_fold} ejemplos={len(examples)} val_docs={len(val_docs)}",
            flush=True,
        )

    n_configs = (
        len(k_values)
        * len(min_similarity_values)
        * len(positive_margin_values)
        * len(min_positive_neighbor_values)
        * len(min_doc_positive_chunk_values)
    )
    config_idx = 0
    for k in k_values:
        for min_similarity in min_similarity_values:
            for positive_margin in positive_margin_values:
                for min_positive_neighbors in min_positive_neighbor_values:
                    for min_doc_positive_chunks in min_doc_positive_chunk_values:
                        config_idx += 1
                        print(
                            f"[tune] outer={outer_test_fold} config={config_idx}/{n_configs} "
                            f"k={k} min_sim={min_similarity:.2f} margin={positive_margin:.2f} "
                            f"min_pos_neighbors={min_positive_neighbors} "
                            f"min_doc_pos_chunks={min_doc_positive_chunks} evaluando inner folds...",
                            flush=True,
                        )
                        validation_rows: List[Dict[str, object]] = []
                        for inner_eval_idx, (inner_val_fold, val_docs, bank) in enumerate(inner_payloads, start=1):
                            print(
                                f"[tune] outer={outer_test_fold} config={config_idx}/{n_configs} "
                                f"inner_eval={inner_eval_idx}/{len(inner_payloads)} "
                                f"val={inner_val_fold} docs={len(val_docs)}",
                                flush=True,
                            )
                            validation_rows.extend(
                                evaluate_docs_with_bank(
                                    val_docs,
                                    bank=bank,
                                    embeddings=embeddings,
                                    k=k,
                                    min_similarity=min_similarity,
                                    positive_margin=positive_margin,
                                    min_positive_neighbors=min_positive_neighbors,
                                    min_doc_positive_chunks=min_doc_positive_chunks,
                                    combine_regex=combine_regex,
                                )
                            )
                        metrics = summarize_metrics(validation_rows, [])[0] if validation_rows else {"clinical_f1": 0.0}
                        metrics = add_selection_metrics(metrics, fbeta_beta)
                        key = selection_tuple(metrics, selection_metric, min_clinical_precision)
                        if best_key is None or key > best_key:
                            best_key = key
                            best_config = KnnDecisionConfig(
                                k=int(k),
                                min_similarity=float(min_similarity),
                                positive_margin=float(positive_margin),
                                min_positive_neighbors=int(min_positive_neighbors),
                                min_doc_positive_chunks=int(min_doc_positive_chunks),
                            )
                            best_metrics = metrics
                        print(
                            f"[tune] outer={outer_test_fold} config={config_idx}/{n_configs} "
                            f"k={k} min_sim={min_similarity:.2f} margin={positive_margin:.2f} "
                            f"min_pos_neighbors={min_positive_neighbors} "
                            f"val_fbeta={safe_float(metrics.get('clinical_fbeta', 0.0)):.4f} "
                            f"val_precision={safe_float(metrics.get('clinical_precision', 0.0)):.4f} "
                            f"val_recall={safe_float(metrics.get('clinical_recall', 0.0)):.4f} "
                            f"best_k={best_config.k} best_min_sim={best_config.min_similarity:.2f} "
                            f"best_margin={best_config.positive_margin:.2f}",
                            flush=True,
                        )

    row = {
        "method": method_docs[0].method if method_docs else "",
        "cv_split": outer_test_fold,
        "test_fold": outer_test_fold,
        "inner_validation": (
            "nested_outer_train_folds"
            if requested_inner_folds == len(outer_train_folds)
            else f"reduced_inner_{requested_inner_folds}"
        ),
        "inner_folds_used": ",".join(selected_inner_folds),
        "train_folds": ",".join([fold for fold in CV_FOLDS if fold != outer_test_fold]),
        "selection_metric": selection_metric,
        "selection_score": safe_float(
            best_metrics.get(
                "clinical_fbeta"
                if selection_metric in {SELECTION_CLINICAL_FBETA, SELECTION_PRECISION_CONSTRAINED_FBETA}
                else "clinical_f1",
                0.0,
            )
        ),
        "selection_fbeta_beta": fbeta_beta,
        "selection_min_clinical_precision": min_clinical_precision,
        "selection_precision_constraint_met": int(
            safe_float(best_metrics.get("clinical_precision", 0.0)) >= min_clinical_precision
        ),
        "knn_k": best_config.k,
        "knn_min_similarity": best_config.min_similarity,
        "knn_positive_margin": best_config.positive_margin,
        "knn_min_positive_neighbors": best_config.min_positive_neighbors,
        "knn_min_doc_positive_chunks": best_config.min_doc_positive_chunks,
        "val_n_docs": best_metrics.get("n_docs", 0),
        "val_clinical_precision": best_metrics.get("clinical_precision", 0.0),
        "val_clinical_recall": best_metrics.get("clinical_recall", 0.0),
        "val_clinical_f1": best_metrics.get("clinical_f1", 0.0),
        "val_clinical_fbeta": best_metrics.get("clinical_fbeta", 0.0),
        "val_mention_f1": best_metrics.get("mention_f1", 0.0),
        "val_state_accuracy": best_metrics.get("state_accuracy", 0.0),
    }
    return row, best_config


def run_nested_cv(
    docs: Sequence[DocRecord],
    root: Path,
    embeddings: EmbeddingCache,
    cv_mode: str,
    seed: int,
    none_ratio: int,
    max_none_per_doc: int,
    hard_negative_ratio: int,
    max_hard_negative_per_doc: int,
    combine_regex: bool,
    inner_folds: int = 9,
    k_values: Sequence[int] = KNN_K_VALUES,
    min_similarity_values: Sequence[float] = KNN_MIN_SIMILARITIES,
    positive_margin_values: Sequence[float] = KNN_POSITIVE_MARGINS,
    min_positive_neighbor_values: Sequence[int] = KNN_MIN_POSITIVE_NEIGHBORS,
    min_doc_positive_chunk_values: Sequence[int] = KNN_MIN_DOC_POSITIVE_CHUNKS,
    selection_metric: str = DEFAULT_SELECTION_METRIC,
    fbeta_beta: float = DEFAULT_FBETA_BETA,
    min_clinical_precision: float = DEFAULT_MIN_CLINICAL_PRECISION,
) -> Tuple[List[Dict[str, object]], List[Dict[str, object]], List[Dict[str, object]]]:
    by_method: Dict[str, List[DocRecord]] = {}
    for doc in docs:
        by_method.setdefault(doc.method, []).append(doc)

    threshold_rows: List[Dict[str, object]] = []
    prediction_rows: List[Dict[str, object]] = []
    assignment_rows: List[Dict[str, object]] = []

    for method, method_docs in sorted(by_method.items()):
        assignment_rows.extend(assign_cv_folds_for_method(method_docs, cv_mode=cv_mode, seed=seed))
        print(f"[nested-cv] method={method} mode={cv_mode} docs={len(method_docs)}", flush=True)
        for test_fold in CV_FOLDS:
            threshold_row, best_config = tune_knn_for_outer_split(
                method_docs,
                root=root,
                outer_test_fold=test_fold,
                embeddings=embeddings,
                none_ratio=none_ratio,
                max_none_per_doc=max_none_per_doc,
                hard_negative_ratio=hard_negative_ratio,
                max_hard_negative_per_doc=max_hard_negative_per_doc,
                seed=seed,
                combine_regex=combine_regex,
                inner_folds=inner_folds,
                k_values=k_values,
                min_similarity_values=min_similarity_values,
                positive_margin_values=positive_margin_values,
                min_positive_neighbor_values=min_positive_neighbor_values,
                min_doc_positive_chunk_values=min_doc_positive_chunk_values,
                selection_metric=selection_metric,
                fbeta_beta=fbeta_beta,
                min_clinical_precision=min_clinical_precision,
            )
            threshold_row.update({"cv_mode": cv_mode, "cv_fold_source": "stratified_generated" if cv_mode == CV_MODE_STRATIFIED_10 else "original_test_fold"})
            threshold_rows.append(threshold_row)

            train_folds = [fold for fold in CV_FOLDS if fold != test_fold]
            print(
                f"[nested-cv] method={method} split={test_fold} "
                f"construyendo banco final...",
                flush=True,
            )
            examples = build_knn_examples(
                method_docs,
                root=root,
                train_folds=train_folds,
                none_ratio=none_ratio,
                max_none_per_doc=max_none_per_doc,
                hard_negative_ratio=hard_negative_ratio,
                max_hard_negative_per_doc=max_hard_negative_per_doc,
                seed=seed,
            )
            bank = prepare_bank(examples, embeddings)
            test_docs = [doc for doc in method_docs if doc.fold == test_fold]
            print(
                f"[nested-cv] method={method} split={test_fold} "
                f"ejemplos_finales={len(examples)} test_docs={len(test_docs)} evaluando...",
                flush=True,
            )
            rows = evaluate_docs_with_bank(
                test_docs,
                bank=bank,
                embeddings=embeddings,
                k=best_config.k,
                min_similarity=best_config.min_similarity,
                positive_margin=best_config.positive_margin,
                min_positive_neighbors=best_config.min_positive_neighbors,
                min_doc_positive_chunks=best_config.min_doc_positive_chunks,
                combine_regex=combine_regex,
            )
            for row in rows:
                row.update(
                    {
                        "cv_split": test_fold,
                        "cv_test_fold": test_fold,
                        "cv_train_folds": ",".join(train_folds),
                        "original_fold": next(
                            doc.original_fold for doc in test_docs if doc.doc_name == row["doc_name"]
                        ),
                        "cv_fold": test_fold,
                        "clinical_stratum": clinical_stratum(str(row["gold_state"])),
                        "cv_mode": cv_mode,
                        "cv_fold_source": "stratified_generated" if cv_mode == CV_MODE_STRATIFIED_10 else "original_test_fold",
                    }
                )
            prediction_rows.extend(rows)
            print(
                f"[nested-cv] method={method} split={test_fold} "
                f"k={best_config.k} min_sim={best_config.min_similarity:.2f} "
                f"margin={best_config.positive_margin:.2f} "
                f"min_pos_neighbors={best_config.min_positive_neighbors} "
                f"min_doc_pos_chunks={best_config.min_doc_positive_chunks} "
                f"test_docs={len(test_docs)}",
                flush=True,
            )
    return threshold_rows, prediction_rows, assignment_rows


def export_nested_outputs(
    out_dir: Path,
    prefix: str,
    threshold_rows: Sequence[Dict[str, object]],
    prediction_rows: Sequence[Dict[str, object]],
    assignment_rows: Sequence[Dict[str, object]],
    run_config_rows: Sequence[Dict[str, object]],
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    write_csv(run_config_rows, out_dir / f"{prefix}_run_config.csv")
    write_csv(threshold_rows, out_dir / f"{prefix}_cv_thresholds.csv")
    write_csv(prediction_rows, out_dir / f"{prefix}_cv_document_predictions.csv")
    write_csv(assignment_rows, out_dir / f"{prefix}_cv_fold_assignments.csv")
    fold_metrics = summarize_metrics(prediction_rows, ["method", "fold"]) if prediction_rows else []
    write_csv(fold_metrics, out_dir / f"{prefix}_cv_metrics_by_method_fold.csv")
    write_csv(summarize_cv_metrics_by_method(fold_metrics), out_dir / f"{prefix}_cv_metrics_by_method.csv")
