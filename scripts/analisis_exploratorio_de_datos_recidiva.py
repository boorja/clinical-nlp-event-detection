#!/usr/bin/env python3
"""Analisis exploratorio de datos para el corpus de recidiva.

Extiende la version original con dos bloques nuevos:
1) caracterizacion textual global del corpus por metodo;
2) extraccion de menciones desde .ann y tablas de frecuencia de entidades.

Notas importantes
-----------------
- Mantiene los 4 CSV originales para no romper el notebook actual.
- Las metricas descriptivas principales del corpus (frases, palabras, longitud media)
  se calculan sobre el texto crudo del documento.
- Las agregaciones lexicas (top words / top abbreviations) usan tokens normalizados
  derivados del texto crudo para agrupar variantes superficiales.
- La jerarquia parent/child se deriva de forma generica a partir del label:
    * label_parent = primer bloque antes de '-'
    * label_child  = dos primeros bloques unidos por '-'
  Ejemplo: RECIDIVA-LOCAL-PROB -> parent=RECIDIVA, child=RECIDIVA-LOCAL
- Si mas adelante tienes una taxonomia explicita (ORGANO, TNM, HISTOLOGIA, ...),
  esta logica se puede sustituir por una tabla de mapeo externa.
"""

from __future__ import annotations

import argparse
import csv
import math
import re
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import pandas as pd


DEFAULT_METHODS = ["block", "field", "heuristic", "line"]
DEFAULT_ROOT = "task/recidiva"
DEFAULT_OUT = "reports/analisis_exploratorio_de_datos"
DEFAULT_STOPWORDS_LANGUAGE = "spanish"
DEFAULT_TOP_N = 25
DEFAULT_NEGATION_CUES = [
    "no",
    "sin",
    "niega",
    "niegan",
    "negativo",
    "negativa",
    "negativos",
    "negativas",
    "ausencia",
    "descarta",
    "descartar",
    "descartado",
    "descartada",
]
DEFAULT_UNIT_ABBREVIATIONS = {"mm", "cm", "mg", "ml", "kg", "cc", "mcg", "ug"}
DEFAULT_MEDICAL_ABBREVIATIONS = {
    "ap", "afp", "alk", "bhcg", "bk", "ca", "cea", "cki", "ecg", "eco", "eef", "egfr",
    "eii", "emg", "eef", "fev1", "fsh", "fudr", "her2", "ht", "ihq", "imc", "iv", "ki67",
    "lsd", "lsi", "lh", "met", "paf", "pcr", "pdl1", "pet", "qt", "qp", "rm", "rp", "rt",
    "rx", "snc", "suv", "suvmax", "tac", "tc", "tsh", "vhb", "vhc",
}
DEFAULT_ABBREVIATION_BLACKLIST = {
    "via", "re", "carcinoma", "anos", "ano", "mama", "mes", "meses", "dia", "dias"
}
MENTION_NORMALIZATION_STRATEGY = "lowercase+accent_fold+trim_edge_punct+collapse_spaces"
TEXT_STATS_BASIS = "raw_document_text"
TOKEN_AGGREGATION_BASIS = "normalized_token_from_raw_text"

TOKEN_RE = re.compile(r"\b\w+\b", flags=re.UNICODE)
SENTENCE_SPLIT_RE = re.compile(r"(?:[.!?]+\s+)|\n+")
NAME_RE = re.compile(r"^cv(\d{2})_(\d{4})_([A-Za-z]+)$")
ABBREVIATION_RE = re.compile(r"^[A-Za-zÁÉÍÓÚáéíóúÑñ0-9]{2,10}$")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Analisis exploratorio de datos para recidiva. "
            "Lee task/recidiva y escribe CSVs en reports/analisis_exploratorio_de_datos."
        )
    )
    parser.add_argument(
        "--root",
        default=DEFAULT_ROOT,
        help=f"Directorio raiz del corpus (por defecto: {DEFAULT_ROOT}).",
    )
    parser.add_argument(
        "--out",
        default=DEFAULT_OUT,
        help=f"Directorio de salida para reportes (por defecto: {DEFAULT_OUT}).",
    )
    parser.add_argument(
        "--top-n",
        type=int,
        default=DEFAULT_TOP_N,
        help=f"Numero de elementos a exportar en tops de palabras/abreviaturas (por defecto: {DEFAULT_TOP_N}).",
    )
    return parser.parse_args()


def safe_float(value: object) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def safe_int(value: object) -> Optional[int]:
    try:
        return int(str(value).strip())
    except (TypeError, ValueError):
        return None


def normalize_token(token: str) -> str:
    lowered = token.lower()
    normalized = unicodedata.normalize("NFKD", lowered)
    return "".join(ch for ch in normalized if not unicodedata.combining(ch))


def strip_edge_punctuation(text: str) -> str:
    value = str(text)
    start = 0
    end = len(value)
    while start < end and unicodedata.category(value[start])[0] in {"P", "S"}:
        start += 1
    while end > start and unicodedata.category(value[end - 1])[0] in {"P", "S"}:
        end -= 1
    return value[start:end]


def normalize_mention_text(text: str) -> str:
    cleaned = " ".join(str(text).strip().split())
    cleaned = strip_edge_punctuation(cleaned)
    cleaned = " ".join(cleaned.strip().split())
    return normalize_token(cleaned)


def _language_aliases(language: str) -> List[str]:
    lang = normalize_token(language)
    aliases = [lang]
    if lang in {"es", "espanol", "espanyol"}:
        aliases.append("spanish")
    if lang == "spanish":
        aliases.extend(["es", "espanol"])
    if lang in {"en", "english"}:
        aliases.extend(["english", "en"])

    seen = set()
    ordered = []
    for item in aliases:
        if not item or item in seen:
            continue
        seen.add(item)
        ordered.append(item)
    return ordered


def load_stopwords_from_stopwordsiso(language: str) -> set:
    try:
        import stopwordsiso
    except ImportError:
        return set()

    for alias in _language_aliases(language):
        try:
            words = stopwordsiso.stopwords(alias)
        except (KeyError, ValueError, AttributeError):
            words = set()
        if words:
            return {normalize_token(word) for word in words if normalize_token(word)}
    return set()


def load_stopwords() -> Tuple[set, str]:
    stopwords = load_stopwords_from_stopwordsiso(DEFAULT_STOPWORDS_LANGUAGE)
    if stopwords:
        return stopwords, "stopwordsiso"

    raise SystemExit(
        "No se pudieron cargar stopwords desde stopwordsiso. "
        "Instala la libreria con: pip install stopwordsiso"
    )


def load_spanish_lexicon() -> Tuple[set, str]:
    """Carga un lexicon opcional para aproximar la metrica de misspelling/domain-specific.

    Si no hay librerias disponibles, devuelve un conjunto vacio y una marca 'unavailable'.
    """
    try:
        from spellchecker import SpellChecker  # type: ignore

        spell = SpellChecker(language="es")
        words = getattr(spell, "word_frequency", None)
        dictionary = set(getattr(words, "dictionary", {}).keys()) if words else set()
        dictionary = {normalize_token(word) for word in dictionary if normalize_token(word)}
        if dictionary:
            return dictionary, "pyspellchecker"
    except Exception:
        pass

    return set(), "unavailable"


def read_csv(path: Path) -> Tuple[List[str], List[Dict[str, str]]]:
    with open(path, "r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)
        fieldnames = list(reader.fieldnames or [])
    return fieldnames, rows


def read_text(path: Path) -> str:
    with open(path, "r", encoding="utf-8", errors="ignore") as handle:
        return handle.read()


def split_sentences(text: str) -> List[str]:
    parts = SENTENCE_SPLIT_RE.split(text)
    return [part.strip() for part in parts if part.strip()]


def count_lexical_words(tokens: Sequence[str], stopwords: set) -> int:
    count = 0
    for token in tokens:
        normalized = normalize_token(token)
        if normalized.isdigit():
            continue
        if normalized in stopwords:
            continue
        if not any(ch.isalpha() for ch in token):
            continue
        count += 1
    return count


def compute_text_metrics(text: str, stopwords: set) -> Dict[str, int]:
    tokens = TOKEN_RE.findall(text)
    return {
        "n_sentences": len(split_sentences(text)),
        "n_words": len(tokens),
        "n_lex_words": count_lexical_words(tokens, stopwords),
    }


def pct(numerator: int, denominator: int) -> float:
    if denominator <= 0:
        return 0.0
    return 100.0 * float(numerator) / float(denominator)


def sort_fold_values(values: Iterable[str]) -> List[str]:
    def fold_key(value: str) -> Tuple[int, object]:
        stripped = str(value).strip()
        if stripped.isdigit():
            return (0, int(stripped))
        return (1, stripped)

    return sorted(set(values), key=fold_key)


def build_label_hierarchy(label: str) -> Tuple[str, str]:
    parts = [part.strip() for part in str(label).split("-") if part.strip()]
    if not parts:
        return "UNKNOWN", "UNKNOWN"
    parent = parts[0]
    child = "-".join(parts[:2]) if len(parts) >= 2 else parts[0]
    return parent, child


def has_vowel(token_norm: str) -> bool:
    return any(ch in "aeiouáéíóú" for ch in token_norm)


def is_year_like(token_norm: str) -> bool:
    return token_norm.isdigit() and len(token_norm) == 4 and token_norm.startswith(("19", "20"))


def parse_ann_file(ann_path: Path, text: str) -> Dict[str, object]:
    result = {
        "missing": False,
        "non_empty": False,
        "entity_mentions": 0,
        "parse_fail_lines": 0,
        "invalid_bounds": 0,
        "text_mismatch": 0,
        "discontinuous_mentions": 0,
        "label_counter": Counter(),
        "mentions": [],
    }

    if not ann_path.exists():
        result["missing"] = True
        return result

    result["non_empty"] = ann_path.stat().st_size > 0
    text_len = len(text)

    with open(ann_path, "r", encoding="utf-8", errors="ignore") as handle:
        for raw_line in handle:
            line = raw_line.rstrip("\n")
            if not line or not line.startswith("T"):
                continue

            parts = line.split("\t", 2)
            if len(parts) < 3:
                result["parse_fail_lines"] += 1
                continue

            ann_id = parts[0].strip()
            entity_meta = parts[1].strip()
            ann_text = parts[2]
            if " " not in entity_meta:
                result["parse_fail_lines"] += 1
                continue

            label, offsets_blob = entity_meta.split(" ", 1)
            spans = []
            parse_failed = False
            for span_blob in offsets_blob.split(";"):
                bits = span_blob.strip().split()
                if len(bits) != 2:
                    parse_failed = True
                    break
                start = safe_int(bits[0])
                end = safe_int(bits[1])
                if start is None or end is None:
                    parse_failed = True
                    break
                spans.append((start, end))

            if parse_failed or not spans:
                result["parse_fail_lines"] += 1
                continue

            result["entity_mentions"] += 1
            result["label_counter"][label] += 1

            if len(spans) > 1:
                result["discontinuous_mentions"] += 1

            invalid_bounds = False
            for start, end in spans:
                if start < 0 or end > text_len or start >= end:
                    result["invalid_bounds"] += 1
                    invalid_bounds = True

            if invalid_bounds:
                continue

            extracted = " ".join(text[start:end] for start, end in spans)
            text_matches_source = extracted == ann_text or extracted.strip() == ann_text.strip()
            if not text_matches_source:
                result["text_mismatch"] += 1

            parent_label, child_label = build_label_hierarchy(label)
            mention_text_norm = normalize_mention_text(ann_text)
            result["mentions"].append(
                {
                    "ann_id": ann_id,
                    "entity_label": label,
                    "label_parent": parent_label,
                    "label_child": child_label,
                    "mention_text": ann_text,
                    "mention_text_norm": mention_text_norm,
                    "start": spans[0][0],
                    "end": spans[-1][1],
                    "span_count": len(spans),
                    "offsets": ";".join(f"{start} {end}" for start, end in spans),
                    "text_matches_source": bool(text_matches_source),
                }
            )

    return result


def summarize_records(records: Sequence[Dict[str, object]]) -> Dict[str, float]:
    if not records:
        return {
            "n_docs": 0,
            "n_sentences": 0,
            "n_words": 0,
            "n_lex_words": 0,
            "positive_docs": 0,
            "positive_rate": 0.0,
            "vacio_docs": 0,
            "vacio_rate": 0.0,
            "avg_sentences_per_doc": 0.0,
            "median_sentences_per_doc": 0.0,
            "avg_words_per_doc": 0.0,
            "median_words_per_doc": 0.0,
            "avg_lex_words_per_doc": 0.0,
            "median_lex_words_per_doc": 0.0,
        }

    df = pd.DataFrame(records)
    n_docs = len(df)

    n_sentences = int(df["n_sentences"].sum())
    n_words = int(df["n_words"].sum())
    n_lex_words = int(df["n_lex_words"].sum())
    positive_docs = int(df["rec_any"].sum())
    vacio_docs = int(df["vacio"].dropna().sum()) if "vacio" in df.columns else 0

    return {
        "n_docs": n_docs,
        "n_sentences": n_sentences,
        "n_words": n_words,
        "n_lex_words": n_lex_words,
        "positive_docs": positive_docs,
        "positive_rate": pct(positive_docs, n_docs),
        "vacio_docs": vacio_docs,
        "vacio_rate": pct(vacio_docs, n_docs) if n_docs else 0.0,
        "avg_sentences_per_doc": float(df["n_sentences"].mean()),
        "median_sentences_per_doc": float(df["n_sentences"].median()),
        "avg_words_per_doc": float(df["n_words"].mean()),
        "median_words_per_doc": float(df["n_words"].median()),
        "avg_lex_words_per_doc": float(df["n_lex_words"].mean()),
        "median_lex_words_per_doc": float(df["n_lex_words"].median()),
    }


def analyze_method(root: str, method: str, stopwords: set) -> Dict[str, object]:
    root_path = Path(root)
    method_dir = root_path / method
    index_path = root_path / f"indice_recidiva_{method}.csv"

    if not method_dir.is_dir():
        raise FileNotFoundError(f"No existe el directorio del metodo: {method_dir}")
    if not index_path.exists():
        raise FileNotFoundError(f"No existe el CSV de indice: {index_path}")

    fieldnames, rows = read_csv(index_path)
    required_cols = {"nombre", "grupo", "test_fold", "seq"}
    missing_required = sorted(required_cols - set(fieldnames))
    if missing_required:
        raise ValueError(
            f"Al metodo '{method}' le faltan columnas requeridas en el CSV: {missing_required}"
        )

    rec_cols = [col for col in fieldnames if col.startswith("RECIDIVA-LOCAL")]
    if not rec_cols:
        raise ValueError(f"El metodo '{method}' no tiene columnas RECIDIVA-LOCAL* en el CSV.")

    vacio_col = "_VACIO" if "_VACIO" in fieldnames else None
    groups = sorted({str(row["grupo"]).strip() for row in rows})
    group_cols = [group for group in groups if group in fieldnames]

    txt_files = {p.stem for p in method_dir.glob("*.txt")}
    ann_files = {p.stem for p in method_dir.glob("*.ann")}

    index_names = [str(row["nombre"]).strip() for row in rows]
    name_counts = Counter(index_names)

    duplicates = sorted([name for name, count in name_counts.items() if count > 1])
    missing_txt_names = sorted(set(index_names) - txt_files)
    missing_ann_names = sorted(set(index_names) - ann_files)
    extra_txt_names = sorted(txt_files - set(index_names))
    extra_ann_names = sorted(ann_files - set(index_names))

    records: List[Dict[str, object]] = []
    ann_cache: Dict[str, Dict[str, object]] = {}

    invalid_name_pattern = 0
    fold_mismatch = 0
    seq_mismatch = 0
    group_mismatch = 0
    group_onehot_mismatch = 0
    vacio_consistency_mismatch = 0

    positive_csv_names = set()

    for row in rows:
        name = str(row["nombre"]).strip()
        group = str(row["grupo"]).strip()
        fold_raw = str(row["test_fold"]).strip()
        seq_raw = str(row["seq"]).strip()

        fold_int = safe_int(fold_raw)
        seq_int = safe_int(seq_raw)
        fold = fold_raw if fold_int is None else str(fold_int)

        match = NAME_RE.match(name)
        if not match:
            invalid_name_pattern += 1
        else:
            fold_from_name = int(match.group(1))
            seq_from_name = int(match.group(2))
            group_from_name = match.group(3)
            if fold_int is None or fold_from_name != fold_int:
                fold_mismatch += 1
            if seq_int is None or seq_from_name != seq_int:
                seq_mismatch += 1
            if group_from_name != group:
                group_mismatch += 1

        if group_cols:
            active_group_cols = [
                group_col for group_col in group_cols if safe_float(row.get(group_col, 0.0)) > 0.0
            ]
            if active_group_cols != [group]:
                group_onehot_mismatch += 1

        label_flags = {label: safe_float(row.get(label, 0.0)) > 0.0 for label in rec_cols}
        rec_any = any(label_flags.values())
        if rec_any:
            positive_csv_names.add(name)

        vacio_value = None
        if vacio_col is not None:
            vacio_value = safe_float(row.get(vacio_col, 0.0)) > 0.0
            expected_vacio = not rec_any
            if vacio_value != expected_vacio:
                vacio_consistency_mismatch += 1

        txt_path = method_dir / f"{name}.txt"
        ann_path = method_dir / f"{name}.ann"
        text = read_text(txt_path) if txt_path.exists() else ""
        text_metrics = compute_text_metrics(text, stopwords)

        if name not in ann_cache:
            ann_cache[name] = parse_ann_file(ann_path, text)

        records.append(
            {
                "name": name,
                "method": method,
                "fold": fold,
                "group": group,
                "seq": seq_int,
                "text": text,
                "n_sentences": text_metrics["n_sentences"],
                "n_words": text_metrics["n_words"],
                "n_lex_words": text_metrics["n_lex_words"],
                "labels": label_flags,
                "rec_any": rec_any,
                "vacio": vacio_value,
            }
        )

    ann_label_counter = Counter()
    positive_ann_names = set()
    ann_non_empty_docs = 0
    ann_labeled_docs = 0
    ann_mentions = 0
    ann_parse_fail_lines = 0
    ann_invalid_bounds = 0
    ann_text_mismatch = 0
    ann_discontinuous_mentions = 0

    for name, ann_data in ann_cache.items():
        ann_label_counter.update(ann_data["label_counter"])
        ann_mentions += int(ann_data["entity_mentions"])
        ann_parse_fail_lines += int(ann_data["parse_fail_lines"])
        ann_invalid_bounds += int(ann_data["invalid_bounds"])
        ann_text_mismatch += int(ann_data["text_mismatch"])
        ann_discontinuous_mentions += int(ann_data["discontinuous_mentions"])
        if ann_data["non_empty"]:
            ann_non_empty_docs += 1
        if int(ann_data["entity_mentions"]) > 0:
            ann_labeled_docs += 1
            positive_ann_names.add(name)

    csv_positive_without_ann = sorted(positive_csv_names - positive_ann_names)
    ann_positive_without_csv = sorted(positive_ann_names - positive_csv_names)
    unknown_ann_labels = Counter(
        {label: count for label, count in ann_label_counter.items() if label not in rec_cols}
    )

    integrity_flags = {
        "duplicate_names_count": len(duplicates),
        "missing_txt_count": len(missing_txt_names),
        "missing_ann_count": len(missing_ann_names),
        "extra_txt_count": len(extra_txt_names),
        "extra_ann_count": len(extra_ann_names),
        "invalid_name_pattern_count": invalid_name_pattern,
        "fold_mismatch_count": fold_mismatch,
        "seq_mismatch_count": seq_mismatch,
        "group_mismatch_count": group_mismatch,
        "group_onehot_mismatch_count": group_onehot_mismatch,
        "vacio_consistency_mismatch_count": vacio_consistency_mismatch,
        "ann_parse_fail_lines": ann_parse_fail_lines,
        "ann_invalid_bounds": ann_invalid_bounds,
        "ann_text_mismatch": ann_text_mismatch,
        "csv_positive_without_ann_count": len(csv_positive_without_ann),
        "ann_positive_without_csv_count": len(ann_positive_without_csv),
        "unknown_ann_label_count": len(unknown_ann_labels),
    }
    integrity_ok = all(value == 0 for value in integrity_flags.values())

    validation = {
        "index_rows": len(rows),
        "index_unique_names": len(set(index_names)),
        "txt_files": len(txt_files),
        "ann_files": len(ann_files),
        "integrity_ok": integrity_ok,
        **integrity_flags,
        "duplicate_names_samples": duplicates[:10],
        "missing_txt_samples": missing_txt_names[:10],
        "missing_ann_samples": missing_ann_names[:10],
        "extra_txt_samples": extra_txt_names[:10],
        "extra_ann_samples": extra_ann_names[:10],
        "csv_positive_without_ann_samples": csv_positive_without_ann[:10],
        "ann_positive_without_csv_samples": ann_positive_without_csv[:10],
        "unknown_ann_labels": dict(sorted(unknown_ann_labels.items())),
        "ann_non_empty_docs": ann_non_empty_docs,
        "ann_labeled_docs": ann_labeled_docs,
        "ann_mentions": ann_mentions,
        "ann_discontinuous_mentions": ann_discontinuous_mentions,
        "ann_label_counter": dict(sorted(ann_label_counter.items())),
    }

    return {
        "method": method,
        "records": records,
        "fieldnames": fieldnames,
        "rec_cols": sorted(rec_cols),
        "vacio_col": vacio_col,
        "groups": groups,
        "group_cols": group_cols,
        "validation": validation,
        "ann_cache": ann_cache,
    }


def tokenize_text(text: str) -> List[str]:
    return TOKEN_RE.findall(text)


def iter_normalized_word_tokens(text: str) -> List[str]:
    tokens = tokenize_text(text)
    return [normalize_token(token) for token in tokens if normalize_token(token)]


def is_non_stop_alpha_token(token_norm: str, stopwords: set) -> bool:
    return bool(token_norm) and token_norm not in stopwords and any(ch.isalpha() for ch in token_norm)


def is_non_stop_non_num_token(token_norm: str, stopwords: set) -> bool:
    if not token_norm or token_norm in stopwords:
        return False
    if token_norm.isdigit():
        return False
    return any(ch.isalpha() for ch in token_norm)


def is_candidate_abbreviation(token_raw: str, token_norm: str, stopwords: set, lexicon: set) -> bool:
    if not token_raw or not token_norm:
        return False
    if token_norm in stopwords or token_norm in DEFAULT_ABBREVIATION_BLACKLIST:
        return False
    if not ABBREVIATION_RE.match(token_raw):
        return False
    if token_norm.isdigit() or is_year_like(token_norm):
        return False
    if not any(ch.isalpha() for ch in token_norm):
        return False

    has_digit = any(ch.isdigit() for ch in token_raw)
    upper_count = sum(1 for ch in token_raw if ch.isupper())
    is_known_unit = token_norm in DEFAULT_UNIT_ABBREVIATIONS
    is_known_medical_abbr = token_norm in DEFAULT_MEDICAL_ABBREVIATIONS

    if is_known_unit or is_known_medical_abbr:
        return True
    if has_digit:
        return len(token_norm) <= 10
    if upper_count >= 2:
        return True

    if not token_norm.isalpha():
        return False
    if len(token_norm) < 2 or len(token_norm) > 4:
        return False
    if lexicon and token_norm in lexicon:
        return False

    # Fallback muy conservador: solo clusters cortos, alfabeticos y sin vocales.
    # Evita colar palabras comunes cortas como 'via' o 're'.
    if has_vowel(token_norm):
        return False

    return True


def compute_text_statistics_for_method(
    method: str,
    records: Sequence[Dict[str, object]],
    stopwords: set,
    lexicon: set,
    lexicon_source: str,
    top_n: int,
) -> Tuple[Dict[str, object], List[Dict[str, object]], List[Dict[str, object]]]:
    total_documents = len(records)
    total_sentences = 0
    total_word_count = 0
    total_word_length = 0
    normalized_all_tokens: List[str] = []
    non_stop_tokens: List[str] = []
    non_stop_non_num_tokens: List[str] = []
    abbreviation_counter: Counter[str] = Counter()
    negation_cue_count = 0

    for record in records:
        text = str(record.get("text", ""))
        total_sentences += int(record.get("n_sentences", 0) or 0)
        raw_tokens = tokenize_text(text)
        total_word_count += len(raw_tokens)

        normalized_tokens = []
        for token_raw in raw_tokens:
            token_norm = normalize_token(token_raw)
            if not token_norm:
                continue
            normalized_tokens.append(token_norm)
            total_word_length += len(token_norm)

            if token_norm in DEFAULT_NEGATION_CUES:
                negation_cue_count += 1

            if is_non_stop_alpha_token(token_norm, stopwords):
                non_stop_tokens.append(token_norm)
            if is_non_stop_non_num_token(token_norm, stopwords):
                non_stop_non_num_tokens.append(token_norm)
            if is_candidate_abbreviation(token_raw, token_norm, stopwords, lexicon):
                abbreviation_counter[token_norm] += 1

        normalized_all_tokens.extend(normalized_tokens)

    total_unique_words = len(set(normalized_all_tokens))
    total_non_stop_words = len(non_stop_tokens)
    total_unique_non_stop_words = len(set(non_stop_tokens))
    total_non_stop_non_num_words = len(non_stop_non_num_tokens)
    total_unique_non_stop_non_num_words = len(set(non_stop_non_num_tokens))

    avg_sentence_length_words = (
        float(total_word_count) / float(total_sentences) if total_sentences > 0 else 0.0
    )
    avg_word_length_chars = (
        float(total_word_length) / float(total_word_count) if total_word_count > 0 else 0.0
    )
    lexical_diversity_ttr = (
        float(total_unique_words) / float(total_word_count) if total_word_count > 0 else 0.0
    )
    negation_cue_freq_per_1k_words = (
        1000.0 * float(negation_cue_count) / float(total_word_count) if total_word_count > 0 else 0.0
    )

    if lexicon:
        candidate_unknown = [
            token for token in non_stop_non_num_tokens if len(token) > 2 and token not in lexicon
        ]
        misspelling_or_domain_specific_count = len(candidate_unknown)
        misspelling_or_domain_specific_rate = (
            100.0 * float(misspelling_or_domain_specific_count) / float(total_non_stop_non_num_words)
            if total_non_stop_non_num_words > 0
            else 0.0
        )
    else:
        misspelling_or_domain_specific_count = math.nan
        misspelling_or_domain_specific_rate = math.nan

    top_word_counter = Counter(non_stop_tokens)
    top_words_rows = []
    for rank, (token, count) in enumerate(top_word_counter.most_common(top_n), start=1):
        top_words_rows.append(
            {
                "method": method,
                "rank": rank,
                "token": token,
                "count": count,
                "pct_non_stop_words": pct(count, total_non_stop_words),
                "token_aggregation_basis": TOKEN_AGGREGATION_BASIS,
            }
        )

    top_abbreviations_rows = []
    total_abbreviation_mentions = sum(abbreviation_counter.values())
    for rank, (token, count) in enumerate(abbreviation_counter.most_common(top_n), start=1):
        top_abbreviations_rows.append(
            {
                "method": method,
                "rank": rank,
                "token": token,
                "count": count,
                "pct_abbreviation_mentions": pct(count, total_abbreviation_mentions),
                "token_aggregation_basis": TOKEN_AGGREGATION_BASIS,
            }
        )

    summary_row = {
        "method": method,
        "text_statistics_basis": TEXT_STATS_BASIS,
        "token_aggregation_basis": TOKEN_AGGREGATION_BASIS,
        "total_documents": total_documents,
        "total_word_count": total_word_count,
        "total_unique_words": total_unique_words,
        "total_sentences": total_sentences,
        "total_non_stop_words": total_non_stop_words,
        "total_unique_non_stop_words": total_unique_non_stop_words,
        "total_non_stop_non_num_words": total_non_stop_non_num_words,
        "total_unique_non_stop_non_num_words": total_unique_non_stop_non_num_words,
        "avg_sentence_length_words": avg_sentence_length_words,
        "avg_word_length_chars": avg_word_length_chars,
        "lexical_diversity_ttr": lexical_diversity_ttr,
        "negation_cue_count": negation_cue_count,
        "negation_cue_freq_per_1k_words": negation_cue_freq_per_1k_words,
        "misspelling_or_domain_specific_count": misspelling_or_domain_specific_count,
        "misspelling_or_domain_specific_rate": misspelling_or_domain_specific_rate,
        "lexicon_source": lexicon_source,
    }
    return summary_row, top_words_rows, top_abbreviations_rows


def build_entity_rows(method: str, result: Dict[str, object]) -> List[Dict[str, object]]:
    record_index = {str(record["name"]): record for record in result["records"]}
    rows: List[Dict[str, object]] = []

    for name, ann_data in result["ann_cache"].items():
        record = record_index.get(name)
        if record is None:
            continue
        for mention in ann_data.get("mentions", []):
            rows.append(
                {
                    "method": method,
                    "doc_name": name,
                    "fold": record["fold"],
                    "group": record["group"],
                    "seq": record["seq"],
                    "ann_id": mention["ann_id"],
                    "entity_label": mention["entity_label"],
                    "label_parent": mention["label_parent"],
                    "label_child": mention["label_child"],
                    "hierarchy_source": "derived_from_entity_label",
                    "mention_text": mention["mention_text"],
                    "mention_text_norm": mention["mention_text_norm"],
                    "mention_text_norm_strategy": MENTION_NORMALIZATION_STRATEGY,
                    "start": mention["start"],
                    "end": mention["end"],
                    "span_count": mention["span_count"],
                    "offsets": mention["offsets"],
                    "text_matches_source": mention["text_matches_source"],
                }
            )
    return rows


def build_entity_frequency_tables(entity_rows: List[Dict[str, object]], method_total_docs: Dict[str, int]) -> Tuple[List[Dict[str, object]], List[Dict[str, object]], List[Dict[str, object]], List[Dict[str, object]]]:
    if not entity_rows:
        return [], [], [], []

    df = pd.DataFrame(entity_rows)
    parent_rows: List[Dict[str, object]] = []
    parent_child_rows: List[Dict[str, object]] = []
    label_rows: List[Dict[str, object]] = []
    mention_rows: List[Dict[str, object]] = []

    for method, method_df in df.groupby("method", sort=True):
        total_entities = int(len(method_df))
        total_annotated_docs = int(method_df["doc_name"].nunique())
        total_docs = int(method_total_docs.get(str(method), total_annotated_docs))

        for parent, sub in method_df.groupby("label_parent", sort=True):
            count = int(len(sub))
            docs = int(sub["doc_name"].nunique())
            parent_rows.append(
                {
                    "method": method,
                    "label_parent": parent,
                    "hierarchy_source": "derived_from_entity_label",
                    "count": count,
                    "pct_entities": pct(count, total_entities),
                    "docs": docs,
                    "pct_docs": pct(docs, total_docs),
                    "pct_docs_annotated": pct(docs, total_annotated_docs),
                }
            )

        for (parent, child), sub in method_df.groupby(["label_parent", "label_child"], sort=True):
            count = int(len(sub))
            docs = int(sub["doc_name"].nunique())
            parent_child_rows.append(
                {
                    "method": method,
                    "label_parent": parent,
                    "label_child": child,
                    "hierarchy_source": "derived_from_entity_label",
                    "count": count,
                    "pct_entities": pct(count, total_entities),
                    "docs": docs,
                    "pct_docs": pct(docs, total_docs),
                    "pct_docs_annotated": pct(docs, total_annotated_docs),
                }
            )

        for (parent, child, label), sub in method_df.groupby(
            ["label_parent", "label_child", "entity_label"], sort=True
        ):
            count = int(len(sub))
            docs = int(sub["doc_name"].nunique())
            parent_child_total = int(
                len(method_df[(method_df["label_parent"] == parent) & (method_df["label_child"] == child)])
            )
            label_rows.append(
                {
                    "method": method,
                    "label_parent": parent,
                    "label_child": child,
                    "hierarchy_source": "derived_from_entity_label",
                    "entity_label": label,
                    "count": count,
                    "pct_entities": pct(count, total_entities),
                    "pct_child": pct(count, parent_child_total),
                    "docs": docs,
                    "pct_docs": pct(docs, total_docs),
                    "pct_docs_annotated": pct(docs, total_annotated_docs),
                }
            )

        for (parent, child, mention_text_norm), sub in method_df.groupby(
            ["label_parent", "label_child", "mention_text_norm"], sort=True
        ):
            count = int(len(sub))
            docs = int(sub["doc_name"].nunique())
            parent_child_total = int(
                len(method_df[(method_df["label_parent"] == parent) & (method_df["label_child"] == child)])
            )
            mention_example = sub["mention_text"].mode().iloc[0] if not sub["mention_text"].mode().empty else mention_text_norm
            mention_rows.append(
                {
                    "method": method,
                    "label_parent": parent,
                    "label_child": child,
                    "hierarchy_source": "derived_from_entity_label",
                    "mention_text_norm_strategy": MENTION_NORMALIZATION_STRATEGY,
                    "mention_text_norm": mention_text_norm,
                    "mention_text_example": mention_example,
                    "count": count,
                    "pct_entities": pct(count, total_entities),
                    "pct_child": pct(count, parent_child_total),
                    "docs": docs,
                    "pct_docs": pct(docs, total_docs),
                    "pct_docs_annotated": pct(docs, total_annotated_docs),
                }
            )

    parent_rows.sort(key=lambda row: (row["method"], -row["count"], row["label_parent"]))
    parent_child_rows.sort(key=lambda row: (row["method"], row["label_parent"], -row["count"], row["label_child"]))
    label_rows.sort(key=lambda row: (row["method"], row["label_parent"], row["label_child"], -row["count"], row["entity_label"]))
    mention_rows.sort(key=lambda row: (row["method"], row["label_parent"], row["label_child"], -row["count"], row["mention_text_norm"]))
    return parent_rows, parent_child_rows, label_rows, mention_rows


def export_dataframe(rows: List[Dict[str, object]], columns: List[str], output_path: Path) -> None:
    if not rows:
        pd.DataFrame(columns=columns).to_csv(output_path, index=False)
        return
    df = pd.DataFrame(rows)
    for col in columns:
        if col not in df.columns:
            df[col] = pd.NA
    df = df[columns]
    df = df.round(6)
    df.to_csv(output_path, index=False)


def main() -> None:
    args = parse_args()
    methods = list(DEFAULT_METHODS)
    stopwords, stopwords_source_used = load_stopwords()
    lexicon, lexicon_source = load_spanish_lexicon()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    method_results = {}
    for method in methods:
        method_results[method] = analyze_method(args.root, method, stopwords)

    summary_by_method_rows: List[Dict[str, object]] = []
    summary_by_fold_rows: List[Dict[str, object]] = []
    summary_by_group_rows: List[Dict[str, object]] = []
    label_distribution_rows: List[Dict[str, object]] = []

    corpus_text_stats_rows: List[Dict[str, object]] = []
    top_words_rows: List[Dict[str, object]] = []
    top_abbreviations_rows: List[Dict[str, object]] = []
    entity_mentions_rows: List[Dict[str, object]] = []

    for method in methods:
        result = method_results[method]
        records = result["records"]
        rec_cols = result["rec_cols"]
        vacio_col = result["vacio_col"]
        groups = result["groups"]

        method_summary = summarize_records(records)
        summary_by_method_rows.append(
            {
                "method": method,
                "fold": "ALL",
                **method_summary,
                "labeled_ann_docs": result["validation"]["ann_labeled_docs"],
                "non_empty_ann_docs": result["validation"]["ann_non_empty_docs"],
                "total_ann_mentions": result["validation"]["ann_mentions"],
                "integrity_ok": result["validation"]["integrity_ok"],
            }
        )

        folds = sort_fold_values(record["fold"] for record in records)
        for fold in folds:
            fold_records = [record for record in records if record["fold"] == fold]
            fold_summary = summarize_records(fold_records)
            summary_by_fold_rows.append(
                {
                    "method": method,
                    "fold": fold,
                    **fold_summary,
                }
            )

        fold_scopes = ["ALL"] + folds
        for fold_scope in fold_scopes:
            if fold_scope == "ALL":
                scoped_records = records
            else:
                scoped_records = [record for record in records if record["fold"] == fold_scope]

            scope_summary = summarize_records(scoped_records)
            n_scope_docs = int(scope_summary["n_docs"])
            for group in groups:
                group_records = [record for record in scoped_records if record["group"] == group]
                group_summary = summarize_records(group_records)
                summary_by_group_rows.append(
                    {
                        "method": method,
                        "fold": fold_scope,
                        "group": group,
                        "n_docs": group_summary["n_docs"],
                        "pct_docs": pct(int(group_summary["n_docs"]), n_scope_docs),
                        "n_sentences": group_summary["n_sentences"],
                        "n_words": group_summary["n_words"],
                        "n_lex_words": group_summary["n_lex_words"],
                        "avg_words_per_doc": group_summary["avg_words_per_doc"],
                        "median_words_per_doc": group_summary["median_words_per_doc"],
                        "positive_docs": group_summary["positive_docs"],
                        "positive_rate": group_summary["positive_rate"],
                    }
                )

        dist_labels = ["rec_any"] + list(rec_cols)
        if vacio_col is not None:
            dist_labels.append(vacio_col)

        for fold_scope in ["ALL"] + folds:
            if fold_scope == "ALL":
                scoped_records = records
            else:
                scoped_records = [record for record in records if record["fold"] == fold_scope]
            scope_summary = summarize_records(scoped_records)
            n_docs = int(scope_summary["n_docs"])

            for label in dist_labels:
                if label == "rec_any":
                    count = sum(1 for record in scoped_records if bool(record["rec_any"]))
                elif label == vacio_col:
                    count = sum(1 for record in scoped_records if bool(record["vacio"]))
                else:
                    count = sum(1 for record in scoped_records if bool(record["labels"][label]))

                label_distribution_rows.append(
                    {
                        "method": method,
                        "fold": fold_scope,
                        "n_docs": n_docs,
                        "n_sentences": scope_summary["n_sentences"],
                        "n_words": scope_summary["n_words"],
                        "n_lex_words": scope_summary["n_lex_words"],
                        "label": label,
                        "count": count,
                        "pct": pct(count, n_docs),
                    }
                )

        text_stats_row, method_top_words, method_top_abbreviations = compute_text_statistics_for_method(
            method=method,
            records=records,
            stopwords=stopwords,
            lexicon=lexicon,
            lexicon_source=lexicon_source,
            top_n=args.top_n,
        )
        corpus_text_stats_rows.append(text_stats_row)
        top_words_rows.extend(method_top_words)
        top_abbreviations_rows.extend(method_top_abbreviations)

        entity_mentions_rows.extend(build_entity_rows(method, result))

    summary_by_method_rows = sorted(summary_by_method_rows, key=lambda row: row["method"])
    summary_by_fold_rows = sorted(
        summary_by_fold_rows,
        key=lambda row: (row["method"], safe_int(row["fold"]) if str(row["fold"]).isdigit() else 9999),
    )
    summary_by_group_rows = sorted(
        summary_by_group_rows,
        key=lambda row: (
            row["method"],
            safe_int(row["fold"]) if str(row["fold"]).isdigit() else -1,
            row["group"],
        ),
    )
    label_distribution_rows = sorted(
        label_distribution_rows,
        key=lambda row: (
            row["method"],
            safe_int(row["fold"]) if str(row["fold"]).isdigit() else -1,
            row["label"],
        ),
    )
    corpus_text_stats_rows = sorted(corpus_text_stats_rows, key=lambda row: row["method"])
    top_words_rows = sorted(top_words_rows, key=lambda row: (row["method"], row["rank"]))
    top_abbreviations_rows = sorted(top_abbreviations_rows, key=lambda row: (row["method"], row["rank"]))
    entity_mentions_rows = sorted(
        entity_mentions_rows,
        key=lambda row: (row["method"], row["doc_name"], row["start"], row["end"], row["ann_id"]),
    )

    method_total_docs = {method: len(method_results[method]["records"]) for method in methods}
    entity_parent_rows, entity_parent_child_rows, entity_label_rows, entity_mention_rows = build_entity_frequency_tables(entity_mentions_rows, method_total_docs)

    export_dataframe(
        summary_by_method_rows,
        [
            "method", "fold", "n_docs", "n_sentences", "n_words", "n_lex_words",
            "avg_sentences_per_doc", "median_sentences_per_doc", "avg_words_per_doc",
            "median_words_per_doc", "avg_lex_words_per_doc", "median_lex_words_per_doc",
            "positive_docs", "positive_rate", "vacio_docs", "vacio_rate",
            "labeled_ann_docs", "non_empty_ann_docs", "total_ann_mentions", "integrity_ok",
        ],
        out_dir / "summary_by_method.csv",
    )

    export_dataframe(
        summary_by_fold_rows,
        [
            "method", "fold", "n_docs", "n_sentences", "n_words", "n_lex_words",
            "avg_sentences_per_doc", "median_sentences_per_doc", "avg_words_per_doc",
            "median_words_per_doc", "avg_lex_words_per_doc", "median_lex_words_per_doc",
            "positive_docs", "positive_rate", "vacio_docs", "vacio_rate",
        ],
        out_dir / "summary_by_fold.csv",
    )

    export_dataframe(
        summary_by_group_rows,
        [
            "method", "fold", "group", "n_docs", "pct_docs", "n_sentences", "n_words",
            "n_lex_words", "avg_words_per_doc", "median_words_per_doc",
            "positive_docs", "positive_rate",
        ],
        out_dir / "summary_by_group.csv",
    )

    export_dataframe(
        label_distribution_rows,
        [
            "method", "fold", "n_docs", "n_sentences", "n_words", "n_lex_words",
            "label", "count", "pct",
        ],
        out_dir / "label_distribution.csv",
    )

    export_dataframe(
        corpus_text_stats_rows,
        [
            "method", "text_statistics_basis", "token_aggregation_basis", "total_documents", "total_word_count", "total_unique_words",
            "total_sentences", "total_non_stop_words", "total_unique_non_stop_words",
            "total_non_stop_non_num_words", "total_unique_non_stop_non_num_words",
            "avg_sentence_length_words", "avg_word_length_chars", "lexical_diversity_ttr",
            "negation_cue_count", "negation_cue_freq_per_1k_words",
            "misspelling_or_domain_specific_count", "misspelling_or_domain_specific_rate",
            "lexicon_source",
        ],
        out_dir / "corpus_text_stats.csv",
    )

    export_dataframe(
        top_words_rows,
        ["method", "rank", "token", "count", "pct_non_stop_words", "token_aggregation_basis"],
        out_dir / "top_words.csv",
    )

    export_dataframe(
        top_abbreviations_rows,
        ["method", "rank", "token", "count", "pct_abbreviation_mentions", "token_aggregation_basis"],
        out_dir / "top_abbreviations.csv",
    )

    export_dataframe(
        entity_mentions_rows,
        [
            "method", "doc_name", "fold", "group", "seq", "ann_id", "entity_label",
            "label_parent", "label_child", "hierarchy_source", "mention_text", "mention_text_norm", "mention_text_norm_strategy",
            "start", "end", "span_count", "offsets", "text_matches_source",
        ],
        out_dir / "entity_mentions.csv",
    )

    export_dataframe(
        entity_parent_rows,
        ["method", "label_parent", "hierarchy_source", "count", "pct_entities", "docs", "pct_docs", "pct_docs_annotated"],
        out_dir / "entity_parent_frequency.csv",
    )

    export_dataframe(
        entity_parent_child_rows,
        ["method", "label_parent", "label_child", "hierarchy_source", "count", "pct_entities", "docs", "pct_docs", "pct_docs_annotated"],
        out_dir / "entity_parent_child_frequency.csv",
    )

    export_dataframe(
        entity_label_rows,
        [
            "method", "label_parent", "label_child", "hierarchy_source", "entity_label", "count",
            "pct_entities", "pct_child", "docs", "pct_docs", "pct_docs_annotated",
        ],
        out_dir / "entity_label_frequency.csv",
    )

    export_dataframe(
        entity_mention_rows,
        [
            "method", "label_parent", "label_child", "hierarchy_source", "mention_text_norm_strategy", "mention_text_norm",
            "mention_text_example", "count", "pct_entities", "pct_child", "docs", "pct_docs", "pct_docs_annotated",
        ],
        out_dir / "entity_parent_child_text_frequency.csv",
    )

    print("Analisis exploratorio de datos finalizado correctamente.")
    print(f"Directorio de salida: {args.out}")
    print(f"Metodos analizados: {', '.join(methods)}")
    print(f"Fuente de stopwords: {stopwords_source_used} ({len(stopwords)} terminos)")
    print(f"Fuente de lexicon: {lexicon_source} ({len(lexicon)} terminos)")
    print("Archivos generados:")
    print(" - summary_by_method.csv")
    print(" - summary_by_fold.csv")
    print(" - summary_by_group.csv")
    print(" - label_distribution.csv")
    print(" - corpus_text_stats.csv")
    print(" - top_words.csv")
    print(" - top_abbreviations.csv")
    print(" - entity_mentions.csv")
    print(" - entity_parent_frequency.csv")
    print(" - entity_parent_child_frequency.csv")
    print(" - entity_label_frequency.csv")
    print(" - entity_parent_child_text_frequency.csv")


if __name__ == "__main__":
    main()
