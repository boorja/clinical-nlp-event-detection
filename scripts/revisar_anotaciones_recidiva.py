#!/usr/bin/env python3
"""Revisor interactivo para actualizar indices de recidiva.

El script combina salidas regex y semanticas, propone documentos sin anotacion
actual y permite crear una version v2 de los indices sin modificar los .ann.
"""

from __future__ import annotations

import argparse
import csv
import shutil
import sys
import textwrap
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple


DEFAULT_METHODS = ["block", "field", "heuristic", "line"]
DEFAULT_ROOT = "task/recidiva"
DEFAULT_REGEX_REPORT = "reports/regex_recidiva_review"
DEFAULT_SEMANTIC_REPORT = "reports/semantic_search_recidiva_review_all_methods"
DEFAULT_OUTPUT_SUFFIX = "_v2"
DEFAULT_DECISION_LOG = "revision_recidiva_decisiones.csv"
PREDICTED_STATES = {"POS", "PROB", "NEG"}
LABEL_OPTIONS = {
    "1": "RECIDIVA-LOCAL-POS",
    "2": "RECIDIVA-LOCAL-PROB",
    "3": "RECIDIVA-LOCAL-NEG",
    "4": "RECIDIVA-LOCAL",
}
STATE_TO_LABEL = {
    "POS": "RECIDIVA-LOCAL-POS",
    "PROB": "RECIDIVA-LOCAL-PROB",
    "NEG": "RECIDIVA-LOCAL-NEG",
}
LOG_FIELDNAMES = [
    "reviewed_at",
    "method",
    "doc_name",
    "fold",
    "group",
    "decision",
    "label",
    "suggested_label",
    "regex_predicted_state",
    "semantic_predicted_state",
    "index_path",
    "evidence_summary",
]


@dataclass
class MethodIndex:
    method: str
    original_path: Path
    working_path: Path
    fieldnames: List[str]
    rows: List[Dict[str, str]]
    rec_cols: List[str]
    rows_by_name: Dict[str, Dict[str, str]]


@dataclass
class Evidence:
    engine: str
    predicted_state: str
    confidence: str = ""
    reason: str = ""
    evidence_text: str = ""
    query: str = ""
    details: List[str] = field(default_factory=list)


@dataclass
class Candidate:
    method: str
    doc_name: str
    fold: str
    group: str
    index_row: Dict[str, str]
    method_index: MethodIndex
    evidences: List[Evidence]
    suggested_label: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Revisa detecciones regex/semanticas sobre documentos actualmente "
            "sin RECIDIVA-LOCAL* y genera indices v2 con un log de decisiones."
        )
    )
    parser.add_argument("--root", default=DEFAULT_ROOT)
    parser.add_argument("--regex-report", default=DEFAULT_REGEX_REPORT)
    parser.add_argument("--semantic-report", default=DEFAULT_SEMANTIC_REPORT)
    parser.add_argument("--methods", nargs="*", default=DEFAULT_METHODS)
    parser.add_argument(
        "--output-suffix",
        default=DEFAULT_OUTPUT_SUFFIX,
        help="Sufijo de los indices revisados, por defecto _v2.",
    )
    parser.add_argument(
        "--decision-log",
        default=None,
        help=(
            "Ruta del CSV de decisiones. Por defecto se crea en root/"
            f"{DEFAULT_DECISION_LOG}."
        ),
    )
    parser.add_argument(
        "--max-candidates",
        type=int,
        default=None,
        help="Limita el numero de candidatos a revisar en esta sesion.",
    )
    return parser.parse_args()


def safe_float(value: object) -> float:
    try:
        return float(str(value).strip())
    except (TypeError, ValueError):
        return 0.0


def safe_int(value: object) -> Optional[int]:
    try:
        return int(str(value).strip())
    except (TypeError, ValueError):
        return None


def read_csv(path: Path) -> Tuple[List[str], List[Dict[str, str]]]:
    with open(path, "r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)
        fieldnames = list(reader.fieldnames or [])
    return fieldnames, rows


def write_csv(path: Path, fieldnames: Sequence[str], rows: Sequence[Dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fieldnames))
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fieldnames})


def read_text(path: Path) -> str:
    with open(path, "r", encoding="utf-8", errors="ignore") as handle:
        return handle.read()


def ensure_report_file(path: Path) -> None:
    if not path.exists():
        raise FileNotFoundError(f"No existe el reporte requerido: {path}")


def recidiva_columns(fieldnames: Sequence[str]) -> List[str]:
    return [field for field in fieldnames if field.startswith("RECIDIVA-LOCAL")]


def has_recidiva_annotation(row: Dict[str, str], rec_cols: Sequence[str]) -> bool:
    return any(safe_float(row.get(col, 0.0)) > 0.0 for col in rec_cols)


def derive_state(row: Dict[str, str], rec_cols: Sequence[str]) -> str:
    active = {col for col in rec_cols if safe_float(row.get(col, 0.0)) > 0.0}
    if not active:
        return "NONE"
    if "RECIDIVA-LOCAL-POS" in active:
        return "POS"
    if "RECIDIVA-LOCAL-PROB" in active:
        return "PROB"
    if "RECIDIVA-LOCAL-NEG" in active:
        return "NEG"
    if "RECIDIVA-LOCAL" in active:
        return "POS"
    return "MENTION"


def ensure_method_index(root: Path, method: str, output_suffix: str) -> MethodIndex:
    original_path = root / f"indice_recidiva_{method}.csv"
    working_path = root / f"indice_recidiva_{method}{output_suffix}.csv"
    if not original_path.exists():
        raise FileNotFoundError(f"No existe el indice original: {original_path}")
    if not working_path.exists():
        shutil.copyfile(original_path, working_path)

    fieldnames, rows = read_csv(working_path)
    rec_cols = recidiva_columns(fieldnames)
    if not rec_cols:
        raise ValueError(f"El indice no tiene columnas RECIDIVA-LOCAL*: {working_path}")
    rows_by_name = {str(row.get("nombre", "")).strip(): row for row in rows}
    return MethodIndex(
        method=method,
        original_path=original_path,
        working_path=working_path,
        fieldnames=fieldnames,
        rows=rows,
        rec_cols=rec_cols,
        rows_by_name=rows_by_name,
    )


def load_reviewed_decisions(log_path: Path) -> Dict[Tuple[str, str], str]:
    if not log_path.exists():
        return {}
    fieldnames, rows = read_csv(log_path)
    if "method" not in fieldnames or "doc_name" not in fieldnames:
        return {}
    decisions: Dict[Tuple[str, str], str] = {}
    for row in rows:
        method = str(row.get("method", "")).strip()
        doc_name = str(row.get("doc_name", "")).strip()
        if not method or not doc_name:
            continue
        decisions[(method, doc_name)] = str(row.get("decision", "reviewed")).strip().lower() or "reviewed"
    return decisions


def skipped_keys(reviewed_decisions: Dict[Tuple[str, str], str]) -> set[Tuple[str, str]]:
    return {key for key, decision in reviewed_decisions.items() if decision == "skip"}


def excluded_reviewed_keys(
    reviewed_decisions: Dict[Tuple[str, str], str],
    review_skips: bool,
) -> set[Tuple[str, str]]:
    excluded = set()
    for key, decision in reviewed_decisions.items():
        if decision == "skip" and review_skips:
            continue
        excluded.add(key)
    return excluded


def append_decision(log_path: Path, row: Dict[str, str]) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not log_path.exists() or log_path.stat().st_size == 0
    with open(log_path, "a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=LOG_FIELDNAMES)
        if write_header:
            writer.writeheader()
        writer.writerow({field: row.get(field, "") for field in LOG_FIELDNAMES})


def normalize_state(value: object) -> str:
    state = str(value or "").strip().upper()
    return state if state in PREDICTED_STATES else ""


def row_key(row: Dict[str, str]) -> Tuple[str, str]:
    return str(row.get("method", "")).strip(), str(row.get("doc_name", "")).strip()


def sort_key_with_method_order(methods: Sequence[str], key: Tuple[str, str]) -> Tuple[int, str, str]:
    method, doc_name = key
    try:
        method_order = methods.index(method)
    except ValueError:
        method_order = len(methods)
    return method_order, method, doc_name


def compact_text(text: str, limit: int = 220) -> str:
    cleaned = " ".join(str(text or "").split())
    if len(cleaned) <= limit:
        return cleaned
    return cleaned[: limit - 3] + "..."


def top_regex_match_details(rows: Sequence[Dict[str, str]], limit: int = 3) -> List[str]:
    selected = [
        row
        for row in rows
        if normalize_state(row.get("predicted_status")) in PREDICTED_STATES
    ]
    selected.sort(
        key=lambda row: (
            {"POS": 0, "PROB": 1, "NEG": 2}.get(normalize_state(row.get("predicted_status")), 9),
            -safe_float(row.get("confidence_score", 0)),
            safe_int(row.get("start")) or 0,
        )
    )
    details = []
    for row in selected[:limit]:
        details.append(
            "match={status} score={score} texto={text} frase={sentence}".format(
                status=normalize_state(row.get("predicted_status")),
                score=row.get("confidence_score", ""),
                text=compact_text(row.get("matched_text", "")),
                sentence=compact_text(row.get("sentence_text", "")),
            )
        )
    return details


def top_semantic_match_details(rows: Sequence[Dict[str, str]], limit: int = 3) -> List[str]:
    selected = list(rows)
    selected.sort(
        key=lambda row: (
            -safe_float(row.get("above_threshold", 0)),
            -safe_float(row.get("decision_score", 0)),
            -safe_float(row.get("similarity", 0)),
        )
    )
    details = []
    for row in selected[:limit]:
        details.append(
            "query={query_id} pol={polarity} score={score} chunk={chunk}".format(
                query_id=row.get("query_id", ""),
                polarity=row.get("query_polarity", ""),
                score=row.get("decision_score", row.get("similarity", "")),
                chunk=compact_text(row.get("chunk_text", "")),
            )
        )
    return details


def load_regex_evidence(report_dir: Path, methods: Sequence[str]) -> Dict[Tuple[str, str], Evidence]:
    predictions_path = report_dir / "regex_document_predictions.csv"
    matches_path = report_dir / "regex_matches.csv"
    ensure_report_file(predictions_path)
    ensure_report_file(matches_path)

    _, prediction_rows = read_csv(predictions_path)
    _, match_rows = read_csv(matches_path)
    method_set = set(methods)
    matches_by_key: Dict[Tuple[str, str], List[Dict[str, str]]] = {}
    for row in match_rows:
        key = row_key(row)
        if key[0] in method_set:
            matches_by_key.setdefault(key, []).append(row)

    evidences: Dict[Tuple[str, str], Evidence] = {}
    for row in prediction_rows:
        key = row_key(row)
        state = normalize_state(row.get("predicted_state"))
        if key[0] not in method_set or not state:
            continue
        evidences[key] = Evidence(
            engine="regex",
            predicted_state=state,
            confidence=str(row.get("best_confidence_score", "")),
            reason=str(row.get("evidence_reason", "")),
            evidence_text=str(row.get("evidence_text", "")),
            details=top_regex_match_details(matches_by_key.get(key, [])),
        )
    return evidences


def load_semantic_evidence(report_dir: Path, methods: Sequence[str]) -> Dict[Tuple[str, str], Evidence]:
    predictions_path = report_dir / "semantic_document_predictions.csv"
    matches_path = report_dir / "semantic_matches.csv"
    ensure_report_file(predictions_path)
    ensure_report_file(matches_path)

    _, prediction_rows = read_csv(predictions_path)
    _, match_rows = read_csv(matches_path)
    method_set = set(methods)
    matches_by_key: Dict[Tuple[str, str], List[Dict[str, str]]] = {}
    for row in match_rows:
        key = row_key(row)
        if key[0] in method_set:
            matches_by_key.setdefault(key, []).append(row)

    evidences: Dict[Tuple[str, str], Evidence] = {}
    for row in prediction_rows:
        key = row_key(row)
        state = normalize_state(row.get("predicted_state"))
        if key[0] not in method_set or not state:
            continue
        query = "id={}; pol={}; text={}".format(
            row.get("best_query_id", ""),
            row.get("best_query_polarity", ""),
            compact_text(row.get("best_query_text", ""), 120),
        )
        details = top_semantic_match_details(matches_by_key.get(key, []))
        lexical_text = compact_text(row.get("lexical_evidence_text", ""))
        if lexical_text:
            details.append(f"lexical={lexical_text}")
        evidences[key] = Evidence(
            engine="semantic",
            predicted_state=state,
            confidence=str(row.get("best_presence_score", row.get("best_similarity", ""))),
            reason=str(row.get("decision_reason", "")),
            evidence_text=str(row.get("evidence_text", "")),
            query=query,
            details=details,
        )
    return evidences


def choose_suggested_label(evidences: Sequence[Evidence]) -> str:
    states = [evidence.predicted_state for evidence in evidences]
    for state in ("POS", "PROB", "NEG"):
        if state in states:
            return STATE_TO_LABEL[state]
    return "RECIDIVA-LOCAL"


def build_candidates(
    indices: Dict[str, MethodIndex],
    regex_evidence: Dict[Tuple[str, str], Evidence],
    semantic_evidence: Dict[Tuple[str, str], Evidence],
    reviewed_keys: set[Tuple[str, str]],
    methods: Sequence[str],
) -> List[Candidate]:
    candidate_keys = set(regex_evidence) | set(semantic_evidence)
    candidates: List[Candidate] = []
    for method, doc_name in sorted(
        candidate_keys,
        key=lambda key: sort_key_with_method_order(methods, key),
    ):
        if (method, doc_name) in reviewed_keys:
            continue
        method_index = indices.get(method)
        if method_index is None:
            continue
        index_row = method_index.rows_by_name.get(doc_name)
        if index_row is None:
            continue
        if has_recidiva_annotation(index_row, method_index.rec_cols):
            continue

        evidences = []
        if (method, doc_name) in regex_evidence:
            evidences.append(regex_evidence[(method, doc_name)])
        if (method, doc_name) in semantic_evidence:
            evidences.append(semantic_evidence[(method, doc_name)])
        if not evidences:
            continue
        candidates.append(
            Candidate(
                method=method,
                doc_name=doc_name,
                fold=str(index_row.get("test_fold", "")),
                group=str(index_row.get("grupo", "")),
                index_row=index_row,
                method_index=method_index,
                evidences=evidences,
                suggested_label=choose_suggested_label(evidences),
            )
        )
    return candidates


def evidence_summary(evidences: Sequence[Evidence]) -> str:
    parts = []
    for evidence in evidences:
        detail = "; ".join(evidence.details[:2])
        parts.append(
            "{engine}:{state}:conf={confidence}:reason={reason}:evidence={evidence}:details={details}".format(
                engine=evidence.engine,
                state=evidence.predicted_state,
                confidence=evidence.confidence,
                reason=compact_text(evidence.reason, 120),
                evidence=compact_text(evidence.evidence_text, 180),
                details=compact_text(detail, 220),
            )
        )
    return " | ".join(parts)


def print_evidence(evidence: Evidence) -> None:
    print(f"\n[{evidence.engine}] estado={evidence.predicted_state} confianza={evidence.confidence}")
    if evidence.query:
        print(f"query: {evidence.query}")
    if evidence.reason:
        print(f"razon: {evidence.reason}")
    if evidence.evidence_text:
        print("evidencia:")
        print(textwrap.indent(evidence.evidence_text.strip(), "  "))
    for detail in evidence.details:
        print(f"- {detail}")


def print_candidate(candidate: Candidate, index: int, total: int, root: Path) -> None:
    txt_path = root / candidate.method / f"{candidate.doc_name}.txt"
    text = read_text(txt_path) if txt_path.exists() else ""
    current_state = derive_state(candidate.index_row, candidate.method_index.rec_cols)

    print("\n" + "=" * 100)
    print(f"Candidato {index}/{total}")
    print(
        "metodo={method} documento={doc} fold={fold} grupo={group} estado_actual={state}".format(
            method=candidate.method,
            doc=candidate.doc_name,
            fold=candidate.fold,
            group=candidate.group,
            state=current_state,
        )
    )
    print(f"indice_v2={candidate.method_index.working_path}")
    print(f"sugerencia_motores={candidate.suggested_label}")
    for evidence in candidate.evidences:
        print_evidence(evidence)

    print("\n--- TEXTO COMPLETO ---------------------------------------------------------")
    if text:
        print(text.rstrip())
    else:
        print(f"[sin texto disponible: {txt_path}]")
    print("--- FIN TEXTO -------------------------------------------------------------")


def update_index_row(candidate: Candidate, label: str) -> None:
    method_index = candidate.method_index
    if label not in method_index.fieldnames:
        method_index.fieldnames.append(label)
        method_index.rec_cols.append(label)
        for row in method_index.rows:
            row[label] = "0.0"

    for col in method_index.rec_cols:
        candidate.index_row[col] = "0.0"
    candidate.index_row[label] = "1.0"
    if "_VACIO" in method_index.fieldnames:
        candidate.index_row["_VACIO"] = "0.0"
    write_csv(method_index.working_path, method_index.fieldnames, method_index.rows)


def log_decision(log_path: Path, candidate: Candidate, decision: str, label: str = "") -> None:
    regex_state = ""
    semantic_state = ""
    for evidence in candidate.evidences:
        if evidence.engine == "regex":
            regex_state = evidence.predicted_state
        elif evidence.engine == "semantic":
            semantic_state = evidence.predicted_state
    append_decision(
        log_path,
        {
            "reviewed_at": datetime.now().isoformat(timespec="seconds"),
            "method": candidate.method,
            "doc_name": candidate.doc_name,
            "fold": candidate.fold,
            "group": candidate.group,
            "decision": decision,
            "label": label,
            "suggested_label": candidate.suggested_label,
            "regex_predicted_state": regex_state,
            "semantic_predicted_state": semantic_state,
            "index_path": str(candidate.method_index.working_path),
            "evidence_summary": evidence_summary(candidate.evidences),
        },
    )


def prompt_decision() -> str:
    prompt = (
        "\nDecision [1 POS, 2 PROB, 3 NEG, 4 RECIDIVA-LOCAL, "
        "0 no anotar, q salir] > "
    )
    while True:
        choice = input(prompt).strip().lower()
        if choice in LABEL_OPTIONS or choice in {"0", "q"}:
            return choice
        print("Opcion no valida.")


def prompt_review_skips(skip_count: int) -> bool:
    if skip_count <= 0:
        return False
    prompt = f"\nHay {skip_count} ficheros marcados como skip. Quieres volver a revisarlos? [s/N] > "
    while True:
        choice = input(prompt).strip().lower()
        if choice in {"", "n", "no"}:
            return False
        if choice in {"s", "si", "sí", "y", "yes"}:
            return True
        print("Opcion no valida.")


def run_review(args: argparse.Namespace) -> int:
    root = Path(args.root)
    regex_report = Path(args.regex_report)
    semantic_report = Path(args.semantic_report)
    log_path = Path(args.decision_log) if args.decision_log else root / DEFAULT_DECISION_LOG
    if not args.output_suffix:
        raise ValueError("El sufijo de salida no puede estar vacio; usa, por ejemplo, --output-suffix _v2.")

    reviewed_decisions = load_reviewed_decisions(log_path)
    skips = skipped_keys(reviewed_decisions)
    review_skips = prompt_review_skips(len(skips))
    reviewed_keys = excluded_reviewed_keys(reviewed_decisions, review_skips=review_skips)
    regex_evidence = load_regex_evidence(regex_report, args.methods)
    semantic_evidence = load_semantic_evidence(semantic_report, args.methods)
    indices = {
        method: ensure_method_index(root, method, args.output_suffix)
        for method in args.methods
    }
    candidates = build_candidates(
        indices=indices,
        regex_evidence=regex_evidence,
        semantic_evidence=semantic_evidence,
        reviewed_keys=reviewed_keys,
        methods=args.methods,
    )
    if args.max_candidates is not None:
        candidates = candidates[: args.max_candidates]

    print(f"Candidatos pendientes: {len(candidates)}")
    print(f"Log de decisiones: {log_path}")
    if skips:
        print(f"Revisar skips previos: {'si' if review_skips else 'no'}")
    if not candidates:
        return 0

    reviewed_this_session = 0
    for idx, candidate in enumerate(candidates, start=1):
        print_candidate(candidate, idx, len(candidates), root)
        choice = prompt_decision()
        if choice == "q":
            print("Salida solicitada. El progreso ya guardado queda en el log.")
            return 0
        if choice == "0":
            log_decision(log_path, candidate, decision="skip")
            print("Decision guardada: no anotar.")
        else:
            label = LABEL_OPTIONS[choice]
            update_index_row(candidate, label)
            log_decision(log_path, candidate, decision="annotate", label=label)
            print(f"Decision guardada: {label}.")
        reviewed_this_session += 1

    print(f"Revision completada. Decisiones en esta sesion: {reviewed_this_session}")
    return 0


def main() -> None:
    args = parse_args()
    try:
        raise SystemExit(run_review(args))
    except (FileNotFoundError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        raise SystemExit(1)
    except KeyboardInterrupt:
        print("\nInterrumpido. Las decisiones ya confirmadas permanecen guardadas.")
        raise SystemExit(130)


if __name__ == "__main__":
    main()
