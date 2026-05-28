#!/usr/bin/env python3
"""Metodo combinado regex + Sentence Transformers KNN para recidiva local."""

from __future__ import annotations

import argparse
from pathlib import Path

import regex_recidiva
from recidiva_knn import (
    CLINICAL_STATES,
    CV_MODE_ROLLING_10,
    CV_MODE_STRATIFIED_10,
    DEFAULT_FBETA_BETA,
    DEFAULT_METHODS,
    DEFAULT_MODEL,
    DEFAULT_MIN_CLINICAL_PRECISION,
    DEFAULT_ROOT,
    DEFAULT_SELECTION_METRIC,
    EmbeddingCache,
    KNN_K_VALUES,
    KNN_MIN_DOC_POSITIVE_CHUNKS,
    KNN_MIN_POSITIVE_NEIGHBORS,
    KNN_MIN_SIMILARITIES,
    KNN_POSITIVE_MARGINS,
    SELECTION_CLINICAL_F1,
    SELECTION_CLINICAL_FBETA,
    SELECTION_PRECISION_CONSTRAINED_FBETA,
    export_nested_outputs,
    load_all_documents,
    load_sentence_model,
    run_nested_cv,
)


DEFAULT_OUT = "reports/regex_sentence_knn/run_default"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Metodo combinado regex + Sentence Transformers KNN con nested CV "
            "para recidiva local."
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
    parser.add_argument("--device", default="auto", help="Dispositivo: auto, cpu, mps o cuda.")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size de embeddings.")
    parser.add_argument("--limit-docs", type=int, default=None, help="Limita documentos por metodo para pruebas.")
    parser.add_argument("--max-sentence-words", type=int, default=80)
    parser.add_argument(
        "--cv-mode",
        choices=[CV_MODE_ROLLING_10, CV_MODE_STRATIFIED_10],
        default=CV_MODE_STRATIFIED_10,
        help="Modo de folds externos. stratified-10 genera folds estratificados.",
    )
    parser.add_argument("--cv-random-seed", type=int, default=13)
    parser.add_argument("--none-ratio", type=int, default=2, help="Ejemplos NONE por ejemplo anotado.")
    parser.add_argument("--max-none-per-doc", type=int, default=2)
    parser.add_argument("--hard-negative-ratio", type=int, default=3, help="Hard negatives NONE por ejemplo anotado.")
    parser.add_argument("--max-hard-negative-per-doc", type=int, default=2)
    parser.add_argument(
        "--inner-folds",
        type=int,
        default=9,
        help="Numero de folds internos por outer fold. Usa 1 para ejecucion rapida.",
    )
    parser.add_argument(
        "--knn-k-values",
        nargs="+",
        type=int,
        default=KNN_K_VALUES,
        help="Valores de k a probar en la CV interna.",
    )
    parser.add_argument(
        "--knn-min-similarities",
        nargs="+",
        type=float,
        default=KNN_MIN_SIMILARITIES,
        help="Umbrales de similitud minima a probar en la CV interna.",
    )
    parser.add_argument(
        "--knn-positive-margins",
        nargs="+",
        type=float,
        default=KNN_POSITIVE_MARGINS,
        help="Margenes minimos entre voto clinico y no clinico.",
    )
    parser.add_argument(
        "--knn-min-positive-neighbors",
        nargs="+",
        type=int,
        default=KNN_MIN_POSITIVE_NEIGHBORS,
        help="Minimo de vecinos POS/PROB para aceptar un chunk positivo.",
    )
    parser.add_argument(
        "--knn-min-doc-positive-chunks",
        nargs="+",
        type=int,
        default=KNN_MIN_DOC_POSITIVE_CHUNKS,
        help="Minimo de chunks positivos para elevar el documento a positivo.",
    )
    parser.add_argument(
        "--selection-metric",
        choices=[SELECTION_CLINICAL_F1, SELECTION_CLINICAL_FBETA, SELECTION_PRECISION_CONSTRAINED_FBETA],
        default=DEFAULT_SELECTION_METRIC,
        help="Metrica usada para escoger hiperparametros en la CV interna.",
    )
    parser.add_argument("--fbeta-beta", type=float, default=DEFAULT_FBETA_BETA)
    parser.add_argument("--min-clinical-precision", type=float, default=DEFAULT_MIN_CLINICAL_PRECISION)
    return parser.parse_args()


def attach_regex_predictions(docs, root: Path) -> None:
    """Calcula la capa regex documento a documento sin tocar el script baseline."""
    for doc in docs:
        matches = regex_recidiva.extract_matches_for_document(
            method=doc.method,
            doc_name=doc.doc_name,
            fold=doc.fold,
            group=doc.group,
            text=doc.text,
        )
        prediction = regex_recidiva.aggregate_document_prediction(
            method=doc.method,
            doc_name=doc.doc_name,
            fold=doc.fold,
            group=doc.group,
            matches=matches,
            gold_state=doc.gold_state,
            gold_rec_any=int(doc.gold_state in CLINICAL_STATES),
        )
        doc.regex_state = prediction.predicted_state
        doc.regex_evidence_text = prediction.evidence_text
        doc.regex_reason = prediction.evidence_reason


def build_run_config_rows(args: argparse.Namespace, resolved_device: str) -> list[dict[str, object]]:
    return [
        {"key": "method_family", "value": "regex_sentence_knn"},
        {"key": "combination", "value": "regex_first_then_semantic_knn"},
        {"key": "model", "value": args.model},
        {"key": "requested_device", "value": args.device},
        {"key": "resolved_device", "value": resolved_device},
        {"key": "methods", "value": ",".join(args.methods)},
        {"key": "index_suffix", "value": args.index_suffix},
        {"key": "cv_mode", "value": args.cv_mode},
        {"key": "cv_random_seed", "value": args.cv_random_seed},
        {"key": "nested_cv", "value": f"outer10_inner{args.inner_folds}"},
        {"key": "knn_vote", "value": "weighted_cosine"},
        {"key": "knn_k_grid", "value": ",".join(str(value) for value in args.knn_k_values)},
        {
            "key": "knn_min_similarity_grid",
            "value": ",".join(f"{value:.2f}" for value in args.knn_min_similarities),
        },
        {
            "key": "knn_positive_margin_grid",
            "value": ",".join(f"{value:.2f}" for value in args.knn_positive_margins),
        },
        {
            "key": "knn_min_positive_neighbors_grid",
            "value": ",".join(str(value) for value in args.knn_min_positive_neighbors),
        },
        {
            "key": "knn_min_doc_positive_chunks_grid",
            "value": ",".join(str(value) for value in args.knn_min_doc_positive_chunks),
        },
        {"key": "selection_metric", "value": args.selection_metric},
        {"key": "fbeta_beta", "value": args.fbeta_beta},
        {"key": "min_clinical_precision", "value": args.min_clinical_precision},
        {"key": "inner_folds", "value": args.inner_folds},
        {"key": "none_ratio", "value": args.none_ratio},
        {"key": "max_none_per_doc", "value": args.max_none_per_doc},
        {"key": "hard_negative_ratio", "value": args.hard_negative_ratio},
        {"key": "max_hard_negative_per_doc", "value": args.max_hard_negative_per_doc},
        {"key": "max_sentence_words", "value": args.max_sentence_words},
        {"key": "limit_docs", "value": args.limit_docs if args.limit_docs is not None else ""},
    ]


def main() -> None:
    args = parse_args()
    root = Path(args.root)
    out_dir = Path(args.out)

    print("Cargando documentos...", flush=True)
    docs = load_all_documents(
        root=root,
        methods=args.methods,
        index_suffix=args.index_suffix,
        max_sentence_words=args.max_sentence_words,
        limit_docs=args.limit_docs,
    )
    print(f"Documentos cargados: {len(docs)}", flush=True)

    print("Calculando capa regex...", flush=True)
    attach_regex_predictions(docs, root=root)

    print("Cargando modelo Sentence Transformers...", flush=True)
    model, resolved_device = load_sentence_model(args.model, args.device)
    embeddings = EmbeddingCache(model, batch_size=args.batch_size)

    threshold_rows, prediction_rows, assignment_rows = run_nested_cv(
        docs,
        root=root,
        embeddings=embeddings,
        cv_mode=args.cv_mode,
        seed=args.cv_random_seed,
        none_ratio=args.none_ratio,
        max_none_per_doc=args.max_none_per_doc,
        hard_negative_ratio=args.hard_negative_ratio,
        max_hard_negative_per_doc=args.max_hard_negative_per_doc,
        combine_regex=True,
        inner_folds=args.inner_folds,
        k_values=args.knn_k_values,
        min_similarity_values=args.knn_min_similarities,
        positive_margin_values=args.knn_positive_margins,
        min_positive_neighbor_values=args.knn_min_positive_neighbors,
        min_doc_positive_chunk_values=args.knn_min_doc_positive_chunks,
        selection_metric=args.selection_metric,
        fbeta_beta=args.fbeta_beta,
        min_clinical_precision=args.min_clinical_precision,
    )

    export_nested_outputs(
        out_dir=out_dir,
        prefix="regex_sentence",
        threshold_rows=threshold_rows,
        prediction_rows=prediction_rows,
        assignment_rows=assignment_rows,
        run_config_rows=build_run_config_rows(args, resolved_device),
    )

    print("Regex + Sentence KNN de recidiva finalizado correctamente.")
    print(f"Directorio de salida: {out_dir}")
    print("Archivos generados:")
    print(" - regex_sentence_run_config.csv")
    print(" - regex_sentence_cv_thresholds.csv")
    print(" - regex_sentence_cv_document_predictions.csv")
    print(" - regex_sentence_cv_fold_assignments.csv")
    print(" - regex_sentence_cv_metrics_by_method_fold.csv")
    print(" - regex_sentence_cv_metrics_by_method.csv")


if __name__ == "__main__":
    main()
