import argparse
import hashlib
import json
import os
import platform
import re
import sys
from collections import Counter
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from importlib.metadata import version as package_version
from pathlib import Path
from typing import Protocol
from urllib.parse import urlsplit
from uuid import UUID, uuid4

from sqlalchemy import Connection, func, select, text
from sqlalchemy.engine import make_url
from sqlalchemy.exc import ArgumentError
from sqlalchemy.orm import Session

from app.cross_encoder_reranking_provider import (
    CrossEncoderRerankingProvider,
)
from app.database import create_database_engine
from app.dependency_expansion import (
    MAX_EXPANSION_SEEDS,
    MAX_GRAPH_ADDED_RESULTS,
    MAX_RELATED_PER_SEED,
    search_code_units_with_dependencies,
)
from app.embedding_provider import EmbeddingProvider
from app.hybrid_search import (
    CANDIDATE_MULTIPLIER,
    RRF_K,
    search_code_units_hybrid,
)
from app.models.code_unit import EMBEDDING_DIMENSION, CodeUnit
from app.models.file import File
from app.models.repository import Repository
from app.repository_clone import ClonedRepository
from app.repository_indexing import _index_cloned_repository
from app.reranked_search import (
    MAX_RERANK_CANDIDATES,
    RERANK_CANDIDATE_MULTIPLIER,
    search_code_units_reranked,
)
from app.reranking_provider import RerankerUnavailableError, RerankingProvider
from app.semantic_search import search_code_units_semantically
from app.sentence_transformer_embedding_provider import (
    DEFAULT_MODEL_NAME,
    SentenceTransformerEmbeddingProvider,
)

K_VALUES = (1, 3, 5, 10)
RESULT_LIMIT = 10
EXPECTED_FILE_COUNT = 7
EXPECTED_CODE_UNIT_COUNT = 15

_BACKEND_ROOT = Path(__file__).resolve().parents[1]
_PROJECT_ROOT = _BACKEND_ROOT.parent
EVALUATION_ROOT = _BACKEND_ROOT / "tests" / "fixtures" / "retrieval_evaluation"
EVALUATION_DATASET_PATH = EVALUATION_ROOT / "evaluation.json"
EXPANDED_DATASET_PATH = EVALUATION_ROOT / "evaluation_v2.json"
BASELINE_PATH = EVALUATION_ROOT / "baseline.json"
_EXPECTED_CORPUS_PATH = "backend/tests/fixtures/retrieval_evaluation/corpus"
_EXPECTED_QUESTION_COUNT = 10
_DATASET_VERSION = 1
_REPORT_VERSION = 1
_EXPECTED_CONTROL_RECALL = {1: 0.6, 3: 0.95, 5: 1.0, 10: 1.0}
_EXPECTED_CONTROL_MRR = 0.8


class ResultIdentity(Protocol):
    @property
    def path(self) -> str: ...

    @property
    def symbol_name(self) -> str | None: ...


@dataclass(frozen=True, slots=True)
class ExpectedTarget:
    path: str
    symbol: str | None


@dataclass(frozen=True, slots=True)
class EvaluationQuestion:
    id: str
    category: str
    question: str
    expected_targets: tuple[ExpectedTarget, ...]
    repository_id: str = "atlas-service"


@dataclass(frozen=True, slots=True)
class EvaluationRepository:
    id: str
    corpus_relative_path: str
    corpus_path: Path
    fingerprint: str


@dataclass(frozen=True, slots=True)
class EvaluationDataset:
    version: int
    name: str
    corpus_relative_path: str
    corpus_path: Path
    questions: tuple[EvaluationQuestion, ...]
    repositories: tuple[EvaluationRepository, ...] = ()
    fingerprint: str = ""


@dataclass(frozen=True, slots=True)
class RankedIdentity:
    path: str
    symbol_name: str | None


@dataclass(frozen=True, slots=True)
class QuestionMetrics:
    id: str
    recall_at_k: dict[int, float]
    reciprocal_rank: float
    first_relevant_rank: int | None
    results: tuple[RankedIdentity, ...]


@dataclass(frozen=True, slots=True)
class RetrievalModeMetrics:
    recall_at_k: dict[int, float]
    mrr: float
    questions: tuple[QuestionMetrics, ...]


@dataclass(frozen=True, slots=True)
class EmbeddingMetadata:
    provider: str
    model: str
    dimension: int
    sentence_transformers_version: str


@dataclass(frozen=True, slots=True)
class RerankerMetadata:
    provider: str
    model: str
    sentence_transformers_version: str


@dataclass(frozen=True, slots=True)
class EvaluationReport:
    dataset: EvaluationDataset
    embedding: EmbeddingMetadata
    reranker: RerankerMetadata
    reranker_active: bool
    code_unit_count: int
    semantic: RetrievalModeMetrics
    hybrid: RetrievalModeMetrics
    reranked: RetrievalModeMetrics
    execution_mode: str = "controlled"
    dependency_expanded: RetrievalModeMetrics | None = None
    scoring: tuple[tuple[str, str], ...] = ()
    runtime: dict[str, object] | None = None


class _ObservedReranker:
    """One production retrieval invocation; propagate failures to its caller."""

    def __init__(self, provider: RerankingProvider) -> None:
        self.provider = provider
        self.status = "not_attempted"

    @property
    def model_name(self) -> str:
        return self.provider.model_name

    def score(self, query: str, documents: Sequence[str]) -> list[float]:
        self.status = "failed"
        try:
            scores = self.provider.score(query, documents)
        except RerankerUnavailableError:
            self.status = "fallback"
            raise
        self.status = "scored"
        return scores


def target_matches_result(
    target: ExpectedTarget,
    result: ResultIdentity,
) -> bool:
    if target.path != result.path:
        return False
    return target.symbol is None or target.symbol == result.symbol_name


def recall_at_k(
    expected_targets: Sequence[ExpectedTarget],
    results: Sequence[RankedIdentity],
    k: int,
) -> float:
    if not expected_targets:
        raise ValueError("Expected targets must not be empty")
    if isinstance(k, bool) or not isinstance(k, int) or k <= 0:
        raise ValueError("K must be a positive integer")

    ranked_slice = results[:k]
    matched_count = sum(
        any(target_matches_result(target, result) for result in ranked_slice)
        for target in expected_targets
    )
    return matched_count / len(expected_targets)


def reciprocal_rank(
    expected_targets: Sequence[ExpectedTarget],
    results: Sequence[RankedIdentity],
) -> float:
    if not expected_targets:
        raise ValueError("Expected targets must not be empty")

    for rank, result in enumerate(results, start=1):
        if any(target_matches_result(target, result) for target in expected_targets):
            return 1.0 / rank
    return 0.0


def evaluate_question(
    question: EvaluationQuestion,
    results: Sequence[RankedIdentity],
) -> QuestionMetrics:
    ranked_results = tuple(results)
    rr = reciprocal_rank(question.expected_targets, ranked_results)
    first_relevant_rank = None if rr == 0.0 else round(1.0 / rr)
    return QuestionMetrics(
        id=question.id,
        recall_at_k={
            k: recall_at_k(question.expected_targets, ranked_results, k)
            for k in K_VALUES
        },
        reciprocal_rank=rr,
        first_relevant_rank=first_relevant_rank,
        results=ranked_results,
    )


def aggregate_question_metrics(
    questions: Sequence[QuestionMetrics],
) -> RetrievalModeMetrics:
    question_metrics = tuple(questions)
    if not question_metrics:
        raise ValueError("Question metrics must not be empty")

    return RetrievalModeMetrics(
        recall_at_k={
            k: sum(question.recall_at_k[k] for question in question_metrics)
            / len(question_metrics)
            for k in K_VALUES
        },
        mrr=sum(question.reciprocal_rank for question in question_metrics)
        / len(question_metrics),
        questions=question_metrics,
    )


def load_evaluation_dataset(
    path: Path = EVALUATION_DATASET_PATH,
) -> EvaluationDataset:
    raw: object = json.loads(path.read_text(encoding="utf-8"))
    document = _require_mapping(raw, "Evaluation dataset")
    version = document.get("version")
    if type(version) is not int or version not in (1, 2):
        raise ValueError("Unsupported evaluation dataset version")
    if version == 1:
        values = [_require_mapping(document.get("repository"), "Repository metadata")]
        name = "atlas-service"
    else:
        values = [
            _require_mapping(v, "Repository metadata")
            for v in _require_list(document.get("repositories"), "Repositories")
        ]
        name = _require_string(document.get("name"), "Dataset name")
    repositories = tuple(_load_repository(v, legacy=version == 1) for v in values)
    ids = {r.id for r in repositories}
    if not repositories or len(ids) != len(repositories):
        raise ValueError("Repositories must be nonempty and unique")
    question_values = _require_list(document.get("questions"), "Questions")
    if not question_values or (version == 1 and len(question_values) != 10):
        raise ValueError("Invalid question count")
    if version == 2 and any(
        "repository_id" not in _require_mapping(v, "Question") for v in question_values
    ):
        raise ValueError("Question repository ID is required")
    questions = tuple(
        _load_question(v, index=i) for i, v in enumerate(question_values, 1)
    )
    if len({q.id for q in questions}) != len(questions):
        raise ValueError("Question IDs must be unique")
    if any(q.repository_id not in ids for q in questions):
        raise ValueError("Unknown question repository")
    first = repositories[0]
    return EvaluationDataset(
        version,
        name,
        first.corpus_relative_path,
        first.corpus_path,
        questions,
        repositories,
        _fingerprint(document),
    )


def _fingerprint(value: object) -> str:
    canonical = json.dumps(
        value, sort_keys=True, ensure_ascii=False, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def _load_repository(value: dict[str, object], *, legacy: bool) -> EvaluationRepository:
    identifier = (
        "atlas-service" if legacy else _require_string(value.get("id"), "Repository ID")
    )
    allowed = {
        "atlas-service": _EXPECTED_CORPUS_PATH,
        "parcel-service": "backend/tests/fixtures/retrieval_evaluation/parcel_service",
    }
    relative = _require_string(value.get("path"), "Corpus path")
    if (
        identifier not in allowed
        or relative != allowed[identifier]
        or value.get("type") != "committed_fixture"
        or value.get("name") != identifier
    ):
        raise ValueError("Unapproved corpus location or repository identity")
    root = _PROJECT_ROOT / relative
    # Reject symlinks in the root's ancestry and in the entire small committed corpus.
    if any(p.is_symlink() for p in (root, *root.parents)) or not root.is_dir():
        raise ValueError("Unsafe corpus location")
    contents = []
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            raise ValueError("Corpus symlinks are not allowed")
        if path.is_file():
            contents.append(
                (
                    path.relative_to(root).as_posix(),
                    hashlib.sha256(path.read_bytes()).hexdigest(),
                )
            )
    return EvaluationRepository(identifier, relative, root, _fingerprint(contents))


class _ForeignResult(RuntimeError):
    pass


@contextmanager
def _evaluation_stage(case: str, stage: str) -> Iterator[None]:
    try:
        yield
    except _ForeignResult:
        raise _ForeignResult(
            f"Evaluation failed: case={case} stage={stage} foreign repository result"
        ) from None
    except Exception:
        # Fail the run, never substitute zero/omit a case or expose provider secrets.
        raise RuntimeError(f"Evaluation failed: case={case} stage={stage}") from None


def evaluate_retrieval(
    session: Session,
    *,
    dataset: EvaluationDataset,
    embedding_provider: EmbeddingProvider,
    embedding_metadata: EmbeddingMetadata,
    reranker: RerankingProvider,
    reranker_metadata: RerankerMetadata,
) -> EvaluationReport:
    if embedding_provider.dimension != EMBEDDING_DIMENSION:
        raise RuntimeError("Embedding provider dimension does not match storage")
    if embedding_metadata.dimension != embedding_provider.dimension:
        raise RuntimeError("Embedding metadata dimension does not match provider")

    definitions = dataset.repositories or (
        EvaluationRepository(
            "atlas-service", dataset.corpus_relative_path, dataset.corpus_path, ""
        ),
    )
    repositories: dict[str, Repository] = {}
    owned_units: dict[str, set[UUID]] = {}
    labels: dict[str, Counter[ExpectedTarget]] = {}
    code_unit_count = 0
    for definition in definitions:
        with _evaluation_stage(definition.id, "staging"):
            repository = Repository(
                name=definition.id, source=f"fixture://{definition.id}/{uuid4().hex}"
            )
            session.add(repository)
            session.flush()
            _index_cloned_repository(
                session=session,
                repository_id=repository.id,
                cloned_repository=ClonedRepository(
                    source=repository.source, path=definition.corpus_path
                ),
                embedding_provider=embedding_provider,
            )
            units: set[UUID] = set()
            counts: Counter[ExpectedTarget] = Counter()
            for uid, path, symbol in session.execute(
                select(CodeUnit.id, File.path, CodeUnit.symbol_name)
                .join(File, CodeUnit.file_id == File.id)
                .where(File.repository_id == repository.id)
            ):
                units.add(uid)
                counts[ExpectedTarget(path, None)] += 1
                if symbol is not None:
                    counts[ExpectedTarget(path, symbol)] += 1
            labels[definition.id] = counts
            if dataset.version == 1:
                file_count = session.scalar(
                    select(func.count())
                    .select_from(File)
                    .where(File.repository_id == repository.id)
                )
                if (
                    file_count != EXPECTED_FILE_COUNT
                    or len(units) != EXPECTED_CODE_UNIT_COUNT
                ):
                    raise RuntimeError("Legacy corpus counts changed")
            repositories[definition.id] = repository
            owned_units[definition.id] = units
            code_unit_count += len(units)

    for question in dataset.questions:
        counts = labels[question.repository_id]
        for target in question.expected_targets:
            count = counts[target]
            overlap = (
                target.symbol is not None
                and ExpectedTarget(target.path, None) in question.expected_targets
            )
            if not count or (target.symbol is not None and count != 1) or overlap:
                raise ValueError(
                    f"Invalid evidence: case={question.id} "
                    f"repository={question.repository_id} "
                    f"path={target.path!r} symbol={target.symbol!r} "
                    f"matches={count} overlap={overlap}"
                )

    query_vectors = []
    if dataset.version == 1:
        with _evaluation_stage("all-questions", "query-embedding"):
            query_vectors = embedding_provider.embed(
                [q.question for q in dataset.questions]
            )
            if len(query_vectors) != len(dataset.questions):
                raise RuntimeError("Unexpected query count")
    else:
        for question in dataset.questions:
            with _evaluation_stage(question.id, "query-embedding"):
                vectors = embedding_provider.embed([question.question])
                if len(vectors) != 1:
                    raise RuntimeError("Unexpected query count")
                query_vectors.extend(vectors)

    semantic_questions: list[QuestionMetrics] = []
    hybrid_questions: list[QuestionMetrics] = []
    reranked_questions: list[QuestionMetrics] = []
    expanded_questions: list[QuestionMetrics] = []
    scoring: list[tuple[str, str]] = []
    reranker_active = True
    for question, query_vector in zip(
        dataset.questions,
        query_vectors,
        strict=True,
    ):
        with _evaluation_stage(question.id, "semantic"):
            semantic_results = search_code_units_semantically(
                session,
                repository_id=repositories[question.repository_id].id,
                query_vector=query_vector,
                limit=RESULT_LIMIT,
                filters=None,
            )
            if any(
                r.code_unit_id not in owned_units[question.repository_id]
                for r in semantic_results
            ):
                raise _ForeignResult

        semantic_questions.append(
            evaluate_question(
                question,
                [
                    RankedIdentity(
                        path=result.path,
                        symbol_name=result.symbol_name,
                    )
                    for result in semantic_results
                ],
            )
        )

        with _evaluation_stage(question.id, "hybrid"):
            hybrid_results = search_code_units_hybrid(
                session,
                repository_id=repositories[question.repository_id].id,
                query=question.question,
                query_vector=query_vector,
                limit=RESULT_LIMIT,
                filters=None,
            )
            if any(
                r.code_unit_id not in owned_units[question.repository_id]
                for r in hybrid_results
            ):
                raise _ForeignResult

        hybrid_questions.append(
            evaluate_question(
                question,
                [
                    RankedIdentity(
                        path=result.path,
                        symbol_name=result.symbol_name,
                    )
                    for result in hybrid_results
                ],
            )
        )

        direct = _ObservedReranker(reranker)
        with _evaluation_stage(question.id, "reranked"):
            reranked_results = search_code_units_reranked(
                session,
                repository_id=repositories[question.repository_id].id,
                query=question.question,
                query_vector=query_vector,
                reranker=direct if dataset.version == 2 else reranker,
                limit=RESULT_LIMIT,
                filters=None,
            )
            if any(
                r.code_unit_id not in owned_units[question.repository_id]
                for r in reranked_results
            ):
                raise _ForeignResult

        if not reranked_results or any(
            result.rerank_score is None for result in reranked_results
        ):
            reranker_active = False
        reranked_questions.append(
            evaluate_question(
                question,
                [
                    RankedIdentity(
                        path=result.path,
                        symbol_name=result.symbol_name,
                    )
                    for result in reranked_results
                ],
            )
        )

        if dataset.version == 2:
            expanded = _ObservedReranker(reranker)
            with _evaluation_stage(question.id, "dependency_expanded"):
                evidence = search_code_units_with_dependencies(
                    session,
                    repository_id=repositories[question.repository_id].id,
                    query=question.question,
                    query_vector=query_vector,
                    reranker=expanded,
                    limit=RESULT_LIMIT,
                    filters=None,
                )
                if any(
                    item.code_unit_id not in owned_units[question.repository_id]
                    for item in evidence
                ):
                    raise _ForeignResult
            scoring.append((direct.status, expanded.status))
            expanded_questions.append(
                evaluate_question(
                    question,
                    [RankedIdentity(item.path, item.symbol_name) for item in evidence],
                )
            )

    return EvaluationReport(
        dependency_expanded=aggregate_question_metrics(expanded_questions)
        if expanded_questions
        else None,
        scoring=tuple(scoring),
        dataset=dataset,
        embedding=embedding_metadata,
        reranker=reranker_metadata,
        reranker_active=reranker_active,
        code_unit_count=code_unit_count,
        semantic=aggregate_question_metrics(semantic_questions),
        hybrid=aggregate_question_metrics(hybrid_questions),
        reranked=aggregate_question_metrics(reranked_questions),
    )


def run_evaluation(
    *,
    embedding_provider: EmbeddingProvider,
    embedding_metadata: EmbeddingMetadata,
    reranker: RerankingProvider,
    reranker_metadata: RerankerMetadata,
    database_url: str | None = None,
    dataset_path: Path = EVALUATION_DATASET_PATH,
) -> EvaluationReport:
    _validate_database_url(database_url)
    dataset = load_evaluation_dataset(dataset_path)
    with _evaluation_connection(database_url) as connection:
        with connection.begin():
            # Always roll back the staging transaction, even on success.
            try:
                with Session(connection) as session:
                    report = evaluate_retrieval(
                        session,
                        dataset=dataset,
                        embedding_provider=embedding_provider,
                        embedding_metadata=embedding_metadata,
                        reranker=reranker,
                        reranker_metadata=reranker_metadata,
                    )
            finally:
                connection.rollback()
    return report


def serialize_report(report: EvaluationReport) -> str:
    if report.dataset.version == 2:
        return _serialize_expanded_report(report)
    if report.dataset.version != 1:
        raise ValueError("Unsupported report dataset version")
    document = {
        "version": _REPORT_VERSION,
        "dataset": {
            "version": report.dataset.version,
            "name": report.dataset.name,
            "corpus_path": report.dataset.corpus_relative_path,
            "question_count": len(report.dataset.questions),
            "code_unit_count": report.code_unit_count,
        },
        "embedding": {
            "provider": report.embedding.provider,
            "model": report.embedding.model,
            "dimension": report.embedding.dimension,
            "sentence_transformers_version": (
                report.embedding.sentence_transformers_version
            ),
        },
        "reranker": {
            "provider": report.reranker.provider,
            "model": report.reranker.model,
            "active": report.reranker_active,
            "candidate_multiplier": RERANK_CANDIDATE_MULTIPLIER,
            "max_candidates": MAX_RERANK_CANDIDATES,
            "sentence_transformers_version": (
                report.reranker.sentence_transformers_version
            ),
        },
        "evaluation": {
            "k_values": list(K_VALUES),
            "result_limit": RESULT_LIMIT,
            "mrr_depth": RESULT_LIMIT,
        },
        "hybrid": {
            "rrf_k": RRF_K,
            "candidate_multiplier": CANDIDATE_MULTIPLIER,
        },
        "modes": {
            "semantic": _serialize_mode(report.semantic),
            "hybrid": _serialize_mode(report.hybrid),
            "reranked": _serialize_mode(report.reranked),
        },
    }
    return json.dumps(document, indent=2, ensure_ascii=False) + "\n"


def _validate_database_url(database_url: str | None) -> str:
    if not database_url:
        raise ValueError("An explicit disposable database URL is required")
    # Explicit host, port and dbname override their libpq defaults. A separate
    # hostaddr (including one from a service) can still redirect the connection.
    for setting in ("PGHOSTADDR", "PGSERVICE", "PGSERVICEFILE"):
        if setting in os.environ:
            raise ValueError(f"Unset {setting} before evaluation")
    try:
        parts = urlsplit(database_url)
        url = make_url(database_url)
        if (
            url.drivername in {"postgresql", "postgresql+psycopg"}
            and url.database
            and re.fullmatch(
                r"repomind_(?:day[0-9]+_)?(?:test|tests|verify|ci)(?:_[a-z0-9_]+)?",
                url.database,
            )
            and not url.query
            and not re.search(
                r"[?#\\\s\x00-\x1f\x7f]|%(?![0-9a-fA-F]{2})", database_url
            )
            and parts.path == "/" + url.database
            and parts.netloc.count("@") <= 1
            and not parts.netloc.endswith(":")
            and url.host
            and parts.hostname == url.host.lower()
            and re.fullmatch(r"[a-zA-Z0-9.:-]+", url.host)
            and parts.port == url.port
            and url.port is not None
            and url.port > 0
        ):
            return url.database
    except (ArgumentError, ValueError, UnicodeError):
        pass
    raise ValueError("Invalid disposable PostgreSQL URL")


@contextmanager
def _evaluation_connection(database_url: str | None) -> Iterator[Connection]:
    expected = _validate_database_url(database_url)
    with _evaluation_stage("database", "engine"):
        engine = create_database_engine(database_url)
    try:
        with _evaluation_stage("database", "connect"):
            connection = engine.connect()
        with connection:
            with _evaluation_stage("database", "identity"):
                if connection.scalar(text("SELECT current_database()")) != expected:
                    raise ValueError("Unexpected database")
                connection.rollback()
            yield connection
    finally:
        engine.dispose()


def _serialize_expanded_report(report: EvaluationReport) -> str:
    dataset = report.dataset
    expected = [q.id for q in dataset.questions]
    if not expected or len(set(expected)) != len(expected) or not dataset.repositories:
        raise ValueError("Invalid expanded report dataset")
    if report.dependency_expanded is None or len(report.scoring) != len(expected):
        raise ValueError("Cannot serialize incomplete evaluation")
    activation = {}
    for index, name in enumerate(("reranked", "dependency_expanded")):
        statuses = {
            qid: pair[index] for qid, pair in zip(expected, report.scoring, strict=True)
        }
        if set(statuses.values()) - {"not_attempted", "fallback", "scored"}:
            raise ValueError("Cannot serialize failed evaluation")
        activation[name] = {
            "active": all(s == "scored" for s in statuses.values()),
            "fallback_used": "fallback" in statuses.values(),
            "questions": statuses,
        }
    if activation["reranked"]["active"] != report.reranker_active:
        raise ValueError("Inconsistent reranker activation")
    modes = {
        "dependency_expanded": report.dependency_expanded,
        "semantic": report.semantic,
        "hybrid": report.hybrid,
        "reranked": report.reranked,
    }
    for mode in modes.values():
        if [q.id for q in mode.questions] != expected:
            raise ValueError("Cannot serialize incomplete evaluation")
    groups: dict[str, dict[str, object]] = {}
    for field in ("repository_id", "category"):
        groups[field] = {}
        for key in sorted({getattr(q, field) for q in dataset.questions}):
            ids = {q.id for q in dataset.questions if getattr(q, field) == key}
            groups[field][key] = {
                "question_count": len(ids),
                "modes": {
                    name: _serialize_mode(
                        aggregate_question_metrics(
                            [q for q in mode.questions if q.id in ids]
                        )
                    )
                    for name, mode in modes.items()
                },
            }
    document = {
        "version": 2,
        "activation": activation,
        "runtime": report.runtime,
        "dataset": {
            "name": dataset.name,
            "version": 2,
            "fingerprint": dataset.fingerprint,
        },
        "repositories": [
            {
                "id": r.id,
                "corpus_path": r.corpus_relative_path,
                "fingerprint": r.fingerprint,
            }
            for r in dataset.repositories
        ],
        "scheduled_questions": len(expected),
        "completed_questions": len(expected),
        "execution_mode": report.execution_mode,
        "embedding": {
            "provider": report.embedding.provider,
            "model": report.embedding.model,
            "dimension": report.embedding.dimension,
            "sentence_transformers_version": (
                report.embedding.sentence_transformers_version
            ),
        },
        "reranker": {
            "provider": report.reranker.provider,
            "model": report.reranker.model,
            "sentence_transformers_version": (
                report.reranker.sentence_transformers_version
            ),
            "active": report.reranker_active,
            "fallback_used": activation["reranked"]["fallback_used"],
        },
        "configuration": {
            "k_values": K_VALUES,
            "result_limit": RESULT_LIMIT,
            "mrr_depth": RESULT_LIMIT,
            "max_expansion_seeds": MAX_EXPANSION_SEEDS,
            "max_related_per_seed": MAX_RELATED_PER_SEED,
            "graph_allowance": min(MAX_GRAPH_ADDED_RESULTS, RESULT_LIMIT // 3),
            "rrf_k": RRF_K,
            "hybrid_candidate_multiplier": CANDIDATE_MULTIPLIER,
            "rerank_candidate_multiplier": RERANK_CANDIDATE_MULTIPLIER,
            "max_rerank_candidates": MAX_RERANK_CANDIDATES,
        },
        "questions": [
            {"id": q.id, "repository_id": q.repository_id, "category": q.category}
            for q in dataset.questions
        ],
        "modes": {name: _serialize_mode(mode) for name, mode in modes.items()},
        "groups": groups,
        "limitations": [
            "Retrieval relevance, not semantic answer correctness or claim support.",
            "Controlled providers test machinery, not model quality.",
            "Null-symbol targets match any unit in the expected file.",
            "All expected targets are required; "
            "alternative sources are not interchangeable.",
            "Inactive reranker means hybrid-order fallback or no candidates, "
            "not an active reranker measurement.",
        ],
    }
    return json.dumps(document, indent=2, ensure_ascii=False) + "\n"


def _serialize_mode(mode: RetrievalModeMetrics) -> dict[str, object]:
    return {
        "recall_at_k": _serialize_recall(mode.recall_at_k),
        "mrr": round(mode.mrr, 6),
        "questions": [
            {
                "id": question.id,
                "recall_at_k": _serialize_recall(question.recall_at_k),
                "reciprocal_rank": round(question.reciprocal_rank, 6),
                "first_relevant_rank": question.first_relevant_rank,
                "results": [
                    {
                        "rank": rank,
                        "path": result.path,
                        "symbol": result.symbol_name,
                    }
                    for rank, result in enumerate(question.results, start=1)
                ],
            }
            for question in mode.questions
        ],
    }


def _serialize_recall(recall: dict[int, float]) -> dict[str, float]:
    return {str(k): round(recall[k], 6) for k in K_VALUES}


def _load_question(value: object, *, index: int) -> EvaluationQuestion:
    question = _require_mapping(value, f"Question {index}")
    question_id = _require_string(question.get("id"), f"Question {index} ID")
    category = _require_string(question.get("category"), f"Question {index} category")
    text = _require_string(question.get("question"), f"Question {index} text")
    targets = _require_list(
        question.get("expected_targets"),
        f"Question {index} expected targets",
    )
    if not targets:
        raise ValueError(f"Question {index} expected targets must not be empty")
    expected_targets = tuple(
        _load_target(target, question_index=index, target_index=target_index)
        for target_index, target in enumerate(targets, start=1)
    )
    if category not in {"conceptual", "exact", "structural"}:
        raise ValueError("Unsupported question category")
    if not re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", question_id):
        raise ValueError("Invalid question ID")
    if len(set(expected_targets)) != len(expected_targets):
        raise ValueError("Duplicate expected targets")
    return EvaluationQuestion(
        repository_id=_require_string(
            question.get("repository_id", "atlas-service"), "Repository ID"
        ),
        id=question_id,
        category=category,
        question=text,
        expected_targets=expected_targets,
    )


def _load_target(
    value: object,
    *,
    question_index: int,
    target_index: int,
) -> ExpectedTarget:
    target = _require_mapping(
        value,
        f"Question {question_index} target {target_index}",
    )
    path = _require_string(
        target.get("path"),
        f"Question {question_index} target {target_index} path",
    )
    if (
        path.startswith("/")
        or "\\" in path
        or any(p in {"", ".", ".."} for p in path.split("/"))
    ):
        raise ValueError("Invalid target path")
    symbol = target.get("symbol")
    if symbol is not None and (not isinstance(symbol, str) or not symbol.strip()):
        raise ValueError(
            f"Question {question_index} target {target_index} symbol is invalid"
        )
    return ExpectedTarget(path=path, symbol=symbol)


def _require_mapping(value: object, label: str) -> dict[str, object]:
    if not isinstance(value, dict) or not all(isinstance(key, str) for key in value):
        raise ValueError(f"{label} must be an object")
    return {str(key): nested for key, nested in value.items()}


def _require_list(value: object, label: str) -> list[object]:
    if not isinstance(value, list):
        raise ValueError(f"{label} must be an array")
    return list(value)


def _require_string(value: object, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be a non-empty string")
    return value


def _real_embedding_metadata() -> EmbeddingMetadata:
    return EmbeddingMetadata(
        provider=SentenceTransformerEmbeddingProvider.__name__,
        model=DEFAULT_MODEL_NAME,
        dimension=EMBEDDING_DIMENSION,
        sentence_transformers_version=package_version("sentence-transformers"),
    )


def _run_real_evaluation(*, database_url: str, dataset_path: Path) -> EvaluationReport:
    _validate_database_url(database_url)
    if any(os.getenv(key) != "1" for key in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE")):
        raise ValueError(
            "Real evaluation requires offline model flags and cached models"
        )
    embedding_provider = SentenceTransformerEmbeddingProvider()
    reranker = CrossEncoderRerankingProvider()
    report = run_evaluation(
        database_url=database_url,
        dataset_path=dataset_path,
        embedding_provider=embedding_provider,
        embedding_metadata=_real_embedding_metadata(),
        reranker=reranker,
        reranker_metadata=RerankerMetadata(
            provider=type(reranker).__name__,
            model=reranker.model_name,
            sentence_transformers_version=package_version("sentence-transformers"),
        ),
    )

    from dataclasses import replace

    if report.dataset.version == 1:
        return replace(report, execution_mode="real-local")

    def provenance(model: object) -> dict[str, str | None]:
        revision = getattr(getattr(model, "config", None), "_commit_hash", None)
        return {
            "revision": revision
            if isinstance(revision, str) and re.fullmatch("[0-9a-f]{40}", revision)
            else None,
            "device": str(getattr(model, "device", "unknown")),
        }

    return replace(
        report,
        execution_mode="real-local",
        runtime={
            "python": platform.python_version(),
            "os": platform.system(),
            "os_release": platform.release(),
            "architecture": platform.machine(),
            "packages": {
                name: package_version(name)
                for name in (
                    "torch",
                    "transformers",
                    "sentence-transformers",
                    "sqlalchemy",
                    "psycopg",
                    "pgvector",
                )
            },
            "embedding": provenance(embedding_provider._model),
            "reranker": provenance(reranker._model),
        },
    )


def _write_baseline(report: EvaluationReport) -> None:
    _validate_baseline_report(report)
    BASELINE_PATH.write_text(serialize_report(report), encoding="utf-8")


def _print_summary(report: EvaluationReport) -> None:
    if report.dependency_expanded is not None:
        for index, name in enumerate(("reranked", "dependency_expanded")):
            counts = Counter(pair[index] for pair in report.scoring)
            print(
                f"{name} scoring: {dict(counts)}",
                file=sys.stderr,
            )
    for name, mode in (("semantic", report.semantic), ("hybrid", report.hybrid)):
        recall = " ".join(f"Recall@{k}={mode.recall_at_k[k]:.6f}" for k in K_VALUES)
        print(f"{name}: {recall} MRR={mode.mrr:.6f}", file=sys.stderr)
    if report.dependency_expanded and all(
        pair[1] == "scored" for pair in report.scoring
    ):
        mode = report.dependency_expanded
        recall = " ".join(f"Recall@{k}={mode.recall_at_k[k]:.6f}" for k in K_VALUES)
        print(f"dependency_expanded: {recall} MRR={mode.mrr:.6f}", file=sys.stderr)
    if report.reranker_active:
        recall = " ".join(
            f"Recall@{k}={report.reranked.recall_at_k[k]:.6f}" for k in K_VALUES
        )
        print(f"reranked: {recall} MRR={report.reranked.mrr:.6f}", file=sys.stderr)
    elif report.dependency_expanded:
        print(
            "reranked: unavailable; hybrid-order fallback or no candidates",
            file=sys.stderr,
        )
    else:
        print("reranked: unavailable; hybrid-order fallback used", file=sys.stderr)


def _validate_baseline_report(report: EvaluationReport) -> None:
    if report.dataset.version != 1 or report.dataset.name != "atlas-service":
        raise RuntimeError("Historical baseline requires legacy dataset/report version")
    if not report.reranker_active:
        raise RuntimeError("Cannot write baseline because reranker fallback was used")
    for name, mode in (("semantic", report.semantic), ("hybrid", report.hybrid)):
        if (
            mode.recall_at_k != _EXPECTED_CONTROL_RECALL
            or mode.mrr != _EXPECTED_CONTROL_MRR
        ):
            raise RuntimeError(f"Cannot write baseline because {name} control changed")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate RepoMind retrieval")
    parser.add_argument(
        "--write-baseline",
        action="store_true",
        help="write the deterministic retrieval baseline JSON",
    )
    parser.add_argument(
        "--real", action="store_true", help="opt in to cached local models"
    )
    parser.add_argument(
        "--database-url", required=True, help="explicit disposable PostgreSQL URL"
    )
    parser.add_argument("--dataset", choices=("legacy", "expanded"), default="legacy")
    arguments = parser.parse_args(argv)
    if not arguments.real:
        parser.error("--real is required; ordinary tests inject controlled providers")
    if arguments.write_baseline and arguments.dataset != "legacy":
        parser.error("--write-baseline requires the legacy dataset")
    report = _run_real_evaluation(
        database_url=arguments.database_url,
        dataset_path=EVALUATION_DATASET_PATH
        if arguments.dataset == "legacy"
        else EXPANDED_DATASET_PATH,
    )
    _print_summary(report)
    if arguments.write_baseline:
        _write_baseline(report)
        print(
            f"Wrote baseline: {BASELINE_PATH.relative_to(_PROJECT_ROOT)}",
            file=sys.stderr,
        )
    print(serialize_report(report), end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
