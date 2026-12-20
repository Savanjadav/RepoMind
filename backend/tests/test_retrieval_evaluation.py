import hashlib
import json
import os
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

import pytest
from sqlalchemy import func, select
from sqlalchemy.orm import Session

import app.retrieval_evaluation as evaluation_module
from app.models.code_unit import EMBEDDING_DIMENSION, CodeUnit
from app.models.file import File
from app.models.repository import Repository
from app.retrieval_evaluation import (
    K_VALUES,
    EmbeddingMetadata,
    EvaluationDataset,
    EvaluationQuestion,
    EvaluationReport,
    ExpectedTarget,
    QuestionMetrics,
    RankedIdentity,
    RerankerMetadata,
    RetrievalModeMetrics,
    aggregate_question_metrics,
    evaluate_question,
    load_evaluation_dataset,
    recall_at_k,
    reciprocal_rank,
    run_evaluation,
    serialize_report,
    target_matches_result,
)

DATABASE_URL = os.getenv("DATABASE_URL")


def _identity(path: str, symbol: str | None) -> RankedIdentity:
    return RankedIdentity(path=path, symbol_name=symbol)


def _target(path: str, symbol: str | None) -> ExpectedTarget:
    return ExpectedTarget(path=path, symbol=symbol)


def _question(*targets: ExpectedTarget) -> EvaluationQuestion:
    return EvaluationQuestion(
        id="test-question",
        category="conceptual",
        question="How does the feature work?",
        expected_targets=targets,
    )


@pytest.mark.parametrize(
    ("target", "result", "matches"),
    [
        (_target("src/auth.py", "login"), _identity("src/auth.py", "login"), True),
        (_target("src/auth.py", "login"), _identity("src/api.py", "login"), False),
        (_target("src/auth.py", "login"), _identity("src/auth.py", "logout"), False),
        (_target("README.md", None), _identity("README.md", "Overview"), True),
        (_target("README.md", None), _identity("docs/README.md", None), False),
    ],
)
def test_target_matching_is_exact(
    target: ExpectedTarget,
    result: RankedIdentity,
    matches: bool,
) -> None:
    assert target_matches_result(target, result) is matches


def test_recall_at_k_handles_partial_full_and_truncated_results() -> None:
    expected = (_target("a.py", "a"), _target("b.py", "b"))
    results = (
        _identity("x.py", "x"),
        _identity("a.py", "a"),
        _identity("y.py", "y"),
        _identity("b.py", "b"),
    )

    assert recall_at_k(expected, results, 1) == 0.0
    assert recall_at_k(expected, results, 3) == 0.5
    assert recall_at_k(expected, results, 5) == 1.0
    assert recall_at_k(expected, results, 10) == 1.0


def test_recall_at_k_handles_found_absent_and_duplicate_results() -> None:
    expected = (_target("a.py", "a"), _target("b.py", "b"))

    assert recall_at_k(expected, [_identity("a.py", "a")], 1) == 0.5
    assert recall_at_k(expected, [_identity("x.py", "x")], 1) == 0.0
    assert (
        recall_at_k(
            expected,
            [_identity("a.py", "a"), _identity("a.py", "a")],
            10,
        )
        == 0.5
    )


def test_recall_requires_expected_targets_and_positive_k() -> None:
    with pytest.raises(ValueError, match="Expected targets must not be empty"):
        recall_at_k([], [], 1)
    with pytest.raises(ValueError, match="K must be a positive integer"):
        recall_at_k([_target("a.py", "a")], [], 0)


def test_reciprocal_rank_uses_earliest_relevant_result() -> None:
    expected = (_target("a.py", "a"), _target("b.py", "b"))

    assert reciprocal_rank(expected, [_identity("a.py", "a")]) == 1.0
    assert (
        reciprocal_rank(
            expected,
            [_identity("x.py", "x"), _identity("b.py", "b")],
        )
        == 0.5
    )
    assert reciprocal_rank(expected, [_identity("x.py", "x")]) == 0.0
    assert (
        reciprocal_rank(
            expected,
            [
                _identity("x.py", "x"),
                _identity("b.py", "b"),
                _identity("a.py", "a"),
            ],
        )
        == 0.5
    )


def test_question_metrics_use_one_based_first_relevant_rank() -> None:
    metrics = evaluate_question(
        _question(_target("target.py", "target")),
        [_identity("other.py", "other"), _identity("target.py", "target")],
    )

    assert metrics.first_relevant_rank == 2
    assert metrics.reciprocal_rank == 0.5
    assert metrics.recall_at_k == {1: 0.0, 3: 1.0, 5: 1.0, 10: 1.0}


def test_aggregation_macro_averages_questions() -> None:
    first = QuestionMetrics(
        id="first",
        recall_at_k={1: 1.0, 3: 1.0, 5: 1.0, 10: 1.0},
        reciprocal_rank=1.0,
        first_relevant_rank=1,
        results=(),
    )
    second = QuestionMetrics(
        id="second",
        recall_at_k={1: 0.0, 3: 0.5, 5: 0.5, 10: 1.0},
        reciprocal_rank=0.25,
        first_relevant_rank=4,
        results=(),
    )

    aggregate = aggregate_question_metrics([first, second])

    assert aggregate.recall_at_k == {1: 0.5, 3: 0.75, 5: 0.75, 10: 1.0}
    assert aggregate.mrr == 0.625


def test_committed_dataset_loads_defensively() -> None:
    dataset = load_evaluation_dataset()

    assert dataset.version == 1
    assert dataset.name == "atlas-service"
    assert dataset.corpus_path.is_dir()
    assert len(dataset.questions) == 10
    assert all(question.expected_targets for question in dataset.questions)


def _sample_report(
    *,
    controls: bool = False,
    reranker_active: bool = True,
) -> EvaluationReport:
    dataset = EvaluationDataset(
        version=1,
        name="atlas-service",
        corpus_relative_path="backend/tests/fixtures/retrieval_evaluation/corpus",
        corpus_path=Path("corpus"),
        questions=(_question(_target("target.py", "target")),),
    )
    question = QuestionMetrics(
        id="test-question",
        recall_at_k={1: 1 / 3, 3: 2 / 3, 5: 1.0, 10: 1.0},
        reciprocal_rank=1 / 3,
        first_relevant_rank=3,
        results=(_identity("target.py", "target"),),
    )
    mode = RetrievalModeMetrics(
        recall_at_k=(
            {1: 0.6, 3: 0.95, 5: 1.0, 10: 1.0}
            if controls
            else dict(question.recall_at_k)
        ),
        mrr=0.8 if controls else question.reciprocal_rank,
        questions=(question,),
    )
    return EvaluationReport(
        dataset=dataset,
        embedding=EmbeddingMetadata(
            provider="FakeEmbeddingProvider",
            model="fake-model",
            dimension=EMBEDDING_DIMENSION,
            sentence_transformers_version="test-version",
        ),
        reranker=RerankerMetadata(
            provider="FakeReranker",
            model="fake-reranker",
            sentence_transformers_version="test-version",
        ),
        reranker_active=reranker_active,
        code_unit_count=15,
        semantic=mode,
        hybrid=mode,
        reranked=mode,
    )


def test_report_serialization_is_deterministic_and_rounded() -> None:
    first = serialize_report(_sample_report())
    second = serialize_report(_sample_report())
    document = json.loads(first)

    assert first == second
    assert first.endswith("\n")
    assert document["modes"]["semantic"]["mrr"] == 0.333333
    assert document["modes"]["semantic"]["recall_at_k"] == {
        "1": 0.333333,
        "3": 0.666667,
        "5": 1.0,
        "10": 1.0,
    }
    assert set(document["modes"]) == {"semantic", "hybrid", "reranked"}
    assert document["reranker"] == {
        "provider": "FakeReranker",
        "model": "fake-reranker",
        "active": True,
        "candidate_multiplier": 2,
        "max_candidates": 100,
        "sentence_transformers_version": "test-version",
    }


def test_normal_cli_run_does_not_write_baseline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    writes: list[EvaluationReport] = []
    monkeypatch.setattr(
        evaluation_module, "_run_real_evaluation", lambda **kwargs: _sample_report()
    )
    monkeypatch.setattr(evaluation_module, "_print_summary", lambda report: None)
    monkeypatch.setattr(evaluation_module, "_write_baseline", writes.append)

    assert (
        evaluation_module.main(
            ["--real", "--database-url", "postgresql://localhost:5432/repomind_test"]
        )
        == 0
    )
    assert writes == []


def test_write_flag_is_the_only_cli_path_that_writes_baseline(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    baseline_path = tmp_path / "baseline.json"
    monkeypatch.setattr(evaluation_module, "BASELINE_PATH", baseline_path)
    monkeypatch.setattr(evaluation_module, "_PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(
        evaluation_module,
        "_run_real_evaluation",
        lambda **kwargs: _sample_report(controls=True),
    )
    monkeypatch.setattr(evaluation_module, "_print_summary", lambda report: None)

    assert (
        evaluation_module.main(
            [
                "--real",
                "--database-url",
                "postgresql://localhost:5432/repomind_test",
                "--write-baseline",
            ]
        )
        == 0
    )
    assert baseline_path.read_text(encoding="utf-8") == serialize_report(
        _sample_report(controls=True)
    )


def test_unavailable_reranker_cannot_overwrite_baseline(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    baseline_path = tmp_path / "baseline.json"
    baseline_path.write_text("known-good\n", encoding="utf-8")
    monkeypatch.setattr(evaluation_module, "BASELINE_PATH", baseline_path)

    with pytest.raises(RuntimeError, match="fallback was used"):
        evaluation_module._write_baseline(
            _sample_report(controls=True, reranker_active=False)
        )

    assert baseline_path.read_text(encoding="utf-8") == "known-good\n"


def test_changed_control_cannot_overwrite_baseline(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    baseline_path = tmp_path / "baseline.json"
    baseline_path.write_text("known-good\n", encoding="utf-8")
    monkeypatch.setattr(evaluation_module, "BASELINE_PATH", baseline_path)

    with pytest.raises(RuntimeError, match="semantic control changed"):
        evaluation_module._write_baseline(_sample_report())

    assert baseline_path.read_text(encoding="utf-8") == "known-good\n"


def test_fallback_summary_does_not_report_reranked_metrics(
    capsys: pytest.CaptureFixture[str],
) -> None:
    evaluation_module._print_summary(_sample_report(reranker_active=False))

    output = capsys.readouterr().err
    assert "semantic: Recall@1=" in output
    assert "hybrid: Recall@1=" in output
    assert "reranked: unavailable; hybrid-order fallback used" in output
    assert "reranked: Recall@1=" not in output


class FakeEmbeddingProvider:
    def __init__(self) -> None:
        self.batches: list[tuple[str, ...]] = []

    @property
    def dimension(self) -> int:
        return EMBEDDING_DIMENSION

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        batch = tuple(texts)
        self.batches.append(batch)
        return [_vector_for_text(text) for text in batch]


class FakeReranker:
    def __init__(self) -> None:
        self.calls: list[tuple[str, tuple[str, ...]]] = []

    @property
    def model_name(self) -> str:
        return "deterministic-test-reranker"

    def score(self, query: str, documents: Sequence[str]) -> list[float]:
        document_batch = tuple(documents)
        self.calls.append((query, document_batch))
        return [float(len(document_batch) - index) for index in range(len(documents))]


def _vector_for_text(text: str) -> list[float]:
    digest = hashlib.sha256(text.encode("utf-8")).digest()
    return [
        (digest[index % len(digest)] + 1) / 256 for index in range(EMBEDDING_DIMENSION)
    ]


def _database_counts(database_url: str) -> tuple[int, int, int]:
    with evaluation_module._evaluation_connection(database_url) as connection:
        with Session(connection) as session:
            repository_count = session.scalar(
                select(func.count()).select_from(Repository)
            )
            file_count = session.scalar(select(func.count()).select_from(File))
            code_unit_count = session.scalar(select(func.count()).select_from(CodeUnit))
            assert repository_count is not None
            assert file_count is not None
            assert code_unit_count is not None
            return repository_count, file_count, code_unit_count


@pytest.mark.skipif(DATABASE_URL is None, reason="DATABASE_URL is not configured")
def test_real_staging_and_retrieval_are_isolated() -> None:
    assert DATABASE_URL is not None
    provider = FakeEmbeddingProvider()
    reranker = FakeReranker()
    metadata = EmbeddingMetadata(
        provider=type(provider).__name__,
        model="deterministic-test-vectors",
        dimension=provider.dimension,
        sentence_transformers_version="not-used",
    )
    reranker_metadata = RerankerMetadata(
        provider=type(reranker).__name__,
        model=reranker.model_name,
        sentence_transformers_version="not-used",
    )
    counts_before = _database_counts(DATABASE_URL)
    baseline_before = (
        evaluation_module.BASELINE_PATH.read_bytes()
        if evaluation_module.BASELINE_PATH.exists()
        else None
    )

    report = run_evaluation(
        embedding_provider=provider,
        embedding_metadata=metadata,
        reranker=reranker,
        reranker_metadata=reranker_metadata,
        database_url=DATABASE_URL,
    )

    assert report.code_unit_count == 15
    assert len(report.dataset.questions) == 10
    assert len(report.semantic.questions) == 10
    assert len(report.hybrid.questions) == 10
    assert len(report.reranked.questions) == 10
    assert report.reranker_active is True
    assert set(K_VALUES) == set(report.semantic.recall_at_k)
    assert set(K_VALUES) == set(report.hybrid.recall_at_k)
    assert set(K_VALUES) == set(report.reranked.recall_at_k)
    assert [len(batch) for batch in provider.batches] == [15, 10]
    assert [query for query, _ in reranker.calls] == [
        question.question for question in report.dataset.questions
    ]
    assert len(reranker.calls) == 10
    assert all(documents for _, documents in reranker.calls)
    assert _database_counts(DATABASE_URL) == counts_before
    baseline_after = (
        evaluation_module.BASELINE_PATH.read_bytes()
        if evaluation_module.BASELINE_PATH.exists()
        else None
    )
    assert baseline_after == baseline_before


def _expanded_document() -> dict[str, object]:
    return json.loads(evaluation_module.EXPANDED_DATASET_PATH.read_text())


@pytest.mark.parametrize(
    "mutation",
    [
        "version",
        "boolean-version",
        "empty-repositories",
        "duplicate-repositories",
        "empty-questions",
        "duplicate-questions",
        "unknown-repository",
        "missing-repository",
        "category",
        "empty-text",
        "empty-targets",
        "duplicate-targets",
        "target-traversal",
        "target-absolute",
        "corpus-traversal",
        "corpus-absolute",
        "unapproved-corpus",
        "invalid-symbol",
    ],
)
def test_expanded_dataset_rejects_invalid_input(tmp_path: Path, mutation: str) -> None:
    document = json.loads(evaluation_module.EXPANDED_DATASET_PATH.read_text())
    q = document["questions"][0]
    repo = document["repositories"][0]
    if mutation == "version":
        document["version"] = 3
    elif mutation == "boolean-version":
        document["version"] = True
    elif mutation == "empty-repositories":
        document["repositories"] = []
    elif mutation == "duplicate-repositories":
        document["repositories"].append(repo)
    elif mutation == "empty-questions":
        document["questions"] = []
    elif mutation == "duplicate-questions":
        document["questions"].append(q)
    elif mutation == "unknown-repository":
        q["repository_id"] = "missing"
    elif mutation == "missing-repository":
        del q["repository_id"]
    elif mutation == "category":
        q["category"] = "unsupported"
    elif mutation == "empty-text":
        q["question"] = "  "
    elif mutation == "empty-targets":
        q["expected_targets"] = []
    elif mutation == "duplicate-targets":
        q["expected_targets"].append(q["expected_targets"][0])
    elif mutation == "target-traversal":
        q["expected_targets"][0]["path"] = "../secret"
    elif mutation == "target-absolute":
        q["expected_targets"][0]["path"] = "/secret"
    elif mutation == "corpus-traversal":
        repo["path"] += "/../corpus"
    elif mutation == "corpus-absolute":
        repo["path"] = str(evaluation_module.EVALUATION_ROOT / "corpus")
    elif mutation == "unapproved-corpus":
        repo["path"] = "backend/app"
    elif mutation == "invalid-symbol":
        q["expected_targets"][0]["symbol"] = " "
    path = tmp_path / "dataset.json"
    path.write_text(json.dumps(document))
    with pytest.raises(ValueError):
        load_evaluation_dataset(path)


def test_fingerprints_are_canonical_and_content_sensitive(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import shutil

    original = load_evaluation_dataset(evaluation_module.EXPANDED_DATASET_PATH)
    path = tmp_path / "dataset.json"
    document = _expanded_document()
    path.write_text(json.dumps(document, sort_keys=True))
    assert load_evaluation_dataset(path).fingerprint == original.fingerprint
    for repo in original.repositories:
        destination = tmp_path / repo.corpus_relative_path
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(repo.corpus_path, destination)
    monkeypatch.setattr(evaluation_module, "_PROJECT_ROOT", tmp_path)
    copied = load_evaluation_dataset(path)
    assert [r.fingerprint for r in copied.repositories] == [
        r.fingerprint for r in original.repositories
    ]
    source = copied.repositories[1].corpus_path / "README.md"
    source.write_text(source.read_text() + "\nNew fact.\n")
    changed = load_evaluation_dataset(path)
    assert changed.repositories[1].fingerprint != copied.repositories[1].fingerprint
    assert changed.repositories[0].fingerprint == copied.repositories[0].fingerprint
    document["name"] = "changed"
    path.write_text(json.dumps(document))
    assert load_evaluation_dataset(path).fingerprint != original.fingerprint
    source.unlink()
    source.symlink_to(tmp_path / "dataset.json")
    with pytest.raises(ValueError, match="symlink"):
        load_evaluation_dataset(path)


@pytest.mark.parametrize(
    "url",
    [
        None,
        "",
        "postgresql://localhost:5432/repomind",
        "sqlite://",
        "postgresql://localhost:5432/production",
        "postgresql://localhost:bad/repomind_test",
        "postgresql://localhost:99999/repomind_test",
        "postgresql://:5432/repomind_test",
        "postgresql://localhost/repomind_test",
        "postgresql://localhost:0/repomind_test",
        "postgresql://first,second:5432/repomind_test",
        "not a URL",
    ],
)
def test_evaluation_requires_explicit_test_database(url: str | None) -> None:
    with pytest.raises(ValueError):
        evaluation_module._validate_database_url(url)


def _expanded_sample() -> EvaluationReport:
    from dataclasses import replace

    dataset = load_evaluation_dataset(evaluation_module.EXPANDED_DATASET_PATH)
    # Alternate perfect and missing answers; every group's denominator is observable.
    metrics = tuple(
        evaluate_question(
            q,
            [RankedIdentity(t.path, t.symbol) for t in q.expected_targets]
            if i % 2 == 0
            else [],
        )
        for i, q in enumerate(dataset.questions)
    )
    mode = aggregate_question_metrics(metrics)
    return replace(
        _sample_report(),
        dataset=dataset,
        semantic=mode,
        hybrid=mode,
        reranked=mode,
        dependency_expanded=mode,
        scoring=(("scored", "scored"),) * len(metrics),
    )


def test_expanded_report_grouping_completion_and_provenance() -> None:
    report = _expanded_sample()
    raw = serialize_report(report)
    assert raw == serialize_report(report)
    doc = json.loads(raw)
    assert doc["version"] == 2
    assert doc["scheduled_questions"] == doc["completed_questions"] == 24
    assert doc["execution_mode"] == "controlled"
    assert doc["modes"]["semantic"]["mrr"] == 0.5
    for field in ("repository_id", "category"):
        for key, group in doc["groups"][field].items():
            selected = [
                i
                for i, q in enumerate(report.dataset.questions)
                if getattr(q, field) == key
            ]
            assert group["question_count"] == len(selected)
            assert group["modes"]["semantic"]["mrr"] == round(
                sum(i % 2 == 0 for i in selected) / len(selected), 6
            )
    assert len(doc["repositories"]) == 2
    assert all(len(r["fingerprint"]) == 64 for r in doc["repositories"])
    assert "postgresql://" not in raw


def test_expanded_report_rejects_incomplete_and_protects_baseline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from dataclasses import replace

    report = _expanded_sample()
    bad = replace(
        report,
        semantic=replace(report.semantic, questions=report.semantic.questions[:-1]),
    )
    with pytest.raises(ValueError, match="incomplete"):
        serialize_report(bad)
    target = tmp_path / "baseline.json"
    target.write_text("historical")
    monkeypatch.setattr(evaluation_module, "BASELINE_PATH", target)
    with pytest.raises(RuntimeError, match="legacy"):
        evaluation_module._write_baseline(report)
    assert target.read_text() == "historical"
    doc = json.loads(
        serialize_report(
            replace(
                report, reranker_active=False, scoring=(("fallback", "scored"),) * 24
            )
        )
    )
    assert doc["reranker"]["active"] is False
    assert doc["reranker"]["fallback_used"] is True


def test_cli_requires_opt_in_and_rejects_expanded_baseline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def forbidden(**kwargs: object) -> EvaluationReport:
        raise AssertionError("provider must not be acquired")

    monkeypatch.setattr(evaluation_module, "_run_real_evaluation", forbidden)
    for args in (
        [],
        ["--database-url", "postgresql://localhost:5432/repomind_test"],
        [
            "--real",
            "--database-url",
            "postgresql://localhost:5432/repomind_test",
            "--dataset",
            "expanded",
            "--write-baseline",
        ],
    ):
        with pytest.raises(SystemExit):
            evaluation_module.main(args)


def _run_expanded(provider: FakeEmbeddingProvider | None = None) -> EvaluationReport:
    assert DATABASE_URL is not None
    provider = provider or FakeEmbeddingProvider()
    return run_evaluation(
        embedding_provider=provider,
        embedding_metadata=EmbeddingMetadata(
            type(provider).__name__,
            "deterministic-test-vectors",
            provider.dimension,
            "not-used",
        ),
        reranker=FakeReranker(),
        reranker_metadata=RerankerMetadata(
            "FakeReranker", "deterministic-test-reranker", "not-used"
        ),
        database_url=DATABASE_URL,
        dataset_path=evaluation_module.EXPANDED_DATASET_PATH,
    )


@pytest.mark.skipif(DATABASE_URL is None, reason="DATABASE_URL is not configured")
@pytest.mark.usefixtures("unrelated_snapshot")
def test_expanded_real_retrieval_is_scoped_and_rolled_back(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert DATABASE_URL is not None
    before = _database_counts(DATABASE_URL)
    vectors: dict[str, list[object]] = {}
    observed: dict[str, set[object]] = {
        mode: set()
        for mode in ("semantic", "hybrid", "reranked", "dependency_expanded")
    }
    for mode, name in (
        ("semantic", "search_code_units_semantically"),
        ("hybrid", "search_code_units_hybrid"),
        ("reranked", "search_code_units_reranked"),
        ("dependency_expanded", "search_code_units_with_dependencies"),
    ):
        original = getattr(evaluation_module, name)

        def checked(session: Session, *, _original=original, _mode=mode, **kwargs):
            requested = kwargs["repository_id"]
            observed[_mode].add(requested)
            assert kwargs["limit"] == 10 and kwargs["filters"] is None
            vectors.setdefault(_mode, []).append(kwargs["query_vector"])
            results = _original(session, **kwargs)
            assert results
            for r in results:
                assert (
                    session.scalar(
                        select(File.repository_id).where(File.id == r.file_id)
                    )
                    == requested
                )
            return results

        monkeypatch.setattr(evaluation_module, name, checked)
    report = _run_expanded()
    assert report.scoring == (("scored", "scored"),) * 24
    assert all(len(items) == 24 for items in vectors.values())
    assert all(
        len({id(v) for v in batch}) == 1
        for batch in zip(*vectors.values(), strict=True)
    )
    assert all(len(ids) == 2 for ids in observed.values())
    assert len(report.semantic.questions) == 24
    assert _database_counts(DATABASE_URL) == before
    assert json.loads(serialize_report(report))["completed_questions"] == 24


@pytest.mark.skipif(DATABASE_URL is None, reason="DATABASE_URL is not configured")
@pytest.mark.parametrize(
    "stage",
    [
        "staging",
        "query-embedding",
        "semantic",
        "hybrid",
        "reranked",
        "dependency_expanded",
        "contamination",
        "expanded-contamination",
    ],
)
@pytest.mark.usefixtures("unrelated_snapshot")
def test_expanded_failure_rolls_back_and_never_scores_foreign_results(
    monkeypatch: pytest.MonkeyPatch, stage: str
) -> None:
    assert DATABASE_URL is not None
    before = _database_counts(DATABASE_URL)
    secret = "DO-NOT-REPORT-provider-secret"

    def fail(*args: object, **kwargs: object) -> None:
        raise RuntimeError(secret)

    provider = FakeEmbeddingProvider()
    injected = []
    if stage == "staging":
        original = evaluation_module._index_cloned_repository

        def stage_then_fail(**kwargs):
            original(**kwargs)
            fail()

        monkeypatch.setattr(
            evaluation_module, "_index_cloned_repository", stage_then_fail
        )
    elif stage == "query-embedding":
        original_embed = provider.embed

        def embed(texts: Sequence[str]) -> list[list[float]]:
            if len(texts) == 1:
                raise RuntimeError(secret)
            return original_embed(texts)

        monkeypatch.setattr(provider, "embed", embed)
    elif stage in ("contamination", "expanded-contamination"):
        original_search = evaluation_module.search_code_units_semantically

        def foreign(session: Session, **kwargs):
            foreign_id = session.scalar(
                select(Repository.id).where(
                    Repository.id != kwargs["repository_id"],
                    Repository.source.like("fixture://parcel-service/%"),
                )
            )
            assert foreign_id is not None
            intended = kwargs["repository_id"]
            kwargs["repository_id"] = foreign_id
            kwargs.pop("query", None)
            kwargs.pop("reranker", None)
            results = original_search(session, **kwargs)
            # Force the exact colliding path/symbol into the wrong-repository response.
            candidates = original_search(session, **dict(kwargs, limit=100))
            collision = next(
                r
                for r in candidates
                if r.path == "README.md" and r.symbol_name == "Background jobs"
            )
            pair = (collision.path, collision.symbol_name)
            owner = session.scalar(
                select(File.repository_id).where(File.id == collision.file_id)
            )
            local = session.scalar(
                select(CodeUnit.id)
                .join(File)
                .where(
                    File.repository_id == intended,
                    File.path == collision.path,
                    CodeUnit.symbol_name == collision.symbol_name,
                )
            )
            injected.append((intended, foreign_id, owner, pair, local))
            return [collision, *results]

        monkeypatch.setattr(
            evaluation_module,
            "search_code_units_semantically"
            if stage == "contamination"
            else "search_code_units_with_dependencies",
            foreign,
        )
    else:
        name = {
            "semantic": "search_code_units_semantically",
            "hybrid": "search_code_units_hybrid",
            "reranked": "search_code_units_reranked",
            "dependency_expanded": "search_code_units_with_dependencies",
        }[stage]
        monkeypatch.setattr(evaluation_module, name, fail)
    with pytest.raises(
        RuntimeError, match="Evaluation failed: case=.* stage="
    ) as error:
        _run_expanded(provider)
    if stage in ("contamination", "expanded-contamination"):
        [(intended, foreign_id, owner, pair, local)] = injected
        assert intended != foreign_id == owner and local is not None
        assert pair == ("README.md", "Background jobs")
        assert isinstance(error.value, evaluation_module._ForeignResult)
        expected_stage = (
            "semantic" if stage == "contamination" else "dependency_expanded"
        )
        assert f"stage={expected_stage} foreign repository result" in str(error.value)
    assert secret not in str(error.value)
    assert _database_counts(DATABASE_URL) == before


@pytest.fixture
def unrelated_snapshot():
    from uuid import uuid4

    from sqlalchemy import delete

    with evaluation_module._evaluation_connection(DATABASE_URL) as connection:
        token = uuid4()
        try:
            with Session(connection) as session:
                repository = Repository(
                    id=token,
                    name="unrelated-sentinel",
                    source=f"fixture://sentinel/{token}",
                )
                file = File(
                    repository=repository, path="README.md", content_hash="a" * 64
                )
                unit = CodeUnit(
                    file=file,
                    kind="document",
                    language="documentation",
                    content="sentinel",
                    start_line=1,
                    end_line=1,
                    symbol_name="Background jobs",
                    embedding=[1.0] * 384,
                )
                session.add(repository)
                session.add(file)
                session.add(unit)
                session.commit()
                fid, uid = file.id, unit.id
            yield
            with Session(connection) as session:
                persisted_repo = session.get(Repository, token)
                persisted_file = session.get(File, fid)
                persisted_unit = session.get(CodeUnit, uid)
                assert persisted_repo and persisted_repo.name == "unrelated-sentinel"
                assert persisted_repo.index_generation == 0
                assert persisted_file and persisted_file.content_hash == "a" * 64
                assert persisted_unit and persisted_unit.content == "sentinel"
                assert persisted_unit.embedding is not None
                assert list(persisted_unit.embedding) == [1.0] * 384
        finally:
            connection.rollback()
            with connection.begin():
                connection.execute(delete(Repository).where(Repository.id == token))


@pytest.fixture
def isolated_destination(monkeypatch: pytest.MonkeyPatch) -> None:
    # Only for offline probes. Never clear safety checks for real connections.
    for key in (
        "PGHOSTADDR",
        "PGSERVICE",
        "PGSERVICEFILE",
        "PGSYSCONFDIR",
        "PGHOST",
        "PGPORT",
        "PGDATABASE",
    ):
        monkeypatch.delenv(key, raising=False)


@pytest.mark.usefixtures("isolated_destination")
@pytest.mark.parametrize("entry", ["sentinel", "counts", "legacy", "expanded"])
@pytest.mark.parametrize("key", ["PGHOSTADDR", "PGSERVICE", "PGSERVICEFILE", "PGPORT"])
def test_inherited_destination_rejected_before_engine(
    monkeypatch: pytest.MonkeyPatch, entry: str, key: str
) -> None:
    from unittest.mock import Mock

    monkeypatch.setenv(key, "6543" if key == "PGPORT" else "private-setting")
    port = "" if key == "PGPORT" else ":5432"
    url = f"postgresql+psycopg://user:private@localhost{port}/repomind_test"
    engine, session = Mock(), Mock()
    monkeypatch.setattr(evaluation_module, "create_database_engine", engine)
    monkeypatch.setattr(evaluation_module, "Session", session)
    monkeypatch.setitem(globals(), "Session", session)
    with pytest.raises(ValueError) as exc:
        _guard_probe(entry, url, monkeypatch)
    engine.assert_not_called()
    session.assert_not_called()
    assert "private" not in str(exc.value)
    assert "6543" not in str(exc.value)
    assert url not in str(exc.value)


@pytest.mark.usefixtures("isolated_destination")
def test_explicit_destination_overrides_driver_defaults(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from psycopg._conninfo_attempts import conninfo_attempts

    monkeypatch.setenv("PGHOST", "other")
    monkeypatch.setenv("PGPORT", "6543")
    monkeypatch.setenv("PGDATABASE", "other")
    # A search directory alone does not select a service.
    monkeypatch.setenv("PGSYSCONFDIR", "/unused")
    url = "postgresql+psycopg://127.0.0.1:5432/repomind_day52_ci"
    assert evaluation_module._validate_database_url(url) == "repomind_day52_ci"
    engine = evaluation_module.create_database_engine(url)
    try:
        _, params = engine.dialect.create_connect_args(engine.url)
        [attempt] = conninfo_attempts(dict(params))
        assert attempt["host"] == attempt["hostaddr"] == "127.0.0.1"
        assert str(attempt["port"]) == "5432"
        assert attempt["dbname"] == "repomind_day52_ci"
    finally:
        engine.dispose()


@pytest.mark.usefixtures("isolated_destination")
@pytest.mark.parametrize("entry", ["sentinel", "counts", "legacy", "expanded"])
@pytest.mark.parametrize(
    "suffix",
    [
        "?dbname=other",
        "?host=other",
        "?port=5432",
        "?service=other",
        "?hostaddr=other",
        "?%64bname=other",
        "#bad",
        "/extra",
    ],
)
def test_destination_rejected_before_engine(
    monkeypatch: pytest.MonkeyPatch, entry: str, suffix: str
) -> None:
    from unittest.mock import Mock

    engine = Mock()
    monkeypatch.setattr(evaluation_module, "create_database_engine", engine)
    with pytest.raises(ValueError) as exc:
        _guard_probe(
            entry,
            "postgresql+psycopg://user:private@localhost:5432/repomind_test" + suffix,
            monkeypatch,
        )
    engine.assert_not_called()
    assert "private" not in str(exc.value)


def _guard_probe(entry, url, monkeypatch):
    monkeypatch.setitem(globals(), "DATABASE_URL", url)
    if entry == "sentinel":
        next(unrelated_snapshot.__wrapped__())
    elif entry == "counts":
        _database_counts(url)
    elif entry == "expanded":
        _run_expanded()
    else:
        run_evaluation(
            database_url=url,
            embedding_provider=FakeEmbeddingProvider(),
            embedding_metadata=_sample_report().embedding,
            reranker=FakeReranker(),
            reranker_metadata=_sample_report().reranker,
        )


@pytest.mark.usefixtures("isolated_destination")
@pytest.mark.parametrize("entry", ["sentinel", "counts", "legacy", "expanded"])
def test_identity_mismatch_prevents_writes(
    monkeypatch: pytest.MonkeyPatch, entry: str
) -> None:
    from unittest.mock import MagicMock

    factory = MagicMock()
    engine = factory.return_value
    conn = engine.connect.return_value
    conn.scalar.return_value = "other"
    session = MagicMock()
    monkeypatch.setattr(evaluation_module, "create_database_engine", factory)
    monkeypatch.setattr(evaluation_module, "Session", session)
    monkeypatch.setitem(globals(), "Session", session)
    with pytest.raises(RuntimeError, match="stage=identity") as exc:
        _guard_probe(
            entry,
            "postgresql+psycopg://user:private@localhost:5432/repomind_test",
            monkeypatch,
        )
    assert "private" not in str(exc.value)
    assert str(conn.scalar.call_args.args[0]) == "SELECT current_database()"
    session.assert_not_called()
    conn.execute.assert_not_called()
    conn.__exit__.assert_called_once()
    engine.dispose.assert_called_once()


@pytest.mark.parametrize("version", ["legacy", "expanded", "failure"])
def test_cli_json_streams(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], version: str
) -> None:
    def run(**kwargs):
        if version == "failure":
            raise RuntimeError("failed evaluation")
        return _expanded_sample() if version == "expanded" else _sample_report()

    monkeypatch.setattr(evaluation_module, "_run_real_evaluation", run)
    args = ["--database-url", "postgresql://localhost:5432/repomind_test", "--real"]
    if version == "failure":
        with pytest.raises(RuntimeError):
            evaluation_module.main(args)
        assert capsys.readouterr().out == ""
    else:
        assert evaluation_module.main(args + ["--dataset", version]) == 0
        captured = capsys.readouterr()
        assert json.loads(captured.out)["version"] == (
            2 if version == "expanded" else 1
        )
        assert "semantic: Recall@1=" in captured.err


@pytest.mark.skipif(DATABASE_URL is None, reason="DATABASE_URL is not configured")
@pytest.mark.parametrize(
    "case",
    ["missing-file", "missing-symbol", "foreign", "empty-file", "ambiguous", "overlap"],
)
def test_bad_staged_evidence_aborts_before_scoring(
    case: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    from dataclasses import replace
    from unittest.mock import Mock

    assert DATABASE_URL
    before = _database_counts(DATABASE_URL)
    data = load_evaluation_dataset(evaluation_module.EXPANDED_DATASET_PATH)
    q = data.questions[-1]
    target = ExpectedTarget("src/service.js", "quoteParcel")
    bad = {
        "missing-file": ExpectedTarget("missing.js", None),
        "missing-symbol": ExpectedTarget(target.path, "absent"),
        "foreign": ExpectedTarget("src/auth/service.py", "login_user"),
        "empty-file": ExpectedTarget("empty.js", None),
    }.get(case, target)
    targets = (bad, ExpectedTarget(target.path, None)) if case == "overlap" else (bad,)
    edited = replace(
        data, questions=(*data.questions[:-1], replace(q, expected_targets=targets))
    )
    monkeypatch.setattr(
        evaluation_module, "load_evaluation_dataset", lambda path: edited
    )
    original = evaluation_module._index_cloned_repository

    def stage(**kwargs):
        original(**kwargs)
        session = kwargs["session"]
        rid = kwargs["repository_id"]
        if case == "empty-file":
            session.add(File(repository_id=rid, path="empty.js"))
        if case == "ambiguous":
            fid = session.scalar(
                select(File.id).where(
                    File.repository_id == rid, File.path == target.path
                )
            )
            if fid:
                session.add(
                    CodeUnit(
                        file_id=fid,
                        kind="function",
                        language="javascript",
                        symbol_name=target.symbol,
                        start_line=20,
                        end_line=21,
                        content="duplicate",
                    )
                )
        session.flush()

    monkeypatch.setattr(evaluation_module, "_index_cloned_repository", stage)
    search = Mock()
    monkeypatch.setattr(evaluation_module, "search_code_units_semantically", search)
    # Duplicating the staged symbol also invalidates its first existing label.
    if case == "ambiguous":
        q = next(item for item in data.questions if target in item.expected_targets)
    with pytest.raises(
        ValueError, match=f"case={q.id} repository={q.repository_id}"
    ) as exc:
        _run_expanded()
    assert repr(bad.path) in str(exc.value)
    assert repr(bad.symbol) in str(exc.value)
    if case == "ambiguous":
        assert "matches=2" in str(exc.value)
    if case == "overlap":
        assert "overlap=True" in str(exc.value)
    search.assert_not_called()
    assert _database_counts(DATABASE_URL) == before


@pytest.mark.parametrize("status", ["fallback", "failed", "not_attempted"])
def test_independent_scoring_states(
    status: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    from dataclasses import replace

    report = _expanded_sample()
    observed = evaluation_module._ObservedReranker(FakeReranker())

    def fail(*args):
        if status == "fallback":
            raise evaluation_module.RerankerUnavailableError
        raise RuntimeError("unexpected")

    monkeypatch.setattr(observed.provider, "score", fail)
    if status != "not_attempted":
        with pytest.raises(RuntimeError):
            observed.score("query", ["doc"])
    assert observed.status == status
    updated = replace(report, scoring=(("scored", observed.status),) * 24)
    if status == "failed":
        with pytest.raises(ValueError, match="failed"):
            serialize_report(updated)
        return
    states = json.loads(serialize_report(updated))["activation"]
    assert states["reranked"]["active"]
    assert not states["dependency_expanded"]["active"]
    assert states["dependency_expanded"]["fallback_used"] == (status == "fallback")


def test_missing_dependency_questions_rejected() -> None:
    from dataclasses import replace

    report = _expanded_sample()
    assert report.dependency_expanded
    short = replace(
        report.dependency_expanded, questions=report.dependency_expanded.questions[:-1]
    )
    with pytest.raises(ValueError, match="incomplete"):
        serialize_report(replace(report, dependency_expanded=short))


def _fixture_inventory(data: EvaluationDataset):
    from app import repository_indexing as indexing
    from app.code_parser import CodeParser

    parsers: dict[str, CodeParser] = {
        "configuration": indexing.ConfigurationTextParser(),
        "documentation": indexing.DocumentationTextParser(),
        "javascript": indexing.JavaScriptCodeParser(),
        "python": indexing.PythonCodeParser(),
        "typescript": indexing.TypeScriptCodeParser(),
    }
    inventory = {}
    for repo in data.repositories:
        counts: Counter[tuple[str, str | None]] = Counter()
        for candidate in indexing.discover_repository_files(
            repo.corpus_path, strict_errors=True
        ):
            path = candidate.relative_path
            parser = indexing._parser_for_path(path, parsers)
            if parser is None:
                continue
            content = indexing._decode_utf8(indexing._read_candidate_bytes(candidate))
            for unit in parser.parse(content=content, relative_path=path):
                counts[path, unit.symbol_name] += 1
        inventory[repo.id] = counts
    return inventory


def _check_published_comparisons(rankings, metrics):
    # Fixed observations for this historical artifact only.
    assert rankings["semantic"] == rankings["hybrid"]
    direct = rankings["reranked"]
    expanded = rankings["dependency_expanded"]
    changed = [qid for qid in direct if direct[qid] != expanded[qid]]
    assert changed == ["token-prefix-removal"], "unexpected dependency ranking changes"
    qid = changed[0]
    assert direct[qid][:9] == expanded[qid][:9]
    assert direct[qid][9] == ("src/api/routes.py", "register_routes")
    assert expanded[qid][9] == ("src/auth/service.py", "authenticate_user")

    # Each pair uses the same denominator. Compare unrounded Recall and RR.
    assert metrics["reranked"] == metrics["dependency_expanded"]

    def comparison_counts(before, after, k):
        changes = Counter()
        for qid, (rr, recall) in metrics[before].items():
            new_rr, new_recall = metrics[after][qid]
            old, new = (rr, new_rr) if k == "rr" else (recall[k], new_recall[k])
            changes[(new > old) - (new < old)] += 1
        return changes[1], changes[-1], changes[0]

    assert comparison_counts("reranked", "dependency_expanded", "10") == (0, 0, 24)
    for k, expected in {
        "1": (4, 0, 20),
        "3": (0, 2, 22),
        "5": (1, 2, 21),
        "10": (0, 0, 24),
        "rr": (5, 0, 19),
    }.items():
        assert comparison_counts("hybrid", "reranked", k) == expected


@pytest.fixture
def published_comparison():
    artifact = evaluation_module.EVALUATION_ROOT / "comparison_v2.json"
    return json.loads(artifact.read_text(encoding="utf-8"))


def test_published_comparison_recomputes_from_committed_targets(
    published_comparison,
) -> None:
    _check_published_artifact(published_comparison)


def _check_published_artifact(doc) -> None:
    import re

    data = load_evaluation_dataset(evaluation_module.EXPANDED_DATASET_PATH)
    assert doc["version"] == 2 and doc["execution_mode"] == "real-local"
    assert doc["dataset"]["fingerprint"] == data.fingerprint
    assert doc["repositories"] == [
        {
            "id": r.id,
            "corpus_path": r.corpus_relative_path,
            "fingerprint": r.fingerprint,
        }
        for r in data.repositories
    ]
    assert (
        doc["completed_questions"]
        == doc["scheduled_questions"]
        == len(data.questions)
        == 24
    )
    assert sum(len(q.expected_targets) for q in data.questions) == 33
    assert doc["questions"] == [
        {"id": q.id, "repository_id": q.repository_id, "category": q.category}
        for q in data.questions
    ]
    assert doc["configuration"]["k_values"] == list(K_VALUES)
    assert (
        doc["configuration"]["result_limit"] == doc["configuration"]["mrr_depth"] == 10
    )
    assert doc["embedding"]["model"] == "sentence-transformers/all-MiniLM-L6-v2"
    assert doc["embedding"]["dimension"] == 384
    assert doc["reranker"]["model"] == "cross-encoder/ms-marco-MiniLM-L-6-v2"
    assert (
        doc["reranker"]["active"] is True and doc["reranker"]["fallback_used"] is False
    )
    runtime = doc["runtime"]
    for key in ("embedding", "reranker"):
        assert re.fullmatch("[a-f0-9]{40}", runtime[key]["revision"])
        assert runtime[key]["device"]
        assert (
            doc[key]["sentence_transformers_version"]
            == runtime["packages"]["sentence-transformers"]
        )
    assert set(doc["activation"]) == {"reranked", "dependency_expanded"}
    for state in doc["activation"].values():
        assert state == {
            "active": True,
            "fallback_used": False,
            "questions": {q.id: "scored" for q in data.questions},
        }

    assert set(doc["modes"]) == {
        "semantic",
        "hybrid",
        "reranked",
        "dependency_expanded",
    }
    assert set(doc["groups"]) == {"repository_id", "category"}
    inventory = _fixture_inventory(data)
    imports = ("src/service.js", None)
    assert inventory["parcel-service"][imports] == 2
    rankings: dict[str, dict[str, list[tuple[str, str | None]]]] = {}
    metrics = {}
    for name, mode in doc["modes"].items():
        rankings[name] = {}
        # Calculate from references independently, before rounding group averages.
        scores = {}
        for q, row in zip(data.questions, mode["questions"], strict=True):
            assert row["id"] == q.id
            results = row["results"]
            assert [r["rank"] for r in results] == list(range(1, 11))
            rankings[name][q.id] = [(r["path"], r["symbol"]) for r in results]
            ranks = [
                next(
                    (
                        r["rank"]
                        for r in results
                        if r["path"] == t.path
                        and (t.symbol is None or t.symbol == r["symbol"])
                    ),
                    11,
                )
                for t in q.expected_targets
            ]
            first = min(ranks)
            rr = 1 / first if first <= 10 else 0.0
            recall = {str(k): sum(r <= k for r in ranks) / len(ranks) for k in K_VALUES}
            assert row["first_relevant_rank"] == (first if first <= 10 else None)
            assert row["reciprocal_rank"] == round(rr, 6)
            assert row["recall_at_k"] == {k: round(v, 6) for k, v in recall.items()}
            scores[q.id] = (rr, recall)

        def check_average(summary, rows):
            assert summary["mrr"] == round(
                sum(scores[r["id"]][0] for r in rows) / len(rows), 6
            )
            assert summary["recall_at_k"] == {
                str(k): round(
                    sum(scores[r["id"]][1][str(k)] for r in rows) / len(rows), 6
                )
                for k in K_VALUES
            }

        check_average(mode, mode["questions"])
        for field, groups in doc["groups"].items():
            assert set(groups) == {getattr(q, field) for q in data.questions}
            for key, group in groups.items():
                ids = {q.id for q in data.questions if getattr(q, field) == key}
                assert group["question_count"] == len(ids)
                assert set(group["modes"]) == set(doc["modes"])
                subset = group["modes"][name]
                rows = [r for r in mode["questions"] if r["id"] in ids]
                assert subset["questions"] == rows
                check_average(subset, rows)
        metrics[name] = scores

    # Check after metrics and grouped copies so probes must preserve both.
    for name, lists in rankings.items():
        for q in data.questions:
            excess = Counter(lists[q.id]) - inventory[q.repository_id]
            assert not excess, f"invalid inventory: {name} {q.id} {excess}"
    assert rankings["dependency_expanded"]["parcel-count-boundary"].count(imports) == 2
    _check_published_comparisons(rankings, metrics)


@pytest.mark.parametrize(
    "mutation",
    ["missing-path", "restore", "extra", "bad-symbol", "foreign", "third-import"],
)
def test_published_comparison_rejects_corruption(
    published_comparison, mutation: str
) -> None:
    # Each test receives fresh JSON. Keep all three copies of the row in sync.
    doc = published_comparison
    qid = {
        "extra": "credential-verification",
        "third-import": "parcel-count-boundary",
    }.get(mutation, "token-prefix-removal")
    question = next(q for q in doc["questions"] if q["id"] == qid)
    scopes = [
        doc,
        *(groups[question[field]] for field, groups in doc["groups"].items()),
    ]
    for scope in scopes:
        rows = scope["modes"]["dependency_expanded"]["questions"]
        results = next(row["results"] for row in rows if row["id"] == qid)
        tail = results[-1]
        if mutation == "missing-path":
            tail["path"] = "nonexistent.py"
        elif mutation == "bad-symbol":
            tail["symbol"] = "nonexistent_symbol"
        elif mutation == "foreign":
            tail.update(path="src/validation.js", symbol="validateItems")
        elif mutation == "third-import":
            assert (
                sum(
                    r["path"] == "src/service.js" and r["symbol"] is None
                    for r in results
                )
                == 2
            )
            results[-3].update(path="src/service.js", symbol=None)
        elif mutation == "restore":
            tail.update(path="src/api/routes.py", symbol="register_routes")
        else:
            results[-2], results[-1] = results[-1], results[-2]
            results[-2]["rank"], results[-1]["rank"] = 9, 10
    reason = (
        "unexpected dependency ranking changes"
        if mutation in ("restore", "extra")
        else "invalid inventory"
    )
    with pytest.raises(AssertionError, match=reason):
        _check_published_artifact(doc)


@pytest.mark.skipif(DATABASE_URL is None, reason="DATABASE_URL is not configured")
def test_expansion_fallback_independent_of_direct_scoring(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original = FakeReranker.score
    calls = 0

    def alternate(self, query, documents):
        nonlocal calls
        calls += 1
        if calls % 2 == 0:
            raise evaluation_module.RerankerUnavailableError
        return original(self, query, documents)

    monkeypatch.setattr(FakeReranker, "score", alternate)
    report = _run_expanded()
    assert calls == 48
    assert report.scoring == (("scored", "fallback"),) * 24
    states = json.loads(serialize_report(report))["activation"]
    assert states["reranked"]["active"] is True
    assert states["dependency_expanded"]["fallback_used"] is True
    assert states["dependency_expanded"]["active"] is False
