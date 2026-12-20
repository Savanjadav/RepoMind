# Changelog

## Unreleased

### Planned initial release — 0.1.0

RepoMind helps developers explore public GitHub repositories and check answers
against indexed source. See the [quick start](README.md#quick-start) and
[architecture guide](docs/architecture.md).

### Repository ingestion

- Register public GitHub HTTPS URLs and clone with restricted Git configuration,
  disabled hooks and prompts, and a timeout.
- Skip symlinks, special files and recognized generated or vendor paths. Limit
  discovery to 50,000 entries, 5,000 admitted files, 1 MiB per file and 50 MiB
  of admitted data. These limits apply after cloning.

### Code intelligence

- Parse Python, JavaScript, JSX and TypeScript with Tree-sitter. Preserve paths,
  symbols and line ranges on code units.
- Index Markdown, reStructuredText, plain text, selected extensionless documents,
  CFG, INI, JSON, TOML, YAML, Dockerfile and selected dotfiles and environment templates.
- Record local imports and calls for impact analysis. Static resolution is
  heuristic and can miss dynamic or ambiguous relationships.

### Retrieval and question answering

- Store 384-dimensional local Sentence Transformers embeddings in PostgreSQL
  with pgvector. Combine semantic and lexical retrieval for questions.
- Rerank with a local cross-encoder, retain hybrid order on supported availability
  failures and expand the results with bounded dependency evidence.
- Send bounded evidence to local Ollama. Return a deterministic insufficiency
  response without generation when no evidence fits.

### Persistence and indexing

- Compare content hashes after each clone and reuse unchanged code units and
  embeddings. Failed reindexing preserves the previous successful snapshot.
- Persist indexing status in PostgreSQL. Optionally use Redis to cache successful
  semantic searches by snapshot generation and coordinate indexing reservations.
  PostgreSQL locks and job checks remain authoritative.

### Web application

- Register repositories, track indexing and inspect the latest attempt alongside
  persisted file and code-unit counts.
- Ask independent questions and open structured citations to inspect bounded
  indexed source previews. Previews can differ from the exact model context.
- Access raw semantic search, code-unit listings and impact analysis through the API.

### Security and privacy

- Parse repository content without executing it. Treat retrieved text as
  untrusted data and keep grounding rules in the system message.
- Filter secret-like filenames and known binary extensions, and check the first
  8 KiB for NUL bytes. These heuristics can miss secrets and binary files.

### Observability

- Expose Prometheus metrics and provide an optional Grafana dashboard.

### Testing and delivery

- Run backend quality checks, migrations and regression tests in GitHub Actions,
  including four required end-to-end API workflows with disposable services.
- Check frontend lint, types, tests and production builds.

### Retrieval evaluation

The [dataset](backend/tests/fixtures/retrieval_evaluation/evaluation_v2.json)
contains 24 questions and 33 expected evidence targets across two synthetic
repositories. The [comparison](backend/tests/fixtures/retrieval_evaluation/comparison_v2.json)
records 96 completed evaluations across four configurations.

Compared with hybrid retrieval, reranked retrieval improved MRR@10 by 13.02%
relative and Recall@1 by 12.5 percentage points. Recall@3 and Recall@5 fell by
4.17 and 1.39 percentage points respectively. Recall@10 stayed at 100% throughout.

Semantic and hybrid retrieval tied on aggregate metrics. Reranked and
dependency-expanded retrieval also tied. Different candidate-pool sizes limit
attribution to any one component. The comparison measures retrieval only.

### Known limitations

- Local development requires compute, storage and model weights. Cloning and
  initial model downloads require network access. There is no production-grade
  authorization or complete filesystem isolation.
- Background jobs run in-process. An interruption can leave a pending or running
  job without automatic recovery.
- Model responses are probabilistic. Repository instructions can still mislead
  the model. Citation mapping identifies included evidence but cannot establish
  that it supports a claim.
