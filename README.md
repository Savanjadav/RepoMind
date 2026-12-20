# RepoMind

RepoMind is an AI-powered codebase intelligence platform under active
development. It is designed to help developers understand unfamiliar Git
repositories through code-aware retrieval and, ultimately, evidence-grounded
answers that can be checked against source files and line ranges.

> **Project status:** Active development. RepoMind currently includes a FastAPI
> backend, PostgreSQL/pgvector persistence, controlled public GitHub cloning and
> safe file filtering, syntax-aware parsing for Python, JavaScript, and
> TypeScript, documentation/configuration chunking, persisted code units, a
> read-only code-unit browser API, and local Sentence Transformers embeddings
> with pgvector storage. Repository questions use bounded retrieval, outgoing-call
> expansion, and grounded local generation. The Next.js interface checks backend
> connectivity, registers/lists repository metadata, and lets users explicitly
> start indexing and observe its persisted status and completed snapshot counts.

## Currently Implemented

### Backend and Persistence

- FastAPI application with a health endpoint and request-scoped database
  sessions.
- PostgreSQL models and Alembic migrations for repositories, files, indexing
  jobs, and code units.
- Exact source content, language, symbol, path relationship, and inclusive line
  ranges preserved in persisted code units.
- Nullable 384-dimensional CodeUnit embeddings stored through pgvector.
- Repository-owned File → File `imports` relationships, with database-enforced
  same-repository endpoints, deduplication, and cascading deletion.

### Local Import Relationships

Indexing records a lightweight, static import graph after parsing all safely
discovered files. Relationships refer to files, not resolved symbols or runtime
calls. Repeated imports produce one edge; self-imports are omitted.

- Python supports conventional `__init__.py` packages, package-relative imports,
  and repository-root absolute modules. Explicit modules are resolved, not
  imported names; aliases and wildcards do not expand symbol dependencies.
- JavaScript/TypeScript supports static relative ES imports, including side-effect
  and type imports, to `.js`, `.jsx`, or `.ts` files. Extensionless paths also
  consider those extensions and directory `index` files, requiring one match.
- Missing or ambiguous targets, standard-library/builtin Python modules, external
  packages, inferred Python source roots/namespace packages, JS aliases, escaped
  specifiers, dynamic imports, `require`, re-exports, and package/tsconfig resolution
  are not indexed as relationships.

Resolution uses only the current run's discovered file inventory, never executes
repository code, and makes no model/network calls. This is a conservative
structural map, not compiler-grade or runtime dependency analysis. Existing
repositories are not automatically backfilled. File import relationships are
not used for evidence expansion; a file edge alone does not identify relevant
CodeUnits.

### Local Call Hints

Indexing also records separate CodeUnit → CodeUnit `calls` relationships. A hint
means a direct call in an eligible function body has an unambiguous local binding
under conservative static rules—not that it executes or that dynamic dispatch is
understood. Recursion is allowed; repeated caller/callee pairs produce one edge.

- Python supports undecorated module-level functions (including async), direct
  calls, explicit `from` imports/aliases, and module-qualified calls through simple
  imports or explicit module aliases. Conventional local module resolution is
  shared with the import graph; imported re-exports are not followed.
- JS/TS supports module-level function declarations and function-valued `const`
  bindings, named imports/aliases, explicit named default function imports, and
  namespace calls to direct exports. Only the existing relative ES module forms
  are resolved; type-only imports create no runtime call hints.
- Shadowing, rebinding, duplicate definitions, ambiguous endpoints, unsupported
  scopes, wildcard imports, constructors, methods, nested callable bodies,
  assignment aliases, dynamic calls and re-export chains are omitted. Conservative
  invalidation can omit otherwise valid calls; this is not compiler symbol binding.

Analysis uses the already-read full-file source and persisted CodeUnit identities.
It never executes repository code or makes additional embedding/model calls.
Files with more than 10,000 call occurrences have their call analysis discarded;
repository runs retain at most 10,000 distinct edges in stable path/source order.
The graph is intentionally partial. Database constraints enforce repository,
file, and CodeUnit ownership, uniqueness, and cascading deletion. Call hints are
flushed inside the existing indexing savepoint, without committing the caller's
transaction. Migration 0006 adds this separate table; it does not backfill existing
repositories. `/ask` uses the bounded outgoing-call expansion described below.
General graph traversal APIs and visualization are not implemented.

### Dependency-Aware Answer Evidence

`/ask` composes existing semantic/lexical hybrid retrieval and reranking with
one-hop expansion through persisted outgoing CodeUnit `calls` hints. Incoming
callers and File `imports` edges are not expanded. `/search` remains semantic-only.

At most three top direct seeds contribute at most two neighbors each. Graph
additions are capped at `min(4, limit // 3)`; final evidence never exceeds the
requested `limit` (1–100). Only actual accepted additions reserve space: at limit
10, zero additions retain ten direct results, while one addition retains nine.
Graph evidence is appended after the retained direct prefix and may displace only
the lowest-ranked direct tail. Direct ranking remains authoritative; graph units
receive no fabricated scores and are not reranked. Duplicates are removed by
CodeUnit identity, and all results remain repository-scoped.

Expansion reads persisted data only, without new embedding/model calls. The
existing 8,000-character context budget still applies and may omit appended
neighbors. Call hints are intentionally incomplete, not compiler-precise or
proof of runtime behavior. No automatic backfill or reindexing is performed.

### Basic Impact Analysis

`GET /repositories/{repository_id}/impact` returns likely direct dependents from
persisted graph edges. An exact `path` selects file mode: incoming File `imports`
edges identify direct importers. Adding an exact `symbol` selects symbol mode:
incoming CodeUnit `calls` edges identify direct callers. This is one hop only,
not recursive traversal. `/ask`'s outgoing callee expansion remains separate.

Responses contain the persisted target and dependent metadata, `analysis:
"static_hint"`, `limit`, and `truncated`. Caller line ranges describe the caller
CodeUnit, not exact call sites; file-level items have null symbol/line metadata.
No source content, ranking scores, or model-generated answer is returned.

These conservative static hints neither predict breakage nor cover all runtime
dependencies. An empty result means no matching stored direct hints were found,
not that a change is safe. `truncated=false` likewise describes only the stored
direct results, not real-world completeness. No model calls or writes occur.

### Incremental Repository Indexing

Explicit calls to `index_repository()` handle both first and repeated indexing.
Each accepted run creates a new IndexingJob. Pending/running jobs still block;
completed/failed history remains available. Same-repository writers serialize
through a PostgreSQL Repository row lock held until the caller's outer transaction
ends, not merely until the service returns. Different repositories are independent.

Each admitted File records SHA-256 of its exact safely read bytes. An unchanged
path/hash preserves its File, CodeUnit identities, metadata and embeddings.
Changed files retain their File identity but replace all units and embeddings;
new files are indexed normally. Removed or intentionally excluded files lose their
derived data. Renames are delete plus add, without similarity guessing. Legacy
null hashes are unverified and refreshed on the next successful index. Empty and
metadata-only files also receive hashes. Hashes track bytes, not parser/model
versions; switching those does not automatically invalidate unchanged files.

A changed admitted snapshot rebuilds both repository-local graphs against the
complete current inventory, including unchanged callers/importers. This may
reanalyze source for graph hints but never re-embeds unchanged units. An identical
snapshot skips CodeUnit parsing, embeddings and graph rebuilding entirely, keeping
relationship identities. Discovery and hashing still occur. Unexpected discovery
I/O/identity failures abort rather than masquerading as deleted files. Supported
source reread for analysis must match its classified hash.

Snapshot changes share the existing savepoint: failure restores the previous
Files, hashes, units, embeddings and edges, while the new job follows failed-job
semantics. The caller owns commit/rollback and must commit to retain job status.
Owned clones are cleaned on success/failure; cleanup failure also prevents a
successful snapshot update. Repository source is never executed.

Migration 0007 adds nullable `files.content_hash` with lowercase SHA-256 validation,
without a default or backfill. No new dependency/service is required. Indexing is
still explicitly invoked: no source watching, source polling, webhooks, Git
diff/merge-base processing, rename similarity or chunk-level incremental embeddings.

### Background Indexing Jobs

For an existing Repository, `POST /repositories/{repository_id}/index` reserves
one pending job and returns HTTP 202 with `job_id`, `repository_id`, and
`status: "pending"`. Its `Location` header points to
`GET /repositories/{repository_id}/indexing-jobs/{job_id}`. Poll that metadata-only
resource for coarse persisted status: `pending`, `running`, `completed`, or
`failed`. Missing resources return 404; active indexing or a busy repository
returns 409. Registration is a separate metadata-only operation described below.

`GET /repositories/indexing-summary` accepts 1–100 repeated `repository_id` UUID
query parameters, deduplicates them, and returns `items` ordered by repository ID.
Each item contains `repository_id`, `latest_job`, and `snapshot_counts`. A job is
selected by `created_at DESC, id DESC` within its repository; the UUID is only a
tie-breaker, not a chronological claim. `latest_job` is null when no run is
recorded, otherwise it contains `job_id`, `status`, and `created_at`.

`snapshot_counts` contains nonnegative `files` and `code_units` only when that
latest job is completed; otherwise it is null. These are committed snapshot
counts, not current-run progress counters. One read-only SQL statement observes
job state and separate counts together, without loading source or embeddings.
Invalid input returns 422; any missing requested repository makes the batch 404.
Existing registration/list and exact-job response contracts are unchanged.

The synchronous runner executes through Starlette BackgroundTasks' thread pool
after the response body is sent. It creates independent database Sessions,
commits the running claim before indexing, and uses the same incremental pipeline
described above. Failed indexing preserves the previous snapshot; the runner
persists failed status when the database remains available. Direct synchronous
`index_repository()` callers still own their outer transaction.

Execution is in-process and non-durable. Abrupt termination can leave pending or
running jobs (which block another request) and temporary workspaces. There is no
automatic stale-job/restart recovery, retry, exactly-once delivery, durable queue,
or Redis-backed execution. Thread-pool, database, and model resources are shared process
limits; background model batches are serialized without globally locking entire
indexing jobs. The advisory Redis reservation lease below is not a durable queue.

### Optional Redis Search Cache

Redis accelerates successful `/search` responses only; `/ask`, intermediate
retrieval/RAG results, and job-status reads are not cached. PostgreSQL remains
authoritative for repositories, source units, embeddings, graphs and jobs.
Omit `REDIS_URL` to disable Redis. Redis connection/command failures fall back to
the normal PostgreSQL/model path; cached-value corruption is a miss.

Migration 0008 adds nonnegative `Repository.index_generation`, initially zero
for existing and new repositories. A changed indexed snapshot advances it once
inside the same transaction; no-change reindexing preserves it, and failure or
caller rollback restores it with the snapshot. Versioned keys include repository
UUID, generation and a SHA-256 fingerprint of the exact query, limit and fixed
embedding configuration. Readers check generation with fresh SQL before using a
hit and after computing a miss. A concurrent change prevents caching that result.
Overlapping requests may still return the coherent snapshot they observed before
a concurrent commit; this is not a wall-clock freshness guarantee.

Entries contain validated JSON response DTOs, expire after 300 seconds and are
limited to 512 KiB. Old generations expire without key scans or bulk deletion.
Hits avoid provider acquisition, embedding and retrieval. Large responses remain
uncached, and concurrent cold misses may duplicate work; there is no single-flight
mechanism. Keys hash queries, but cached values still contain source content:
keep Redis private and do not treat hashing as encryption.

A separate repository-specific five-second Redis lease covers POST indexing
reservation only. Atomic random-token ownership/release prevents deleting another
owner's lease. It is advisory: PostgreSQL row locks and persisted active-job checks
remain authoritative during expiry, eviction and Redis outages. No lease is held
for background execution; Redis does not provide job recovery or durable delivery.

Direct administrative changes to indexed units/embeddings/graphs must also advance
generation. Model/parser revisions are not detected from file hashes; changing
search model artifacts or semantics requires a cache schema-version bump. After
restoring PostgreSQL independently of Redis, use a fresh application cache
namespace. No automatic cache support for arbitrary database edits is provided.

### Safe Repository Ingestion

- Validation for supported HTTPS repository URLs and local-path source values.
- Controlled, non-interactive cloning for validated public
  `https://github.com/...` repositories. Git hooks, credential prompts,
  redirects, submodule recursion, and Git LFS downloads are disabled.
- Deterministic repository scanning that excludes symlinks, special files,
  nested repositories, binary content, oversized files, likely secrets,
  dependency/vendor trees, generated output, lockfiles, and other noisy
  artifacts.
- Safe repository-relative POSIX paths and persisted file path metadata.

The implemented clone operation is intentionally limited to public GitHub HTTPS
repositories. Local source values can be validated, but local-repository
ingestion is not yet connected to a public workflow.

### Syntax-Aware Parsing

- A provider-independent `CodeParser` protocol and validated `ParsedCodeUnit`
  representation.
- Tree-sitter parsing for Python functions, classes, imports, methods, nested
  symbols, and decorated definitions.
- Tree-sitter parsing for JavaScript and TypeScript functions, classes, class
  methods, ES module imports, exports, and supported named function-valued
  declarations.
- Deterministic documentation and configuration text chunking, including
  lightweight Markdown heading and fenced-code handling.
- Exact source slices, Unicode content, repository-relative paths, and 1-based
  inclusive line ranges.

The parsers do not execute analyzed code and do not attempt compiler-grade call
graph or whole-program analysis.

### Code Unit Inspection

Persisted units can be inspected without invoking an LLM:

```http
GET /repositories/{repository_id}/code-units
```

The endpoint returns bounded, deterministic metadata including the file path,
unit kind, language, line range, and optional symbol name. It does not return
the stored source content.

### Local Embeddings

- A provider-independent `EmbeddingProvider` batch contract.
- `SentenceTransformerEmbeddingProvider` using
  `sentence-transformers/all-MiniLM-L6-v2` by default.
- Local batch inference with plain Python vectors at the provider boundary.
- Fixed-width `vector(384)` storage on CodeUnits.
- An HNSW index configured with pgvector's cosine operator class.
- Validated persistence of already-generated embeddings for existing
  CodeUnits.

Semantic nearest-neighbor search is available through `/search` and participates
in `/ask` hybrid retrieval before reranking and dependency expansion.

### Application Metrics

`GET /metrics` exposes process-local Prometheus text using the official Python
client. Scraping requires no database, Redis, or model initialization:

```bash
curl http://127.0.0.1:8000/metrics
```

| Metric | Labels | Meaning |
| --- | --- | --- |
| `repomind_http_requests_total` | `method`, `route`, `status_class` | HTTP responses/interrupted requests |
| `repomind_http_request_duration_seconds` | same | Time through final response-body send, not background work |
| `repomind_indexing_executions_total` | `mode`, `outcome` | Observed direct/background executions, not persisted job counts |
| `repomind_indexing_duration_seconds` | same | Execution duration as defined below |
| `repomind_indexing_files_hashed_total` | none | Successfully hashed candidate files, including unchanged files |
| `repomind_indexing_code_units_parsed_total` | none | Newly parsed CodeUnits; reused units are excluded |
| `repomind_retrieval_duration_seconds` | `pipeline`, `outcome` | Embedding-provider acquisition/query embedding through retrieval |
| `repomind_llm_request_duration_seconds` | `outcome` | Actual `provider.chat()` duration, not prompt construction |

All histogram durations are in seconds, with the client's cumulative bucket,
count and sum series. HTTP/retrieval buckets are
`0.005, 0.025, 0.1, 0.5, 1, 5, 15, 60, 180`; indexing buckets are
`0.1, 1, 5, 15, 60, 180, 600, 1800`; LLM buckets are
`0.1, 0.5, 1, 5, 15, 30, 60, 120, 180`. Each also has `+Inf`.

Labels are bounded: standard HTTP methods (otherwise `OTHER`), matched FastAPI
route templates (otherwise `unmatched`), and status classes
`2xx/3xx/4xx/5xx/cancelled/incomplete`. A request is observed once; interruptions
after a completed response do not replace that response's classification.
Scrapes are excluded. Raw URLs, repository IDs, queries, source, prompts, and
exception messages are never labels.

Indexing modes are `direct/background`, with `success/error/cancelled` outcomes.
Direct execution begins after validation/job setup and ends at service return:
it **does not** claim that the caller committed. Background execution begins
after a successful exact-job claim commit, includes provider acquisition and
workspace cleanup, and succeeds only after the completion commit returns.
Reservation, queue wait and duplicate/unclaimed runner invocations are excluded.
An execution error is an observed error, not proof of a persisted failed status:
for example, a lost commit acknowledgement can coexist with committed success.
Failure-status recovery is outside the execution timer. File/unit counters
measure **work performed**, including work later rolled back, not inventory.

Retrieval pipelines are `search_semantic/ask_dependency`, with
`success/error/cancelled`. `/search` cache hits do not acquire a provider or
observe retrieval. `/ask` retrieval excludes context formatting and generation.
LLM outcomes are `success/timeout/unavailable/response_error/error/cancelled`;
empty-context deterministic answers do not call or observe the LLM. Telemetry
observation failures are isolated without replacing application exceptions.

Metrics are cumulative, in memory, and reset on process restart. The application
uses one isolated registry shared through request/background-task context;
independent test applications get independent registries. Collection currently
assumes a **single backend process**: multiple workers have separate counters,
not an aggregated view. An optional local Prometheus/Grafana stack is described
below; no alerts or multiprocess collector are included. Restrict scrape access to trusted
networks; this endpoint has no added authentication and exposes operational data.

### Local Observability Dashboard

The optional `observability` Compose profile provisions Prometheus and the
**RepoMind — Operational Overview** Grafana dashboard. It uses existing metrics;
it does not add application instrumentation, exporters, alerts or real-model calls.

Prerequisites: Docker Desktop on macOS with native ARM64 image support, Docker
Compose, and the installed backend environment. The host-run backend remains
loopback-only. From `backend`, with your usual environment loaded, run one process:

```bash
.venv/bin/uvicorn app.main:app --host 127.0.0.1 --port 8000
```

From the repository root, supply a private, nonempty Grafana password. For zsh,
read it without echoing or putting its value in command history:

```zsh
read -rs 'GRAFANA_ADMIN_PASSWORD?Grafana admin password: '
echo
export GRAFANA_ADMIN_PASSWORD
docker compose --profile observability up -d prometheus grafana
unset GRAFANA_ADMIN_PASSWORD
```

Grafana refuses startup with an empty password; ordinary database/Redis Compose
commands do not require it. Log in as `admin` using your chosen password. Anonymous
access, signup and public dashboards are disabled. Do not share rendered Compose
configuration or container inspection output containing the password. The password
environment variable bootstraps a new Grafana volume; changing it does not reset an
existing user's password. Supply it again when recreating the Grafana container.

- Backend metrics: `http://127.0.0.1:8000/metrics`
- Prometheus: `http://127.0.0.1:9090`
- Grafana: `http://127.0.0.1:3001` (Next.js retains port 3000)

Prometheus scrapes `host.docker.internal:8000/metrics` every 15 seconds, with a
5-second timeout. Docker Desktop supplies this host gateway; container localhost
is **not** the host Mac. Grafana's provisioned datasource `repomind-prometheus`
uses Docker service DNS, `http://prometheus:9090`. Configuration and dashboard JSON
are mounted read-only. The provisioned dashboard in folder **RepoMind** refreshes
every 30 seconds, defaults to the last hour, and cannot save UI edits over the
version-controlled JSON.

This topology is for Docker Desktop. Native Linux, VPNs and other network setups
may differ. Verify container-to-host HTTP reachability before relying on scraping.
Do not solve a failed scrape by exposing the backend on `0.0.0.0`. All published
dashboard ports bind only to `127.0.0.1`; access still trusts local users and Docker
workloads. This is not a production authentication or network-isolation design.

Generate harmless real HTTP observations without using models or writing data:

```bash
for i in 1 2 3 4 5; do curl -fsS http://127.0.0.1:8000/health; sleep 15; done
curl -s -o /dev/null http://127.0.0.1:8000/nonexistent-demo-route
```

The eleven panels show scrape health, HTTP rate, 5xx percentage, client errors and
interruptions, HTTP p95, indexing outcomes/p95, hashing/parsing rates, retrieval
p95 and LLM-call p95. Rate panels use five-minute windows and need at least two
samples. Missing data stays missing: zero traffic has no server-error percentage,
whereas observed traffic without server errors has 0%. No latency observations
must not be interpreted as zero latency. Quantiles are bucket estimates and are
unreliable with sparse traffic. Indexing increases are extrapolated and can be
fractional. Scrape UP does not prove the database or Ollama is healthy; historical
samples can remain visible after a backend stops. Indexing/retrieval/LLM panels
need corresponding real operations; fixture-based verification is not model
performance benchmarking. Work counters are not database inventory.

Named volumes `prometheus_data` and `grafana_data` retain samples and Grafana state.
Prometheus retention is seven days with a 1GB time-series size cap (not a strict
cap on all filesystem overhead). Backend counters reset on process restart;
Prometheus rate calculations handle observed counter resets. Local volumes are
not backups. Stop only observability services without touching database data:

```bash
docker compose --profile observability stop grafana prometheus
```

Do not use a Compose-wide `down -v` for observability cleanup.

## The Problem

Understanding an unfamiliar codebase takes time. Developers often need to trace
behavior across files, find the source of a feature, identify relevant tests,
or estimate what a change might affect. Text search is valuable for exact
terms, but it does not always capture intent or explain relationships between
code elements. General-purpose AI tools can also produce convincing answers
without showing whether their evidence is correct.

RepoMind aims to make codebase exploration faster and more trustworthy by
combining syntax-aware code analysis, inspectable retrieval, and answers that
point back to specific source files and line ranges. The backend implements
retrieval and grounded answer generation, including bounded connected evidence.

## Who RepoMind Is For

RepoMind is intended for developers who need to:

- become productive in an unfamiliar repository;
- investigate how a feature works across multiple files;
- locate important symbols, configuration, and tests;
- explore likely code relationships and change impact;
- verify AI-assisted explanations against the original source.

The initial MVP will focus on individual developers working with supported
public Git repositories or repositories already available locally.

## Current Architecture

For component responsibilities, indexing transactions, retrieval architecture,
security boundaries and engineering tradeoffs, see the [architecture guide](docs/architecture.md).

The following building blocks exist today:

```text
Public GitHub HTTPS repository
        |
        v
Source validation
        |
        v
Controlled Git clone
        |
        v
Safe file filtering
        |
        v
File path metadata persistence
        |
        v
Tree-sitter / text parsers
        |
        v
CodeUnit persistence

CodeUnit content
        |
        v
EmbeddingProvider
        |
        v
Sentence Transformers
        |
        v
384-dimensional vector
        |
        v
PostgreSQL + pgvector
```

The indexing service orchestrates these components, then resolves and persists
local import relationships and call hints inside the same indexing savepoint. Failures roll
back derived data; the caller controls the outer transaction.

For answers, query embedding → hybrid retrieval → reranking → bounded outgoing
call expansion → bounded context → local LLM → answer/citation mapping is the
current `/ask` path. Expansion is read-only and does not alter indexing.

## Target v0.1.0 Workflow

The target high-level workflow for the MVP is:

```text
Git repository
    -> safe file filtering
    -> syntax-aware parsing
    -> code, document, and configuration units
    -> local embeddings and searchable metadata
    -> semantic and lexical retrieval
    -> reranking and bounded relationship expansion
    -> local language model
    -> grounded answer with file and line citations
```

This is the target architecture, not the current end-to-end feature set.
Repository contents will continue to be treated as untrusted input and must not
be executed as part of analysis.

## v0.1.0 MVP Scope

The MVP aims to provide:

- ingestion of supported public or local Git repositories;
- safe filtering of irrelevant, generated, binary, oversized, and sensitive
  files;
- syntax-aware extraction of supported functions, classes, imports, and source
  ranges;
- indexing of selected source code, documentation, tests, and configuration
  text;
- local embedding generation and vector search;
- lexical search for exact identifiers, paths, and configuration terms;
- hybrid retrieval that combines semantic and lexical evidence;
- lightweight reranking and bounded dependency-aware retrieval;
- raw search results that can be inspected without invoking an LLM;
- repository question answering through a local LLM by default;
- structured citations containing file, symbol, and line-range information;
- basic Git-aware incremental re-indexing;
- retrieval evaluation using reproducible questions and expected evidence;
- a browser interface for repository onboarding, indexing status, search,
  questions, and citations;
- a reproducible local environment, automated tests, and continuous
  integration.

This section describes intended release scope. Capabilities not listed under
Currently Implemented remain planned.

## Not Included in v0.1.0

The following are intentionally outside the MVP scope:

- production-ready private-repository OAuth or GitHub App integration;
- perfect support for every programming language;
- compiler-grade whole-program analysis or a complete call graph;
- guarantees of exact dependency or change-impact analysis for dynamic
  languages;
- autonomous code modification or execution of analyzed repository code;
- an IDE extension;
- mandatory hosted AI or paid API services;
- a managed commercial vector database;
- large-scale distributed search infrastructure;
- Kubernetes or production cloud deployment;
- multi-agent investigation workflows;
- organization-wide permissions, collaboration, or enterprise administration.

These boundaries keep the first release focused on a small, correct, and
explainable code-intelligence workflow.

## Local-First and Free-First

Local embedding generation is implemented through a provider-independent
interface and Sentence Transformers. The default model is
`sentence-transformers/all-MiniLM-L6-v2`, and the current database schema stores
its 384-dimensional output. Model artifacts may be downloaded into the standard
Sentence Transformers/Hugging Face cache on first use; inference then runs
locally.

Local language-model generation uses Ollama through a provider boundary. Hosted
AI is not required for the intended core MVP, and repository content should not be
sent to hosted models unless a hosted mode is intentionally configured in the
future.

## v0.1.0 Success Criteria

The MVP will be considered successful when a developer can:

- submit a supported public or local repository;
- index useful repository content without executing repository code;
- inspect indexing progress and failures;
- run semantic, lexical, and hybrid searches within a repository;
- inspect raw retrieval results separately from generated answers;
- ask a codebase question and receive an evidence-grounded response;
- open citations that resolve to valid files and line ranges;
- perform basic, clearly qualified dependency-aware investigation;
- re-index changes without unnecessarily reprocessing every unchanged file;
- run the core application locally without a paid AI API;
- reproduce the local environment using documented container configuration;
- run automated tests and continuous-integration checks;
- review recorded retrieval-quality measurements from a reproducible evaluation
  set.

Success will be based on working, testable behavior and valid evidence—not on
unsupported claims, invented benchmarks, or the apparent confidence of
generated text.

## Technology Stack

### Implemented

- Python 3.12+
- FastAPI and Uvicorn
- SQLAlchemy and Alembic
- PostgreSQL 17 and pgvector
- Tree-sitter with Python, JavaScript, and TypeScript grammars
- Sentence Transformers
- Ollama
- Docker Compose
- Optional Redis search caching and advisory indexing-reservation leases
- Next.js App Router, React and TypeScript connectivity interface
- pytest, Ruff, and Mypy
- Prometheus-compatible application metrics endpoint
- Optional local Prometheus/Grafana operational dashboard

### Planned for v0.1.0

- GitHub Actions

Technologies are introduced only when their implementation stage requires
them. RepoMind favors small, testable components over premature infrastructure.

## Run the Backend Locally

Requirements:

- Python 3.12 or newer;
- Docker with Docker Compose;
- Git for repository cloning.

From the repository root, create the local environment file and start the
tracked PostgreSQL/pgvector service:

```bash
cp .env.example .env
docker compose up -d database
docker compose ps
```

The tracked environment template maps PostgreSQL to `127.0.0.1:5433`. Wait for
the `database` service to report healthy, then install and migrate the backend:

```bash
cd backend
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --editable '.[dev]'

set -a
source ../.env
set +a

alembic upgrade head
uvicorn app.main:app --reload
```

Existing installations must also run `alembic upgrade head` to apply migration
0005 (file imports) and 0006 (CodeUnit call hints and endpoint ownership
constraints), and 0007 (nullable file content hashes). No additional service or
dependency is required by those migrations. Migration 0008 adds repository cache
generations; it initializes them to zero without indexing or rebuilding data.
These migrations do not backfill relationships or hashes.

To enable the optional cache for the host-run backend:

```bash
docker compose up -d redis
export REDIS_URL=redis://127.0.0.1:6379/0
```

The pinned Redis service binds only to loopback, has a healthcheck, and uses no
persistence volume, RDB snapshot or AOF. Its 128 MiB cache uses `allkeys-lru`
eviction; even an evicted reservation lease does not bypass PostgreSQL checks.
Unset `REDIS_URL` to disable it. Never expose this unauthenticated development
service publicly. The Python Redis client is a backend dependency; optional refers
to the running service, not whether its client package is installed.

The API is then available at `http://127.0.0.1:8000`. The application requires
`DATABASE_URL` for database-backed endpoints, with migrations current through
0008. Register repositories using the browser form or `POST /repositories` before
requesting indexing separately. The code-unit browser operates on persisted data.

## Run the Frontend Locally

Use Node 24 LTS and npm. From `frontend/`:

```bash
npm ci
cp .env.example .env.local
npm run dev -- --hostname 127.0.0.1 --port 3000
```

Open `http://127.0.0.1:3000`. Start FastAPI separately using the backend
instructions above. The server-only `REPOMIND_API_BASE_URL` defaults to
`http://127.0.0.1:8000`; configure it in `frontend/.env.local` if needed. An
explicit empty value is invalid. Only HTTP/HTTPS origins are accepted, without
credentials, query, fragment or a non-root path. Do not copy database or Redis
credentials into the frontend environment.

Next.js calls `/health` on the server for each page request with no fetch cache,
a five-second timeout and no retries. The browser does not call FastAPI directly,
so this shell requires no backend CORS configuration. The page reports connected,
unavailable, invalid-configuration or unexpected-response states; **Check again**
reloads the page. Connected means FastAPI connectivity, not PostgreSQL, Redis,
indexing or model readiness. The repository form registers public GitHub-shaped
HTTPS URLs and the list shows the latest 100 registrations. Registration does not
verify repository existence, public accessibility or cloneability, and does not
start indexing automatically. Use **Index repository** explicitly; completed
repositories offer **Reindex repository**, and failed runs offer **Try indexing
again**. Ready repositories offer **Ask about this repository**. No separate
raw search interface is included.

The form submits through a Next.js Server Action; backend configuration stays
server-only. Registration and list requests have a five-second timeout and no
automatic retries. If a registration response is lost, its outcome is uncertain:
use **Check again** to inspect the list before submitting again. A successful
registration remains successful even if refreshing the list subsequently fails.

Indexing starts through a Server Action. Status reads use a fixed same-origin
Next.js GET route, keeping the FastAPI origin server-only. Initial page rendering
discovers the latest persisted jobs, so reload resumes observation without
localStorage. **Not indexed** means no indexing run is recorded. **Pending** and
**Indexing…** mean the backend reports pending/running. **Ready** means the latest
run completed with code units available; it does not check Ollama or guarantee
retrieval quality. A completed run with zero code units is labeled **Completed —
no searchable code units found**. Completed rows show **Indexed snapshot — Files /
Code units**; counts are hidden during a new run and after failure, not presented
as progress. A previous completed snapshot may still be available during or
after a failed reindex.

One shared polling loop batches only active repositories, waiting three seconds
after a read finishes. It stops at completed/failed, pauses in hidden tabs, and
cleans up on navigation. Read failures retain the last known state, back off to
six/twelve seconds, and pause automatic polling after three consecutive failures.
**Refresh status** reads state without starting work and also discovers jobs
started elsewhere. Repository-list changes requiring rediscovery ask for a page
reload. An ambiguous start response is never automatically retried: the UI
discovers status and keeps starting disabled while its outcome is unresolved.
An unchanged old job or no job does not establish that the POST failed.

Failed jobs display generic feedback, not logs or invented failure reasons:
**Indexing failed. No changes from this run were committed.** Job error details
are not persisted. In-process BackgroundTasks remain non-durable: abrupt backend
termination can leave pending/running jobs indefinitely. Polling/reloading does
not recover them; there is no automatic stale-job recovery or durable queue.

The selected Q&A workspace sends one independent question to the existing
grounded `/ask` pipeline. It is enabled only for a currently known completed run
with searchable code units and no stale status or unresolved indexing request.
Nonempty evidence requires the backend's local Ollama provider and configured
`qwen2.5-coder:3b` model. Answers render as escaped plain text, preserving textual
evidence markers. Markers matching structured citations are keyboard-operable
buttons; unknown markers remain plain text. A source-button list also provides
access to every returned citation. One inline viewer shows repository-relative
path, nullable symbol, the original 1-based inclusive cited range, and escaped
indexed source in a plain-text code block.
There is no token streaming, answer cache, conversation persistence, or prior-turn
context. Empty evidence is a valid insufficient-evidence answer, not a UI error.

The **View repository overview** action is available before Q&A readiness. The
read-only `GET /repositories/{repository_id}/overview` endpoint reports indexed
File and CodeUnit counts, named CodeUnits, CodeUnits by language/category and
kind, and the latest indexing attempt. These fields come from one PostgreSQL
statement snapshot, without loading source content or embeddings. A canonical
decimal-string `index_generation` preserves BIGINT precision; it identifies
snapshot changes, not the number of successful indexing attempts.

Language/category counts use stored CodeUnit labels: python, javascript,
typescript, documentation and config; other stored languages share one `other`
bucket. These are **code-unit counts, not files by language**. Kind counts use
class, config, document, function and import. Named CodeUnits have a non-null
symbol and may repeat names or represent documentation sections; they are not a
unique-symbol inventory. Files may exist without CodeUnits, and excluded or
unsupported source is not evidence of complete repository coverage.

The overview separates the latest attempt from currently persisted indexed
data: pending, running or failed reindexing can coexist with an earlier snapshot.
This does not relax Q&A readiness. Selection, relevant observed indexing
transitions, and explicit refresh actions update the overview through the
existing status coordinator; unchanged polls do not trigger overview requests.
There is no second polling loop or historical snapshot dashboard. Data is
last-observed, not live monitoring; external changes require an existing status
observation or manual refresh. Loading/error states never invent zero counts.
The fixed same-origin Next handler validates a bounded 64 KiB response, uses
no-store requests and a five-second downstream timeout (seven seconds in the
browser). No Redis or model is needed for overview reads.

Each `/ask` citation additionally contains `source_preview` and
`source_preview_truncated`. The preview is an exact prefix of the indexed
CodeUnit content, bounded to 4,000 Unicode code points and 100 LF-delimited
source lines. A final newline is retained; boundary lines may be partial.
Truncation is labeled separately and does not change the original cited range.
This is an **indexed-source preview**, not necessarily the context slice seen
by the LLM: context budgeting may have shown less source, or only metadata.
It does not prove that every generated claim is semantically supported.

Previews arrive with the answer, with no source-fetch endpoint, filesystem read,
GitHub fetch, or additional model call. They remain paired with that answer and
are not a live view after reindexing or a historical snapshot service. A new
question, repository change, or readiness loss clears the viewer. No source or
answer history is persisted. Preview text is included only for structured
citations; the existing 1 MiB frontend response ceiling still applies.

Ask requests have a 180-second downstream timeout and a 190-second browser
timeout; deployment limits may terminate requests sooner. The Next route accepts
at most 32 KiB of JSON and rejects backend responses larger than 1 MiB rather
than displaying partial answers. Browser fetch metadata rejects cross-origin
requests; when absent, strict JSON and no CORS retain the browser boundary.
No brittle public-origin comparison or forwarded-host trust is added; this is
not authentication. Switching repositories, losing
readiness, or navigating away stops waiting and suppresses stale results, but
does not guarantee that backend/Ollama computation stops. Requests are never
automatically retried. The UI does not claim which index snapshot an answer used.

Frontend checks:

```bash
npm run test
npm run lint
npm run typecheck
npm run build
```

The build does not require FastAPI to be running. `typecheck` generates Next.js
route types before checking TypeScript. Keep the generated `next-env.d.ts` locally;
the current scaffold ignores it along with `.next/`, dependencies and local env
files. Commit the npm lockfile for reproducible installs.

## Current API

### Repository Registration and Listing

`POST /repositories` accepts only `{"source":"https://github.com/owner/repo"}`
(string, at most 2,048 characters). It returns HTTP 201 with `id`, `name`, `source`
and timezone-aware `created_at`. The name is derived from the repository component.
No job, clone, file scan, embedding or model call is performed.

New registrations require GitHub HTTPS URLs with owner/repository paths. Owner
and repository identity are lowercased; an optional `.git` suffix and trailing
slash are removed. An explicit standard HTTPS port is accepted. Credentials,
query/fragment, nonstandard ports, controls/whitespace, encoded paths, dot paths,
subpaths and local sources are rejected. Validation is structural only; no
GitHub request is made. Invalid requests return 422; duplicate canonical sources
return 409. PostgreSQL source uniqueness protects concurrent new registrations.

Historical source values are not normalized or rewritten. A historical
noncanonical value can coexist with a new canonical registration of the same
GitHub identity; raw-string uniqueness does not guarantee historical semantic
deduplication.

`GET /repositories` returns `{"items":[...],"limit":100,"offset":0}` with the same
four public metadata fields per item. `limit` defaults to 100 (range 1–100) and
`offset` defaults to zero (nonnegative). Ordering is `created_at DESC, id DESC`.
No generation, indexing state, counts or source content is returned. The browser
shows stored sources as text, including historical non-GitHub values.

### Repository Impact

`GET /repositories/{repository_id}/impact` accepts required `path` (exact relative
POSIX path, 1–2,000 characters), optional `symbol` (exact non-whitespace name,
1–2,000 characters), and `limit` (default 20, range 1–100). Controls and malformed
paths are rejected; accepted spelling is preserved. Missing repositories, files,
or symbols return 404. Multiple exact symbol matches in the file return 409,
without guessing by kind or line range. Invalid input returns 422.

File results are ordered by path then File ID. Caller results are ordered by path,
start line, descending end line, kind, then CodeUnit ID; identities are unique.
Recursive self-calls are excluded. At most `limit` items are returned, with
`truncated=true` when an additional stored direct dependent exists. Valid targets
without incoming hints return 200 with an empty `items` list.

### Repository Questions

`POST /ask` accepts JSON with `repository_id`, `q` (1–2,000 characters, with
non-whitespace content), and optional `limit` (default 10, range 1–100).
It returns `answer` and structured `citations` for evidence actually included in
the formatted context. The fixed evidence budget follows the dependency-expansion
policy above; response and citation formats are unchanged by expansion.

### Health

```http
GET /health
```

Returns:

```json
{"status": "ok"}
```

### Repository Code Units

```http
GET /repositories/{repository_id}/code-units
```

- `repository_id`: required repository UUID.
- `kind`: optional single-value filter: `class`, `function`, `import`,
  `document`, or `config`.
- `limit`: optional result limit, default `100`, minimum `1`, maximum `500`.
- `offset`: optional non-negative offset, default `0`.

The response contains `items`, `limit`, and `offset`. Each item contains:

```text
id, file_id, path, kind, language, start_line, end_line, symbol_name
```

Results are ordered deterministically and scoped to the requested repository.
The endpoint returns metadata only; it does not return CodeUnit content or
perform search.

## Vector Storage Note

CodeUnit embeddings are nullable `vector(384)` values. PostgreSQL uses an HNSW
index with `vector_cosine_ops`; existing units may remain unembedded. Semantic
retrieval excludes missing/zero vectors; outgoing-call expansion can include a
persisted neighbor without computing a new embedding.

## Safety and Trust Principles

The current ingestion and parsing components enforce these boundaries:

- analyzed repository code is not executed;
- repository source, documentation, configuration, and embedded instructions
  are treated as untrusted data;
- remote cloning is limited to validated public GitHub HTTPS sources and uses a
  controlled, non-interactive Git invocation;
- symlinks, special files, likely secrets, binaries, oversized files, and
  dependency/generated directories are excluded during discovery;
- database operations use SQLAlchemy or fixed migration SQL rather than SQL
  assembled from repository content;
- secrets, cloned repositories, database data, model files, and generated
  caches stay outside version control.

Discovery defaults to 1 MiB per file, 50,000 observed directory entries,
5,000 admitted files and 50 MiB of admitted file bytes. Every observed entry
counts, including excluded entries; excluded directories are not traversed.
Zero-byte and unsupported text candidates count toward the admitted-file limit.
Excluded files do not count toward admitted file/byte totals. Directory enumeration
is bounded and budget overflow fails the entire indexing attempt, never producing
a partial scan that could be mistaken for deleted files. A failed reindex retains
the previous snapshot and generation through the existing transaction boundaries.

Current retrieval and RAG protections:

- keep retrieved evidence separate from system instructions;
- instruct the model to ground generated answers in repository evidence;
- preserve paths, symbols, and line ranges through retrieval and citations;
- keep retrieval testable independently of an LLM;
- return deterministic insufficiency for empty context and instruct the model
  to acknowledge unsupported questions;
- qualify dependency and impact analysis where dynamic-language behavior makes
  certainty impossible.

The application controls the SYSTEM message; questions and repository evidence
remain in the USER message. README text, comments and role-looking source strings
are untrusted data, not application instructions. Context is bounded to 8,000
characters for `/ask`. Structured citations map only included evidence IDs to
their original metadata; unknown textual markers remain in the raw answer.
Neither prompt wording nor deterministic mock-based adversarial tests guarantee
model compliance or semantic support for a claim.

These controls are not a complete sandbox or resource quota. Cloning has a timeout
but no byte/disk quota. Binary detection is prefix-based. Source-code units and
aggregate embedding characters have no separate size limit beyond admitted input;
nested units can repeat content. Filesystem race protections are not full process
isolation. Discovery budgets do not bound every downstream allocation.

## Retrieval benchmark

The expanded, version-2 benchmark contains 24 answerable questions: 12 for the
committed Atlas Service fixture and 12 for Parcel Service. The original ten Atlas
questions, corpus and measured `baseline.json` remain unchanged. Parcel adds
JavaScript validation, totals and local service imports, TypeScript retry policy,
YAML settings and documentation. Categories remain conceptual, exact and structural.

Expected evidence is manually curated as repository/path/symbol references and
checked against real parser output. All listed targets are required. A null symbol
means any unit in the named file, not exact-snippet relevance. Repository ownership
is checked before scoring; matching paths and symbols in another repository do
not count. Recall@1/3/5/10 and MRR through rank 10 reuse existing metrics. Reports
include overall, per-repository and per-category macro averages and group counts.
They fingerprint canonical dataset content and relative corpus paths/content;
failed runs do not produce a successful complete report.

Automated tests use fake embeddings and controlled reranking. Their scores validate
the machinery, not model quality. Retrieval evaluation measures evidence retrieval,
not semantic answer correctness or claim-level citation support. No generation or
Ollama call is involved. Inactive reranking is explicitly labeled as fallback (or
no candidates), not an active-reranker quality measurement.

### Measured retrieval comparison

[Full report with per-question rankings](backend/tests/fixtures/retrieval_evaluation/comparison_v2.json)

One offline run used the same 24 questions, 33 expected targets, indexed snapshots
and query vectors for all four strategies. Both reranking paths scored all 24
questions independently with no fallback. Values are question-level macro averages.

| Strategy | Recall@1 | Recall@3 | Recall@5 | Recall@10 | MRR@10 |
|---|---:|---:|---:|---:|---:|
| Semantic | 0.520833 | 0.895833 | 0.972222 | 1.000000 | 0.746528 |
| Hybrid | 0.520833 | 0.895833 | 0.972222 | 1.000000 | 0.746528 |
| Reranked | 0.645833 | 0.854167 | 0.958333 | 1.000000 | 0.843750 |
| Dependency-expanded | 0.645833 | 0.854167 | 0.958333 | 1.000000 | 0.843750 |

Semantic and hybrid returned identical ranked references for all questions.
Compared with hybrid, reranking moved the first relevant result earlier for five
questions and tied on 19. Recall@1 improved on four and tied on 20. Retrieving
all required evidence early was harder. Recall@3 fell on two questions and tied
on 22. Recall@5 rose on one, fell on two and tied on 21. All strategies found
all labeled targets by rank ten on these two small fixtures.

MRR rose from 0.833333 to 0.916667 on Atlas and from 0.659722 to 0.770833 on
Parcel. Conceptual MRR rose from 0.491667 to 0.675000, exact from 0.928571 to
1.000000, and structural stayed at 0.928571. Expansion changed one recorded
ranking. For `token-prefix-removal`, `authenticate_user` replaced
`register_routes` at rank ten. All measured metrics tied with direct reranking.

These results compare complete pipelines. Semantic retrieves ten results. Hybrid
fuses up to 30 per branch. Both reranking paths request up to 60 per branch and
score up to 20 fused candidates. Expansion also looks up outgoing calls and
can replace up to three tail results. Different candidate pools prevent attributing
every change to a single component. This small benchmark does not establish
general superiority, latency or answer quality.

The run used all-MiniLM-L6-v2 and ms-marco-MiniLM-L-6-v2 on Apple MPS with
Python 3.13.7, Sentence Transformers 6.0.1, PostgreSQL 17.11 and pgvector 0.8.6.
The report records loaded revisions and client package versions. The historical
ten-question baseline uses a different question set.

### Reproduce the comparison

Optional real-provider execution requires already-cached local models, explicit
opt-in and a disposable migrated PostgreSQL/pgvector database. Use a database named
`repomind_test_*` (or the existing `repomind_day52_ci` convention); never use the
development database. Specify one host, a port and the database name in the
PostgreSQL URL, without query parameters or a fragment. These fields take
precedence over `PGHOST`, `PGPORT` and `PGDATABASE`. Unset `PGHOSTADDR`,
`PGSERVICE` and `PGSERVICEFILE` to prevent inherited address or service selection.
The evaluator checks `current_database()` against the selected name before staging.
These checks cannot prove disposability. Successful stdout contains one JSON
document. Human-readable summaries and diagnostics go to stderr.
From `backend`, with `EVALUATION_TEST_DATABASE_URL` set explicitly to that database:

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 \
  .venv/bin/python -m app.retrieval_evaluation --real \
  --database-url "$EVALUATION_TEST_DATABASE_URL" --dataset expanded
```

The expanded run also evaluates dependency expansion using production settings.
JSON output records model/package identities, corpus fingerprints, completion
counts and stable ranked references. Evaluation-owned writes are rolled back and
connections disposed on success and failure. No models are downloaded. For the
legacy ten-question workflow select `--dataset legacy`; only that mode accepts
`--write-baseline`, still subject to its existing control/fallback checks. Expanded
results cannot overwrite the historical baseline. Automated tests recompute the
published metrics from recorded references without loading models.

## Project Status

RepoMind is under active development. The ingestion, parsing, persistence,
code-unit inspection, local embedding, and pgvector storage foundations are
implemented and tested. The indexing pipeline also records conservative local
file-import relationships and bounded local call hints. `/ask` now supplements
direct retrieval with bounded, one-hop outgoing-call evidence.
