# RepoMind

[![CI](https://github.com/Savanjadav/RepoMind/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/Savanjadav/RepoMind/actions/workflows/ci.yml)
[![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-3776AB)](backend/pyproject.toml)
[![Next.js 16](https://img.shields.io/badge/Next.js-16-18181B)](frontend/package.json)

**AI-powered codebase intelligence for developers exploring unfamiliar repositories.**

RepoMind turns a public GitHub repository into searchable code, documentation and dependency information. Ask how a feature works, follow a citation to its file and line range, and read the indexed source alongside the answer. Embeddings, reranking and answer generation run locally.

[Quick start](#quick-start) · [Walkthrough](#try-it) · [Architecture](docs/architecture.md) · [Retrieval results](#retrieval-benchmark) · [API](#api-overview)

| Engineering result | Evidence |
|---|---|
| **2,047 backend tests passed** | [Verified CI run](https://github.com/Savanjadav/RepoMind/actions/runs/50584252375) at commit `dda7615`, including four end-to-end API workflows. The frontend job also passed. |
| **96 completed retrieval evaluations** | Four configurations × 24 questions across two small fixture repositories. |
| **13.02% relative improvement in MRR@10** and **12.5 percentage points higher Recall@1** | Reranked versus hybrid retrieval on those fixtures. Recall@3 and Recall@5 fell. These measurements concern evidence ranking, not answer accuracy. |

## What you can do

Finding the entry point to a feature is often easier than tracing what happens next. A route may delegate validation to a helper, read configuration elsewhere and document its failure behavior in a README. RepoMind retrieves those different kinds of evidence together.

**In the web application**

- Register a public GitHub repository and explicitly start indexing. Follow the job from reservation through completion or failure.
- Inspect the latest attempt alongside stored file counts and code units grouped by language and kind.
- Ask a question and open an inline citation to check the source. Each question stands alone.
- Reindex after upstream changes. Unchanged files keep their code units and embeddings.

**Through the API** you can also inspect semantic matches directly, page through code-unit metadata and find files or callers that may depend on a selected file or symbol. The web application has no dedicated raw search or impact browser.

## Try it

After [starting the application](#quick-start), follow a small Python example from registration to source inspection.

1. Open [RepoMind](http://127.0.0.1:3000) and check that FastAPI is connected.
2. Enter `https://github.com/navdeep-G/samplemod` and choose **Add repository**. Registration saves metadata without cloning or checking access.
3. Choose **Index repository**. Wait for **Ready**, which means the latest completed run has searchable units.
4. Select **View repository overview** and inspect the language and unit distributions.
5. Choose **Ask about this repository** and submit **Where is `get_hmm` defined and what does it return?**
6. Open a linked evidence marker or a source button. Compare the answer with the indexed preview and the function in [sample/core.py](https://github.com/navdeep-G/samplemod/blob/master/sample/core.py).

The example question comes from actual upstream source. The repository can change after indexing. A preview belongs to the answer that returned it and may differ from both live GitHub content and the shorter excerpt sent to the model.

## How it works

Next.js uses Server Actions for registration and indexing, and fixed same-origin routes for status, overview and questions. Its server-only client calls FastAPI. The Python backend is a modular monolith with in-process indexing tasks and local embedding and reranking providers. PostgreSQL owns the indexed snapshot and job state.

```mermaid
flowchart TB
    Web["Browser"] --> Next["Next.js server"]
    Next -->|HTTP| API
    subgraph Backend["FastAPI process"]
        API["API routes"] -->|Index| Index["Clone, filter and parse"]
        Index --> Units["CodeUnits, local embeddings and graph edges"]
        API -->|GET /search| Search["Semantic search"]
        API -->|POST /ask| Ask["Hybrid retrieval"]
        Ask --> Rank["Local reranking and bounded call expansion"]
        Rank --> Context["Grounded context"]
        Ask -->|No candidates| Context
    end
    Index -->|Git over HTTPS| GitHub["Public GitHub repository"]
    Units --> DB["PostgreSQL + pgvector"]
    Search -->|Query| DB
    Ask -->|Query| DB
    Rank -->|Call edges| DB
    Context -->|Evidence included| Ollama["Local Ollama HTTP service"]
    API -.-> Redis["Optional Redis cache and leases"]
    Grafana["Optional Grafana"] -.-> Prom["Optional Prometheus"]
    Prom -.->|Scrape metrics| API
```

**Indexing.** Tree-sitter extracts structural units such as functions, classes and imports from Python (`.py`), JavaScript (`.js`, `.jsx`) and TypeScript (`.ts`). Separate parsers handle Markdown, reStructuredText, plain text, JSON, YAML, TOML, INI, CFG and selected documentation and configuration filenames. A CodeUnit carries content, language, optional symbol and original line range. An admitted file can have no searchable units.

**Search.** On a cache miss, `GET /search` embeds the query and ranks CodeUnits by cosine distance using pgvector. It returns semantic matches without generating an answer.

**Questions.** `POST /ask` combines semantic and lexical rankings using Reciprocal Rank Fusion. The cross-encoder scores candidates, with hybrid order retained on a supported reranker availability failure. Bounded expansion can add outgoing callees. Empty candidates skip both scoring and graph lookup. The formatter fits evidence into 8,000 characters. If nothing fits, the generator returns a fixed insufficiency answer without calling Ollama.

See the [architecture guide](docs/architecture.md) for transaction boundaries, schema diagrams, provider contracts and failure paths.

## Retrieval benchmark

The [published comparison](backend/tests/fixtures/retrieval_evaluation/comparison_v2.json) used real local models, shared query embeddings and the same indexed snapshots for all four configurations. The [dataset](backend/tests/fixtures/retrieval_evaluation/evaluation_v2.json) has 33 expected evidence targets across 24 questions about Atlas and Parcel.

Recall@K measures the average fraction of each question’s targets retrieved in the first K results. MRR@10 rewards placing the first relevant result near the top and scores a miss as zero.

| Pipeline | Recall@1 | Recall@3 | Recall@5 | Recall@10 | MRR@10 |
|---|---:|---:|---:|---:|---:|
| Semantic | 0.520833 | 0.895833 | 0.972222 | 1.000000 | 0.746528 |
| Hybrid | 0.520833 | 0.895833 | 0.972222 | 1.000000 | 0.746528 |
| Reranked | 0.645833 | 0.854167 | 0.958333 | 1.000000 | 0.843750 |
| Dependency-expanded | 0.645833 | 0.854167 | 0.958333 | 1.000000 | 0.843750 |

Reranking moved the first relevant evidence earlier on average. Against hybrid retrieval, MRR@10 rose by **0.097222** and Recall@1 rose by **12.50 points**. Recall@3 fell by **4.17 points** and Recall@5 by **1.39 points**. Semantic and hybrid tied on all aggregates. Expansion changed one ranking but tied direct reranking on these metrics. Both reranking paths scored all 24 questions without fallback.

At depth ten, semantic search takes up to ten results. Hybrid considers up to 30 per branch. Both reranked pipelines consider up to 60 per branch and score up to 20 fused candidates. Expansion can replace up to three tail results. Different pools prevent isolating the effect of the cross-encoder. All configurations reached the Recall@10 ceiling on these small synthetic fixtures. The comparison establishes neither general superiority nor generation quality, citation entailment, latency or throughput.

<details>
<summary>Reproduce the comparison with cached models and a disposable database</summary>

The run used all-MiniLM-L6-v2 and ms-marco-MiniLM-L-6-v2 on Apple MPS with
Python 3.13.7, Sentence Transformers 6.0.1, PostgreSQL 17.11 and pgvector 0.8.6.
The report records loaded revisions and client package versions. The historical
ten-question baseline uses a different question set.

Optional real-provider execution requires already-cached local models, explicit
opt-in and a disposable migrated PostgreSQL/pgvector database. Use a database named
`repomind_test_*` (or the existing `repomind_day52_ci` convention); never use the
development database. Specify one host, a port and the database name in the
PostgreSQL URL, without query parameters or a fragment. These fields take
precedence over `PGHOST`, `PGPORT` and `PGDATABASE`. Unset `PGHOSTADDR`,
`PGSERVICE` and `PGSERVICEFILE` to prevent inherited address or service selection.
The evaluator checks `current_database()` against the selected name before staging.
These checks cannot prove disposability. In an isolated shell, verify the actual database identity and host before migrating. Set `DATABASE_URL` and `EVALUATION_TEST_DATABASE_URL` to that disposable URL and run `python -m alembic upgrade head` from `backend/` with the virtual environment active. Do not load development settings. Successful stdout contains one JSON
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

</details>

## Engineering highlights

| Engineering problem | Implemented approach and tradeoff |
|---|---|
| A failed reindex could destroy a usable snapshot | [Indexing](backend/app/repository_indexing.py) updates files, vectors and edges together under a savepoint. Failed work preserves the previous snapshot. Cloning and hashing still cost work on every run. |
| A change in one file can affect unchanged callers | SHA-256 hashes allow embedding reuse while the [call analyzer](backend/app/code_relationships.py) and [import resolver](backend/app/import_relationships.py) reconcile the graph across the repository. Composite database keys constrain endpoints to their repository. |
| Concurrent indexing and stale search results | [PostgreSQL locks and job checks](backend/app/indexing_jobs.py) serialize reservations per repository. [Redis](backend/app/redis_cache.py) optionally caches successful search responses under snapshot generations and supplies short advisory leases. |
| A model can invent a path or line number | [Citation mapping](backend/app/citations.py) derives metadata from included evidence IDs. Unknown markers stay plain text. Readers can verify the claim against source. |
| Real inference is expensive to repeat in CI | Provider interfaces allow deterministic test substitutes. A separate [evaluation harness](backend/app/retrieval_evaluation.py) records real retrieval rankings for offline integrity checks. |

## Technology stack

| Layer | Components |
|---|---|
| Web | Next.js 16 App Router, React 19, TypeScript |
| API and persistence | Python 3.12+, FastAPI, Uvicorn, SQLAlchemy, Psycopg, Alembic |
| Code intelligence | Tree-sitter, Sentence Transformers, PostgreSQL 17 with pgvector |
| Generation | Ollama with `qwen2.5-coder:3b` |
| Optional services | Redis, Prometheus, Grafana |

## Quick start

Use Git, Docker with Compose, Python 3.12 or newer, Node 24 with npm and a local Ollama installation for Q&A. The commands use Bash or Zsh. Compose runs the supporting services. Start FastAPI, Next.js and Ollama separately.

### 1. Configure local services

```bash
git clone https://github.com/Savanjadav/RepoMind.git
cd RepoMind
cp -n .env.example .env
```

Review the local file before using it. The copy commands preserve existing files. Set private development values for `POSTGRES_DB`, `POSTGRES_USER` and `POSTGRES_PASSWORD`. Make sure `DATABASE_URL` points to that database using the matching credentials and host port. The template sets `POSTGRES_PORT=5433`. Compose falls back to **5432** if the variable is absent. Check for shell overrides and port conflicts.

If the PostgreSQL volume already exists, reuse its initialized database and credentials. Changing PostgreSQL initialization variables in `.env` does not update an existing database.

```bash
docker compose up -d database redis
docker compose ps
```

Wait for the services to become healthy. The [Compose file](compose.yaml) uses a PostgreSQL image with pgvector. For database-only startup use `docker compose up -d database` and leave `REDIS_URL` empty or run `unset REDIS_URL` **after** loading the environment below. The example enables Redis.

### 2. Install and migrate the backend

From the repository root, use a fresh shell environment dedicated to this local instance. Substitute your Python executable if using another supported version. Source only a trusted, shell-compatible file. Check the database destination before applying migrations. For database-only startup insert `unset REDIS_URL` after `set +a`.

```bash
python3.12 -m venv backend/.venv
source backend/.venv/bin/activate
python -m pip install --upgrade 'pip==26.2'
python -m pip install --editable './backend[dev]' 'SQLAlchemy==2.0.52'
set -a
source .env
set +a
cd backend
python -m alembic upgrade head
python -m alembic current
```

This uses the SQLAlchemy selection exercised by CI. The migrations enable the vector extension and bring the schema through `0008`. Existing installations also need the upgrade. Relationship and hash migrations do not backfill old snapshots. Reindex explicitly.

### 3. Prepare local models

With Ollama installed and running on loopback port 11434, use a separate terminal to provision the answer model. If the desktop service is absent, start `ollama serve` in its own terminal.

```bash
ollama pull qwen2.5-coder:3b
ollama list
```

Sentence Transformers can download weights on first use. Indexing and query retrieval use `sentence-transformers/all-MiniLM-L6-v2` (384 dimensions). Reranking loads `cross-encoder/ms-marco-MiniLM-L-6-v2` when candidates need scoring. Allow for initial network access, disk space and model initialization. Cached weights support local inference. Cloning public repositories still requires network access.

### 4. Start the API and web application

Start FastAPI from `backend/` in the activated terminal.

```bash
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Check [API health](http://127.0.0.1:8000/health). Keep this process running. Restarts and automatic reloads can interrupt in-process indexing.

Start Next.js in another terminal from the repository root.

```bash
cd frontend
npm ci
cp -n .env.example .env.local
npm run dev -- --hostname 127.0.0.1 --port 3000
```

Open **[http://127.0.0.1:3000](http://127.0.0.1:3000)** and [try the walkthrough](#try-it). The frontend server uses `REPOMIND_API_BASE_URL`, defaulting to `http://127.0.0.1:8000`. Keep database and Redis credentials out of the frontend.

<details>
<summary>Troubleshooting registration, indexing, models and cached results</summary>

- **Connected** checks the API, not database or model readiness. Confirm the port, database health and Alembic revision separately. Set the frontend API origin without credentials, path, query or fragment. An explicit empty value is invalid.
- **Lost response** after adding a repository? Use **Check again** before submitting again. For uncertain indexing starts, use **Refresh status**. The UI avoids automatic mutation retries. Reloading resumes observation of persisted jobs.
- **Progress** shows pending, running, completed or failed. The shared poller waits three seconds after each active read, pauses in hidden tabs, backs off on failures and pauses after three consecutive failures. Refresh manually to rediscover external changes. Reloading cannot recover a stranded job.
- **Completed with no searchable units** can occur for empty or unsupported files. The overview counts units by language and kind, not files or unique symbols. It separates the latest job from stored data. A failed reindex can leave a usable snapshot even though the UI requires a known completed run with units for Q&A. Use **Try indexing again** after resolving the failure.
- **Ready but generation unavailable**? Check the Ollama service and model list. The client defaults to 120 seconds per blocking socket operation. The Next.js ask route waits up to 180 seconds downstream and the browser up to 190 seconds. Stopping the browser request need not stop backend work. The route bounds input to 32 KiB and backend output to 1 MiB.
- **Source changes** require **Reindex repository**. Renames count as removal and addition. Legacy null hashes trigger refresh. A changed file retains its File ID but replaces its units. Unchanged snapshots preserve IDs and generation. Hashes cannot detect parser or model revisions. Changing embedding spaces may require rebuilding all vectors, even at the same dimension.
- **Redis** caches only successful `/search` responses for 300 seconds, up to 512 KiB. Hits skip embedding. Older generations expire naturally. Concurrent misses can duplicate work. A five-second owner-checked lease covers reservation only. Supported Redis outages fall back to PostgreSQL-backed operation. Keep this unauthenticated, nonpersistent 128 MiB service private. Administrative snapshot changes must advance generation. Bump the cache schema version for changed search semantics and use a fresh namespace after independently restoring PostgreSQL.

</details>

<details>
<summary>Optional Prometheus and Grafana setup, metric interpretation and shutdown</summary>

The optional `observability` Compose profile provisions Prometheus and the
**RepoMind — Operational Overview** Grafana dashboard. It uses existing metrics;
it does not add application instrumentation, exporters, alerts or real-model calls.

Use the single loopback backend process from Quick Start. The documented topology uses Docker Desktop on macOS with native ARM64 support.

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

Avoid a Compose-wide `down -v` for observability cleanup.

**Metric reference**

Inspect the process-local counters with `curl http://127.0.0.1:8000/metrics`. Scraping requires no database, Redis or model initialization.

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
above. No alerts or multiprocess collector are included. Restrict scrape access to trusted
networks; this endpoint has no added authentication and exposes operational data.

</details>

### Stop local services

Wait for active jobs to finish. Stop the host processes you started with Ctrl+C. From the repository root, stop the services you used with `docker compose stop database redis` or `docker compose stop database`. This keeps the database volume. Stop optional monitoring separately as described above.

## API overview

Open [FastAPI’s interactive documentation](http://127.0.0.1:8000/docs) for request schemas. The metrics endpoint is excluded from OpenAPI.

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | Check API connectivity |
| GET | `/metrics` | Scrape Prometheus metrics |
| POST | `/repositories` | Register a GitHub source |
| GET | `/repositories` | List repository metadata |
| POST | `/repositories/{repository_id}/index` | Reserve a background job |
| GET | `/repositories/{repository_id}/indexing-jobs/{job_id}` | Poll an exact job |
| GET | `/repositories/indexing-summary` | Batch latest job and snapshot counts |
| GET | `/repositories/{repository_id}/overview` | Inspect persisted aggregates and latest attempt |
| GET | `/repositories/{repository_id}/code-units` | Page through CodeUnit metadata |
| GET | `/repositories/{repository_id}/impact` | Inspect incoming imports or direct callers |
| GET | `/search` | Retrieve semantic matches |
| POST | `/ask` | Return a grounded answer and structured citations |

<details>
<summary>Example requests, pagination, job status and errors</summary>

Register once, or use the existing ID from `GET /repositories` if you followed the walkthrough.

```bash
curl -sS http://127.0.0.1:8000/repositories \
  -H 'Content-Type: application/json' \
  -d '{"source":"https://github.com/navdeep-G/samplemod"}'
```

Use the returned `id` as `repository_id`. Registration returns 201. Only a GitHub HTTPS owner/repository path is accepted, with optional standard port, trailing slash or `.git` suffix. The canonical source is lowercased. Invalid input returns 422 and duplicate canonical sources return 409. Historical values are not rewritten. The list returns newest first with `limit` 1–100 (default 100) and nonnegative `offset`.

POST to the index path for that ID. A 202 response supplies a pending job UUID and a `Location` to poll. Busy or active repositories return 409. The summary accepts 1–100 repeated `repository_id` parameters, deduplicates them and returns 404 if any are missing. Counts appear only for completed latest jobs. The overview separately exposes persisted counts and a decimal-string `index_generation` to preserve BIGINT precision.

After indexing, replace the placeholder with the repository UUID.

```bash
curl -sS http://127.0.0.1:8000/ask \
  -H 'Content-Type: application/json' \
  -d '{"repository_id":"<repository-uuid>","q":"Where is get_hmm defined and what does it return?","limit":10}'
```

Search takes query parameters and ask takes JSON. Both require a repository UUID and nonblank `q` of 1–2,000 characters. The result limit defaults to 10 (1–100). Missing repositories return 404. Ask maps model unavailability to 503, timeouts to 504 and invalid provider responses to 502.

Code-unit inspection returns metadata without content. Use `kind` (class, function, import, document or config), `limit` (default 100, maximum 500) and nonnegative `offset`.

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

</details>

## Testing and continuous integration

[GitHub Actions](.github/workflows/ci.yml) runs on pull requests and pushes to `main`. Backend checks cover formatting, lint, types, migrations, PostgreSQL, Redis and pytest. The JUnit gate rejects empty results, failures, errors and skips, and requires [four API workflows](backend/tests/test_api_end_to_end.py) covering repository isolation, duplicate registration, failed reindexing and empty evidence. Deterministic providers keep those tests independent of real inference. Frontend CI checks lint, types, tests and a production build.

<details>
<summary>Local checks and isolated integration test requirements</summary>

Run the static checks from the root with the backend virtual environment active.

```bash
python -m ruff format --check backend
python -m ruff check backend
python -m mypy backend
```

Run the frontend checks from `frontend/` after `npm ci`.

```bash
npm run lint
npm run typecheck
npm run test
npm run build
```

Typechecking generates Next.js route types. The production build does not require a running API.

**Full backend verification requires disposable services.** Prefer the isolated [CI workflow](.github/workflows/ci.yml). Some tests commit across independent sessions. Never reuse development services or source the development environment for this run.

1. Start fresh, isolated PostgreSQL/pgvector and Redis instances on unused ports. Use a fresh shell. Unset inherited PostgreSQL service and address overrides including `PGHOSTADDR`, `PGSERVICE` and `PGSERVICEFILE`.
2. Set `DATABASE_URL` and `DAY52_TEST_DATABASE_URL` to the same explicit disposable database URL. CI uses `repomind_day52_ci` inside its isolated service. Local workflow tests require the `repomind_day52_` prefix. For the complete suite, use a name such as `repomind_day52_ci_<unique_suffix>` with lowercase letters, digits or underscores in the suffix. The retrieval evaluation guard also requires a purpose such as `ci`, `test`, `tests` or `verify`. Set `TEST_REDIS_URL` to disposable Redis and clear `REDIS_URL`.
3. Set `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1` and `HF_HUB_DISABLE_TELEMETRY=1`. Verify both URLs, host ports and the actual `SELECT current_database()` result before migrating. A name alone cannot prove isolation.
4. Only after confirming isolation, run `python -m alembic upgrade head` from `backend/`. Verify revision `0008`, the vector extension and Redis PING. From the root of that isolated setup, use the workflow’s pytest invocation and JUnit gate. Remove only resources created for this run.

</details>

## Privacy, security and limitations

**Cost and data flow.** The default stack requires no paid AI API. You supply compute, memory, storage and network access for source and model downloads. PostgreSQL retains indexed content and embeddings. Selected excerpts go to local Ollama. Redis can temporarily contain source in cached results even though keys hash query inputs. Keep local services and metrics private. Repository-scoped queries and foreign keys do not authenticate users or provide tenant authorization.

**Ingestion.** RepoMind supports public GitHub HTTPS sources. It does not offer private repository authentication or local-directory onboarding. Git runs with restricted configuration, hooks and prompts disabled, and a clone timeout. The scanner excludes symlinks, special files, recognized secret-like filenames, generated or vendor paths, known binary extensions and files containing a NUL byte within the first 8 KiB. Binary detection is heuristic and does not guarantee exclusion of every binary file. It cannot detect every secret or provide complete filesystem isolation. Indexed application code is parsed without execution.

Discovery defaults to **1 MiB per file, 50,000 observed entries, 5,000 admitted files and 50 MiB of admitted bytes**. Excluded entries count toward traversal. Empty and unsupported text files count if admitted. These bounds do not cap the clone itself. Budget overflow or an unsafe read aborts strict indexing rather than silently deleting previously indexed data.

**Evidence.** Static imports and calls are conservative hints. Dynamic behavior and ambiguous bindings can leave gaps. Repository instructions remain untrusted data. Grounding rules mitigate prompt injection but models can still follow malicious text or produce unsupported claims. Check the cited source. Indexed previews are escaped text limited to 4,000 Unicode code points and 100 lines. Truncation leaves the original cited range intact. Questions are independent, with no persisted conversation history.

**Job recovery.** Indexing runs inside the backend process. Abrupt termination can leave pending or running jobs that block another reservation. There is no durable task queue, automatic retry or stale-job recovery.

## Project structure

```text
backend/
  app/                 FastAPI, indexing, graphs, retrieval and RAG
  alembic/             Schema migrations
  tests/               Regression tests and evaluation fixtures
frontend/
  src/app/             Pages, Server Actions and Route Handlers
  src/lib/             API client and frontend utilities
observability/         Prometheus configuration and Grafana dashboard
docs/                  Architecture guide
.github/workflows/     Continuous integration
compose.yaml           Local supporting services
```

## Documentation

Start with the [architecture guide](docs/architecture.md) for the schema, transaction lifecycle, security boundaries and engineering tradeoffs. Follow the [backend entry point](backend/app/main.py), [question pipeline](backend/app/ask_api.py) or [web application](frontend/src/app/) into the implementation. For individual rankings and model provenance, inspect the [retrieval comparison](backend/tests/fixtures/retrieval_evaluation/comparison_v2.json).
