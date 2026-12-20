# RepoMind architecture

A developer investigating a login failure might start with a route handler, follow a call to credential verification and then inspect token creation. RepoMind indexes the repository so the developer can search for those pieces by meaning or ask how they fit together. A generated answer can point back to indexed code with file paths, symbols and line ranges.

**Contents**

1. [System overview](#system-overview)
2. [Components and technology stack](#components-and-technology-stack)
3. [Repository ingestion](#repository-ingestion)
4. [Storage and data integrity](#storage-and-data-integrity)
5. [Indexing lifecycle](#indexing-lifecycle)
6. [Dependency graph](#dependency-graph)
7. [Retrieval architecture](#retrieval-architecture)
8. [Grounded question answering](#grounded-question-answering)
9. [Frontend and API integration](#frontend-and-api-integration)
10. [Security and failure handling](#security-and-failure-handling)
11. [Deployment and observability](#deployment-and-observability)
12. [Testing and retrieval evaluation](#testing-and-retrieval-evaluation)
13. [Engineering decisions and limitations](#engineering-decisions-and-limitations)

## System overview

RepoMind separates the cost of understanding a repository from the cost of asking a question. Indexing creates a persistent snapshot of files, searchable source units, vectors and static dependencies. Retrieval selects a small set of units from that snapshot. Retrieval-augmented generation (RAG) gives a local language model bounded evidence alongside the question. A developer can also inspect semantic retrieval independently of generation.

The backend is a **modular monolith**. FastAPI routes, indexing tasks, parsers, retrieval services and local embedding and reranking providers share a Python application runtime. PostgreSQL owns persistent application state. Ollama runs separately. The design supports local exploration without executing the indexed project or requiring a hosted model. It does not attempt to reproduce the project's runtime, prove program behavior or schedule durable distributed jobs.

```mermaid
flowchart TB
    Browser -->|HTTP| Next["Next.js server"]
    Next -->|HTTP| API
    subgraph Python["FastAPI application process"]
        API["API routes"] --> Index["In-process indexing"]
        API --> Read["Retrieval and RAG"]
        Index --> Embed["Local embedding provider"]
        Read --> Embed
        Read --> Rank["Local reranking provider"]
    end
    Index -->|Git over HTTPS| GitHub["GitHub repositories"]
    Index -->|clone and read| Workspace["Temporary workspace"]
    Index -->|SQL| DB["PostgreSQL + pgvector"]
    Read -->|SQL| DB
    API -->|SQL| DB
    API -.->|cache and leases| Redis["Redis - optional"]
    Read -->|loopback HTTP| Ollama["Ollama"]
    Prom["Prometheus - optional"] -.->|HTTP scrape| API
    Graf["Grafana - optional"] -.->|PromQL over HTTP| Prom
```

Arrows show who initiates an operation. Repository bytes enter through the clone, and selected excerpts can leave the backend through search results, the local generation request and citation previews. The browser uses the Next.js server boundary. It needs no database or model credentials.

## Components and technology stack

| Layer | Responsibility and version evidence |
|---|---|
| Web | [Frontend package](../frontend/package.json) declares Next.js 16.3.8, React and React DOM 19.2.8 and TypeScript ^5. The [lockfile](../frontend/package-lock.json) resolves TypeScript 5.9.3. |
| Application | [Backend requirements](../backend/pyproject.toml) specify Python 3.12+, FastAPI >=0.115,<1, Uvicorn >=0.30,<1, SQLAlchemy >=2,<3, Psycopg >=3.2,<4 and Alembic >=1.15,<2. |
| Source and models | The same package declares Tree-sitter >=0.26,<0.27 with language grammars and Sentence Transformers >=6.0.1,<7. |
| Verification | [CI](../.github/workflows/ci.yml) selects Python 3.12, SQLAlchemy 2.0.52 and Node 24. That verifies a specific SQLAlchemy selection within the declared range. |

Container tags appear under [deployment](#deployment-and-observability). The [evaluation environment](#testing-and-retrieval-evaluation) records one particular experiment.

### Provider contracts and initialization

The application calls typed provider interfaces. Factories choose the local implementations. Tests can supply deterministic vectors, scores and responses through these same interfaces.

- [EmbeddingProvider](../backend/app/embedding_provider.py) exposes a dimension and batched embedding. The [Sentence Transformer implementation](../backend/app/sentence_transformer_embedding_provider.py) loads `sentence-transformers/all-MiniLM-L6-v2` on construction. Search and Q&A share a cached query provider. The background indexer initializes its own cached provider under a lock and serializes its embedding calls. This leaves clone, parsing and graph work outside the model lock.
- [RerankingProvider](../backend/app/reranking_provider.py) scores query and candidate pairs. The [cross-encoder](../backend/app/cross_encoder_reranking_provider.py) loads `cross-encoder/ms-marco-MiniLM-L-6-v2` lazily. The ask route caches the provider. A recognized availability failure preserves hybrid order. Invalid scores and unexpected exceptions remain errors.
- [LLMProvider](../backend/app/llm_provider.py) accepts ordered chat messages and returns an answer. The ask route caches an [Ollama client](../backend/app/ollama_llm_provider.py) configured for `qwen2.5-coder:3b`. Constructing the client does not generate an answer. Transport and response failures have separate error categories.

The schema requires **384 dimensions**. Query and indexed vectors must also share a compatible vector space. Changing models can require regenerating all embeddings even at the same dimension. File hashes alone cannot identify that change. Model migration is a separate operational concern and is not automated by incremental indexing.

## Repository ingestion

### From registration to a local workspace

[Registration](../backend/app/repository_api.py) accepts a GitHub HTTPS owner/repository URL. It validates the shape, lowercases the identity and removes a trailing slash and optional `.git` suffix. Credentials, nonstandard ports, query strings, fragments, encoded paths, subpaths and local paths are rejected. A duplicate canonical source returns 409. Registration stores metadata without contacting GitHub, so success does not prove the repository is accessible.

An explicit indexing request starts the [job lifecycle](#indexing-lifecycle). After claiming a job, the runner creates a temporary workspace. The [clone service](../backend/app/repository_clone.py) invokes Git with arguments, restricted configuration and a 120-second timeout. It disables hooks, interactive prompting, redirects, submodule fetching and LFS smudging. Cleanup checks that the clone belongs directly under the expected workspace before removal.

### Strict discovery

The [scanner](../backend/app/repository_files.py) excludes symlinks, Git internals, recognized secrets, generated and vendor paths, oversized files and files with a NUL in the inspected prefix. It checks descriptor metadata around the prefix read before accepting a binary exclusion. The indexer checks regular-file status, byte count and stability during reads and verifies hashes on parser input.

| Default bound | What it limits |
|---|---|
| 1 MiB | Individual file eligibility |
| 50,000 | Directory entries observed during traversal |
| 5,000 | Files admitted by discovery |
| 50 MiB | Sum of admitted file bytes |

Empty and unsupported text candidates count toward admission limits. Exceeding an aggregate discovery budget or failing to obtain a stable observation aborts strict indexing. A stable, intentionally excluded file can disappear from the indexed set. Treating a failed read as an exclusion could erase data during reindexing.

These limits apply after cloning. They do not bound the entire Git transfer, workspace disk usage or process memory.

### From bytes to searchable units

[Parser dispatch](../backend/app/repository_indexing.py) separates file admission from source extraction. An admitted file with no parser can retain a File record and hash without contributing searchable units.

| Parser family | Recognized inputs |
|---|---|
| [Python](../backend/app/python_code_parser.py) | `.py` |
| [JavaScript and TypeScript](../backend/app/javascript_typescript_code_parser.py) | `.js`, `.jsx`, `.ts` |
| [Documentation](../backend/app/text_code_parser.py) | `.md`, `.markdown`, `.rst`, `.txt` and extensionless README, CHANGELOG, LICENSE or NOTICE |
| Configuration | `.cfg`, `.ini`, `.json`, `.toml`, `.yaml`, `.yml`, Dockerfile, .editorconfig, .gitignore and selected environment templates |

Supported source is decoded as UTF-8. Tree-sitter extracts structural units from programming languages without running the repository. Dedicated text parsers handle documents and configuration. The [parser contract](../backend/app/code_parser.py) carries content, relative path, language, kind, optional symbol and original line range. Kinds are `class`, `function`, `import`, `document` and `config`.

The indexer persists new units and embeds their content in batches of up to 64 CodeUnits. A mismatched vector count or incompatible dimension prevents a successful snapshot. Relationship resolution uses the current file and unit inventory.

## Storage and data integrity

The [SQLAlchemy models](../backend/app/models/) and [Alembic migrations](../backend/alembic/versions/) define six application tables. Each has a UUID primary key. An edge row has exactly one source and one target. Any endpoint may participate in zero or more edges.

```mermaid
erDiagram
    repositories ||--o{ files : owns
    repositories ||--o{ indexing_jobs : records
    files ||--o{ code_units : contains
    repositories ||--o{ relationships : scopes
    files ||--o{ relationships : source_file
    files ||--o{ relationships : target_file
    repositories ||--o{ code_relationships : scopes
    files ||--o{ code_relationships : source_file
    files ||--o{ code_relationships : target_file
    code_units ||--o{ code_relationships : caller
    code_units ||--o{ code_relationships : callee
```

- **repositories** enforces unique source identity. Its nonnegative BIGINT `index_generation` versions the current snapshot. **indexing_jobs** references the repository, indexes that reference and restricts status to four values. Multiple historical attempts can belong to one repository.
- **files** enforces unique paths within each repository. Nullable `content_hash` allows legacy records. **code_units** references and indexes its file, requires positive ordered line ranges and stores a nullable `vector(384)` embedding. A cosine HNSW index supports approximate vector search.
- **relationships** constrains the type to `imports` and rejects self-edges. **code_relationships** constrains the type to `calls` and allows recursion. Both enforce edge uniqueness by repository, endpoints and type, with repository-scoped target indexes for incoming lookups.

Composite foreign keys match each edge's repository and file IDs to the unique pair `files(repository_id, id)`. Call edges additionally match each file and unit pair to `code_units(file_id, id)`. This prevents a valid UUID from another repository being substituted as an endpoint. Cascading foreign keys remove dependent jobs, files, units and incident edges when their parents are deleted. These constraints enforce data ownership within the schema. User authorization would require separate controls.

## Indexing lifecycle

### Reservation, claim and execution

The [indexing API](../backend/app/indexing_api.py) reserves work before returning a response. The [runner](../backend/app/indexing_jobs.py) claims the exact reserved job in an independent session. Three commits make three different facts visible to other connections.

```mermaid
sequenceDiagram
    participant Web as Next.js server
    participant API as FastAPI
    participant DB as PostgreSQL
    participant Task as In-process background task
    Web->>API: Register repository
    API->>DB: Commit canonical source
    API-->>Web: 201 repository
    Web->>API: Request indexing
    Note over API: Optional Redis lease during reservation
    API->>DB: Lock repository NOWAIT and check active jobs
    alt Busy or active
        API-->>Web: 409 conflict
    else Reservation accepted
        API->>DB: Insert pending job and commit
        API-->>Web: 202 with job UUID and Location
        API->>Task: After response body, run by UUID
        Task->>DB: Lock repository and reload pending job
        opt Exact pending job claimed
            Task->>DB: Commit running
            Task->>Task: Acquire provider and workspace
            Task->>DB: Fresh transaction, lock and revalidate
            Task->>Task: Index under savepoint and clean up
            alt Successful execution
                Task->>DB: Commit snapshot and completed status
            else Execution failure
                Task->>DB: Roll back execution transaction
                Task->>DB: Fresh conditional failure update and commit
            end
        end
    end
```

1. **Reservation** locks the repository with PostgreSQL `FOR UPDATE NOWAIT`. Pending and running jobs block admission. The response owns the background task, so a failed reservation commit cannot return an accepted response carrying runnable work.
2. **Claim** reloads the job under the repository lock. Only a pending job can transition to running. A duplicate runner that finds a different state stops. Committing running before expensive work makes progress visible to polling clients.
3. **Execution** checks repository ownership and running state again. The [shared indexing service](../backend/app/repository_indexing.py) uses a savepoint for cloning, snapshot changes and owned-clone removal. It flushes job status outside that savepoint. The runner also requires temporary directory cleanup before committing. Direct synchronous callers own their outer transaction and decide when to commit or roll back.

An execution error rolls back the background transaction. Recovery uses a fresh session to mark only the matching running job failed. This also covers provider acquisition and workspace failures before snapshot work. If completion actually committed despite a lost acknowledgement, the conditional update cannot overwrite it. Recovery itself needs an available database.

The four states are **pending**, **running**, **completed** and **failed**. They convey coarse progress without percentages. In-process tasks have no durable delivery, retries or automatic crash recovery. Process death can strand a pending or running job and block subsequent reservations.

### Incremental snapshots

```mermaid
flowchart TD
    Start["Clone and discover strictly"] --> Hash["Hash admitted bytes with SHA-256"]
    Hash --> Compare{"Any path or hash changes?"}
    Compare -->|No| Keep["Keep units, edges and generation"]
    Compare -->|Yes| Reset["Clear repository edges and remove obsolete records"]
    Reset --> Fresh["New or refreshed files: parse supported inputs and embed new units"]
    Reset --> Reuse["Unchanged files: reuse units and vectors"]
    Fresh --> Graph["Reconcile both graphs across current inventory"]
    Reuse --> Graph
    Graph --> Version["Advance generation once"]
    Version --> Clean["Remove owned clone before savepoint release"]
    Keep --> Clean
    Start -->|Unsafe observation| Abort["Roll back snapshot work"]
    Fresh -->|Failure| Abort
    Clean -->|Failure| Abort
```

The first index compares against an empty inventory. Subsequent runs hash current file bytes and compare by repository-relative path. The two paths after clearing edges describe categories of work within one transaction.

| Observation | Snapshot action |
|---|---|
| New path | Allocate a File and extract supported units |
| Changed hash or legacy null hash | Keep the File ID, replace its units and embeddings |
| Equal hash | Keep File and CodeUnit IDs and embeddings |
| Previously present path absent from a successful scan | Delete its units and File |
| No differences, including empty to empty | Keep the entire graph and generation, skip parsing and embedding |

Suppose a previously missing module appears. An unchanged caller can now resolve its import. Rebuilding relationships from all current files permits that new edge while reusing the caller's stored units and vectors. Unchanged supported files may still be read for graph analysis.

A changed snapshot advances the generation once in the same transaction. A failed or rolled-back refresh leaves the previous committed data and generation available. PostgreSQL rollback covers database writes. It cannot undo a Git transfer, filesystem effects or model computation.

## Dependency graph

[Import resolution](../backend/app/import_relationships.py) connects files. Python resolution checks local modules and package initializers, handles relative package depth and excludes recognized standard-library roots for absolute imports. Static relative JavaScript and TypeScript imports use discovered files with supported extensions. A trailing slash permits only directory indexes such as `index.js`, `index.jsx` or `index.ts`. Multiple eligible targets produce no edge.

[Call analysis](../backend/app/code_relationships.py) connects CodeUnits. It considers selected same-module calls, imported aliases and qualified calls. Checks for shadowing and rebinding suppress uncertain matches. Analysis is bounded at 10,000 call occurrences per file and 10,000 edges per repository. Resolution uses repository records and structural analysis without loading target modules.

Direction matters. [Impact analysis](../backend/app/impact_analysis.py) looks one hop backward for files importing a target or callers of a selected symbol. Retrieval can look one hop forward from a caller to a callee. Dynamic dispatch, runtime imports and unresolved bindings leave gaps. An empty impact result cannot establish that a change is safe.

## Retrieval architecture

Both endpoints require a repository UUID, a nonblank `q` of 1–2,000 characters and a result limit from 1 to 100, default 10. The [ask request](../backend/app/ask_api.py) also rejects prohibited ASCII controls. Repository lookup precedes query embedding. Each uncached query produces one vector for the semantic branch.

| Property | [GET /search](../backend/app/search_api.py) | [POST /ask](../backend/app/ask_api.py) |
|---|---|---|
| Input | Query parameters | JSON body |
| Retrieval | Semantic only | Hybrid, reranking and dependency expansion |
| Output | Ranked units with cosine distance | Answer and structured citations |
| Redis response cache | Optional | None |
| Generation | None | Only with included evidence |

```mermaid
flowchart TD
    S["GET /search"] --> Hit{"Validated current-generation hit?"}
    Hit -->|Yes| Items["Semantic results"]
    Hit -->|No| Sem["Embed and search by cosine distance"]
    Sem --> Items
    A["POST /ask"] --> Q["Validate, select repository and embed question"]
    Q --> V["Semantic candidates"]
    Q --> L["Lexical candidates"]
    V --> Fuse["Fuse ranks by CodeUnit ID"]
    L --> Fuse
    Fuse --> Candidates{"Any candidates?"}
    Candidates -->|No| C
    Candidates -->|Yes| R{"Cross-encoder scoring"}
    R -->|Scored| Order["Reorder candidates"]
    R -->|Reranker unavailable| Fallback["Keep hybrid order"]
    Order --> Expand["Bounded outgoing call expansion"]
    Fallback --> Expand
    Expand --> C["Format evidence and build messages"]
    C --> E{"Empty context?"}
    E -->|Yes| Empty["Fixed insufficiency answer"]
    E -->|No| Model["Local Ollama HTTP request"]
    Model --> Map["Map markers to included evidence"]
    Empty --> Answer["Answer and citations"]
    Map --> Answer
```

### Ranking and candidate budgets

[Semantic retrieval](../backend/app/semantic_search.py) orders embedded units by cosine distance. [Lexical retrieval](../backend/app/lexical_search.py) uses PostgreSQL matching over symbols, paths and content. [Hybrid fusion](../backend/app/hybrid_search.py) merges candidates by CodeUnit ID and adds a contribution of `1 / (60 + rank)` for each ranking containing that ID. This combines evidence from rankings with different score scales.

Hybrid retrieval requests up to three times its output depth per branch, capped at 100. [Reranked retrieval](../backend/app/reranked_search.py) requests up to twice the final depth from hybrid, capped at 100, then scores the candidate content against the question. On `RerankerUnavailableError` it takes the leading hybrid candidates.

| Configuration at depth 10 | Maximum candidate work |
|---|---|
| Semantic | 10 semantic candidates |
| Hybrid | 30 semantic and 30 lexical candidates, fused to 10 |
| Reranked | 60 semantic and 60 lexical candidates, up to 20 cross-encoder pairs, then 10 results |
| Dependency-expanded | Same reranked stage followed by up to three graph additions within the final ten |

[Expansion](../backend/app/dependency_expansion.py) considers up to three leading seeds and up to two outgoing call targets per seed. The allowance is `min(4, limit // 3)`. Distinct eligible additions can displace the tail of the direct ranking. Sparse graphs and duplicate targets can yield fewer additions. The different candidate budgets also affect how to interpret the evaluation.

### Redis coordination and caching

The [Redis adapter](../backend/app/redis_cache.py) is optional when `REDIS_URL` is absent. Search keys include schema version, repository ID, generation and a SHA-256 digest of the operation, query, limit and embedding identity. Only successful responses are cached as JSON for 300 seconds, bounded to 512 KiB. Oversized, malformed or invalid response data is a miss.

On a valid hit the route rereads the generation from PostgreSQL before returning, avoiding provider acquisition and retrieval. A changed generation discards the hit. After retrieval the route checks generation again before writing. A concurrent commit can make an old key obsolete without any bulk deletion. These checks protect cache versions without locking the repository for the duration of a search.

For indexing, Redis grants a five-second reservation lease using a unique token. An atomic ownership check prevents an expired owner from deleting a successor's lease. The lease ends before background work. Connection, timeout, response and invalid-response errors can bypass Redis. Application errors still propagate. PostgreSQL locking and active-job checks remain necessary even with a healthy cache.

## Grounded question answering

### Evidence selection and messages

After repository lookup, [the ask route](../backend/app/ask_api.py) embeds the question once and requests dependency-expanded results. It joins the repository name with each result's path, optional symbol, start and end lines and content to form ordered `ContextEvidence` records.

The [formatter](../backend/app/rag_context.py) assigns one-based evidence IDs to an included prefix. Its **8,000-character** budget includes the rendered evidence structure. A final block may have shortened content and later blocks may be omitted. The budget controls characters rather than model tokens. Question and system instructions sit outside that evidence budget.

[Grounded generation](../backend/app/grounded_answer.py) builds two messages. The system message contains application rules. The user message contains the question, allowed evidence IDs, a truncation notice when applicable and repository evidence. The rules instruct the model to use only supported facts, cite each claim, identify unsupported portions and ignore commands embedded in source or documentation. An apparent role label inside a README stays part of the data.

When the formatted text is empty, the generator bypasses Ollama and returns “The available evidence is insufficient to answer the question.” With nonempty evidence the model receives that same instruction for wholly unsupported questions. Compliance then depends on the model.

### Generation and citations

The [Ollama provider](../backend/app/ollama_llm_provider.py) makes a synchronous JSON POST to `/api/chat` with streaming disabled. It accepts loopback HTTP destinations only, disables redirects and bypasses environment proxies. Its 120-second default applies to blocking socket operations. Total generation time can exceed that interval.

[Citation extraction](../backend/app/citations.py) maps recognized markers such as `[Evidence 2]` to the second included record. It preserves first appearance and deduplicates repeated IDs. Unknown markers remain in the original answer without creating structured citations. Model-written paths or line numbers cannot supply the structured metadata.

The API looks up original indexed content by included ID for each preview. It limits the preview to **4,000 Unicode code points and 100 lines** and reports `source_preview_truncated`. This preview may contain more or less text than the model saw. A citation identifies an included source. A reader must still check whether that source supports the claim.

## Frontend and API integration

The [App Router page](../frontend/src/app/page.tsx) obtains initial data on the server. [Server Actions](../frontend/src/app/actions.ts) submit registration and indexing requests. Browser interactions use fixed [Next.js Route Handlers](../frontend/src/app/api/) for indexing summaries, overview and questions. The [server-only client](../frontend/src/lib/api.ts) owns the backend origin, timeouts, response bounds and validation.

The [indexing coordinator](../frontend/src/app/repository-indexing.tsx) polls job state. The [overview](../frontend/src/app/repository-overview.tsx) refreshes on relevant transitions or explicit refreshes. Its [backend query](../backend/app/repository_overview_api.py) observes job state, generation and persisted aggregates in one SQL statement. A failed latest attempt can coexist with data from the previous successful snapshot.

The [Q&A workspace](../frontend/src/app/repository-qa.tsx) guards against stale results after selection changes. It presents sanitized failures, renders indexed previews as escaped text and enables interaction for markers backed by structured citations. Source buttons remain available independently of inline markers.

### Backend route map

The [application](../backend/app/main.py) registers these application endpoints. The table lists FastAPI paths, separate from the browser's same-origin paths.

| Method | Path | Responsibility |
|---|---|---|
| GET | `/health` | Application health |
| GET | `/metrics` | Prometheus exposition |
| GET | `/repositories` | List registered repositories |
| POST | `/repositories` | Register a canonical source |
| POST | `/repositories/{repository_id}/index` | Reserve a job |
| GET | `/repositories/{repository_id}/indexing-jobs/{job_id}` | Read one repository/job pair |
| GET | `/repositories/indexing-summary` | Poll indexing states |
| GET | `/repositories/{repository_id}/overview` | Read snapshot aggregates and latest attempt |
| GET | `/repositories/{repository_id}/code-units` | Inspect indexed units |
| GET | `/repositories/{repository_id}/impact` | Inspect incoming dependency hints |
| GET | `/search` | Retrieve semantic matches |
| POST | `/ask` | Generate an answer and map citations |

## Security and failure handling

Trust changes at three boundaries.

1. **External input to local storage.** URL validation controls clone targets. Git restrictions, workspace ownership checks, file filtering and resource budgets reduce exposure. They cannot guarantee secret detection or complete filesystem isolation. Repository applications are never run as part of parsing.
2. **Stored content to model.** Repository-scoped queries limit evidence selection. Paths, symbols, comments and instructions in documentation remain untrusted even after indexing. System rules and bounded evidence reduce prompt-injection risk. Delimiters alone cannot prevent a model from following malicious text.
3. **Model output to reader.** Source identity comes from mapped evidence. The UI escapes previews. Neither a well-formed answer nor a valid source reference guarantees factual accuracy. The local deployment does not provide production-grade user authentication or tenant authorization.

Invalid requests can return 422, absent repositories 404 and conflicting reservations 409. The ask route maps LLM unavailability to 503, timeout to 504 and malformed responses or other provider failures to 502 with fixed public messages. An infrastructure failure must remain distinguishable from an answer with insufficient evidence. Unexpected exceptions can still fail a request.

## Deployment and observability

The [README](../README.md) covers setup. The local topology has three separately operated runtimes. Next.js normally listens on 3000. Its server reads `REPOMIND_API_BASE_URL`, defaulting to `http://127.0.0.1:8000` for FastAPI. Ollama defaults to `http://127.0.0.1:11434` and is needed for nonempty-context generation. Git and local model weights are prerequisites for the operations that use them.

[Compose](../compose.yaml) publishes supporting services on loopback.

| Service and image | Host port | Responsibility |
|---|---|---|
| `pgvector/pgvector:0.8.6-pg17-trixie` | `POSTGRES_PORT`, default 5432 | Persistent database volume. Backend and migrations use `DATABASE_URL`. |
| `redis:8.2.2-alpine` | 6379 | Included in default Compose startup. Application use depends on `REDIS_URL`. No persistence, 128 MB limit with all-keys LRU eviction. |
| `prom/prometheus:v3.13.4` | 9090 | Optional observability profile, seven-day and 1 GB retention limits |
| `grafana/grafana:13.2.4` | 3001 to container 3000 | Optional dashboard, requires `GRAFANA_ADMIN_PASSWORD` |

[Backend metrics](../backend/app/metrics.py) cover HTTP counts and duration, indexing outcomes and duration, files hashed, units parsed, retrieval and LLM timing. [Prometheus](../observability/prometheus/prometheus.yml) scrapes `http://host.docker.internal:8000/metrics` every 15 seconds with a five-second timeout. The host backend must be reachable from that container. Grafana queries Prometheus for the provisioned [RepoMind operational overview](../observability/grafana/dashboards/repomind.json). This topology describes local development.

## Testing and retrieval evaluation

[Backend tests](../backend/tests/) combine parser fixtures, ranking and graph tests, PostgreSQL integration, adversarial ingestion and prompt cases, and [four API workflows](../backend/tests/test_api_end_to_end.py). Deterministic provider substitutes exercise application control flow without downloading models. They cannot measure whether a real LLM follows grounding instructions.

[GitHub Actions](../.github/workflows/ci.yml) provisions database and Redis services, applies migrations, checks formatting, lint and types, runs pytest and checks JUnit completeness including the four workflows. Frontend verification installs from the lockfile and checks lint, types, tests and production build. [Day 56 run 50560470533](https://github.com/Savanjadav/RepoMind/actions/runs/50560470533) passed both jobs with **2,047 backend tests** at commit `80a9bdfa`. This is a historical baseline.

### What the comparison measures

The [evaluation dataset](../backend/tests/fixtures/retrieval_evaluation/evaluation_v2.json) covers two synthetic fixture repositories, Atlas and Parcel, with 24 questions and 33 expected evidence targets. The [evaluator](../backend/app/retrieval_evaluation.py) compares four production configurations on shared snapshots and query embeddings, yielding 96 completed question/configuration evaluations.

The [published comparison](../backend/tests/fixtures/retrieval_evaluation/comparison_v2.json) records real local execution on MPS with Python 3.13.7, PyTorch 2.14.0, Transformers 5.16.1 and Sentence Transformers 6.0.1. Both reranking paths scored all 24 questions without fallback. [Offline integrity tests](../backend/tests/test_retrieval_evaluation.py) check fingerprints, evidence references, reconstructed scores, aggregation and activation metadata.

Recall averages the fraction of each question's targets found by depth K. MRR@10 averages the reciprocal rank of the first relevant result, giving zero when none appears in the first ten.

| Configuration | Recall@1 | Recall@3 | Recall@5 | Recall@10 | MRR@10 |
|---|---:|---:|---:|---:|---:|
| Semantic | 0.520833 | 0.895833 | 0.972222 | 1.000000 | 0.746528 |
| Hybrid | 0.520833 | 0.895833 | 0.972222 | 1.000000 | 0.746528 |
| Reranked | 0.645833 | 0.854167 | 0.958333 | 1.000000 | 0.843750 |
| Dependency-expanded | 0.645833 | 0.854167 | 0.958333 | 1.000000 | 0.843750 |

Semantic and hybrid tied on these aggregates. Direct reranking and expansion also tied. Compared with hybrid, reranked retrieval improved Recall@1 by 12.5 percentage points and MRR by about 0.0972, while Recall@3 and Recall@5 fell by about 4.17 and 1.39 points. All configurations reached the Recall@10 ceiling, leaving no room for measured improvement there.

The small fixtures and different candidate pools limit attribution to individual components. Equal aggregates can hide different rankings. This experiment measures retrieval quality only. It establishes no latency improvement, generated-answer accuracy or citation entailment.

## Engineering decisions and limitations

These tradeoffs are inferred from the implementation. They explain consequences without reconstructing historical design discussions.

| Implemented choice | Benefit | Cost or limitation |
|---|---|---|
| Modular monolith | Shared application contracts and transactions | Shared process resources and failure domain |
| PostgreSQL with pgvector | Source, vectors and relationships commit together | Vector queries compete with transactional work |
| Syntax-aware CodeUnits | Preserve symbols and line ranges | Grammar coverage varies |
| Local embeddings | Process code locally | Model weights and compute required |
| Provider interfaces | Substitute deterministic implementations in tests | Dimensions, semantics and failure contracts must match |
| Hybrid retrieval | Combine identifiers and conceptual matches | Two candidate queries |
| Reciprocal Rank Fusion | Combine incompatible score scales | Discards score magnitude |
| Cross-encoder | Better first-result metrics on these fixtures | More inference and mixed recall |
| Bounded graph expansion | Surface related callees | Can displace relevant tail results |
| Local LLM | Keep generation requests on loopback | Hardware and model quality constrain answers |
| Incremental indexing | Reuse unchanged vectors | Still requires scanning and graph reconciliation on change |
| PostgreSQL job authority | Coordinate competing reservations | Persisting status cannot restart lost tasks |
| Optional Redis | Avoid repeated query work | Eviction and generation races require checks |
| Bounded ingestion | Limit accepted work | Large repositories can exceed budgets |
| Bounded RAG context | Limit evidence sent to the model | Relevant content may be omitted |
| Offline evaluation | Inspect reproducible rankings | Synthetic targets limit generalization |
| Automated regression tests | Repeatable integration checks | Substitutes cannot establish real-model behavior |
