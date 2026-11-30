# Development reference

For setup and CLI/web app usage, start with the [README](../README.md). Docker usage and publishing are in the [Docker guide](../docker/README.md). This document describes the current system; completed implementation plans remain in Git history. Project working rules are in [AGENTS.md](../AGENTS.md).

## PDF ingestion and hybrid indexing

```text
Local PDFs -> PyMuPDFReader -> SentenceSplitter
  -> canonical nodes -> Chroma + BM25 -> verified manifest
```

- [rag/ingestion.py](../src/human_design/rag/ingestion.py) discovers PDFs in deterministic order and extracts embedded text with source/page metadata. There is no OCR.
- [rag/chunking.py](../src/human_design/rag/chunking.py) uses SentenceSplitter with defaults of 800 tokens and 80 overlap, preserving source/page metadata, embedding model and ingestion version.
- [rag/embeddings.py](../src/human_design/rag/embeddings.py) creates the configured OpenAI embedding client. Build/query callers enforce the opt-in and key before constructing it.
- [rag/hybrid_index.py](../src/human_design/rag/hybrid_index.py) coordinates the build. [rag/vector_store.py](../src/human_design/rag/vector_store.py) opens Chroma only at an explicit path.

### Hybrid index rebuilds

`scripts/build_hybrid_index.py` requires `HD_RAG_REAL_EMBEDDINGS=1` and `OPENAI_API_KEY` before loading PDFs or constructing providers. `HD_RAG_INDEX_DIR` defaults to `storage/hybrid_v1`, containing:

```text
manifest.json
nodes.jsonl
chroma/
bm25/
```

Chroma and BM25 receive the same canonical node objects from one build. A chunk ID is SHA-256 of compact deterministic JSON containing the PDF-byte SHA-256, stable page key, zero-based per-page chunk ordinal and normalized text. Text normalizes CRLF/CR to LF, applies Unicode NFC and trims only outer whitespace. Blank chunks are excluded before assigning ordinals. The LlamaIndex node ID equals the canonical chunk ID.

The deterministic `ingestion_id` excludes itself from its hash and is shared by the manifest and both indexes. Reload validates canonical IDs, metadata and counts. Keep all four artifacts together and preserve the v1 identity algorithms.

The target must be empty; builds never overwrite or delete existing files. When PDFs, chunk settings or the embedding model change, build into a fresh directory and use that root for subsequent questions. Queries reload the existing indexes without reading PDFs or rebuilding vectors. Both backends are required with matching ingestion identity; there is no single-index fallback.

## BodyGraph extraction

```text
Image -> Vision extraction -> strict parser
  -> deterministic interpreter -> validation -> BodyGraphExtractionResult
```

- [vision/client.py](../src/human_design/vision/client.py) prepares images and calls OpenAI. Real extraction requires `HD_VISION_REAL_API=1` and `OPENAI_API_KEY`. `HD_VISION_MODEL` and `HD_VISION_REASONING_EFFORT` are separate from answer-generation settings.
- [vision/parser.py](../src/human_design/vision/parser.py) parses provider JSON, normalizes accepted aliases and records recoverable issues.
- [vision/interpreter.py](../src/human_design/vision/interpreter.py) derives chart facts using [vision/constants.py](../src/human_design/vision/constants.py). [vision/validation.py](../src/human_design/vision/validation.py) combines parser issues and visual/deterministic disagreements into typed warnings and validity.
- [vision/pipeline.py](../src/human_design/vision/pipeline.py) returns a frozen `BodyGraphExtractionResult` containing raw extraction, derived chart data and validation.

The 13 Personality and 13 Design planetary activations determine active Gates. Active Channels require both canonical endpoint Gates; defined Centers come from those Channels. Python rules derive Type, Authority, Profile, Strategy, Definition, not-self theme and signature.

Visual-only Gates, Channels and Centers cannot override derived facts. Canonical Center vocabulary includes `G` and `Ego`. Unsupported or incomplete information is reported conservatively, never invented. Invalid charts stop before retrieval; the reading adapter exposes deterministic facts and minimal safe warnings. Unresolved basic-info placeholders, such as a `Needs Review` Authority the rules cannot derive, are omitted from chart facts, so prompts and retrieval queries never treat them as real values.

## Focused Q&A

[`human_design.reading.ReadingPipeline`](../src/human_design/reading/pipeline.py) provides:

- `answer_knowledge_question(KnowledgeQuestionRequest)` for book-based questions.
- `answer_chart_question(ChartQuestionRequest)` for a typed `BodyGraphExtractionResult`.
- `answer_chart_image_question(ChartImageQuestionRequest)` as a thin facade over the extraction pipeline above.

The chart core receives no image Path, bytes or raw Vision JSON. Providers and indexes are initialized lazily, after validation and scope checks. Full-chart readings are unsupported.

```text
Validate question -> focused-Q&A guard -> optional chart validation/projection
  -> relevant-fact selection -> separate dense/BM25 queries
  -> both retrievals -> RRF -> configured reranking -> final Top-K
  -> citation assignment -> escaped prompt -> structured generation
  -> validated public AnswerResult
```

Queries must be nonblank and at most 2,000 Python characters before trimming. Broad full-reading requests return `needs_focus` before chart adaptation or providers. Invalid charts return `invalid_chart`. Empty final evidence returns `insufficient_evidence` without prompt rendering or generation, even when chart facts exist.

### Fact selection and retrieval

[reading/chart_context.py](../src/human_design/reading/chart_context.py) projects validated deterministic facts. [reading/query_builder.py](../src/human_design/reading/query_builder.py) selects existing facts by intent and never invents active Gates or Channels. Decision questions use Type, Authority and Strategy; Profile, Center, Gate, Channel and planetary questions use the matching focused facts and only useful context. Overview questions that name a category without a specific entity, such as "How many channels do I have?" or "What are my defined centers?", receive every fact in that category. Definition questions also receive the connected groups of defined Centers, each with its Channels, computed by the same rule that derives the Definition label, so the answer can name the groups without inferring them. Overview lists and these groups reach the prompt but not the retrieval queries, which stay focused on the concept asked about. The prompt also tells the model that the user already provided the chart and that only selected facts are included.

Dense retrieval receives the semantic query; BM25 receives a separate lexical query. Sparse normalization supports English/Chinese aliases, canonical `G`/`Ego` and Gate/Channel/Profile forms without rewriting the semantic query. Adapters preserve raw scores and 1-based ranks.

[rag/hybrid_retriever.py](../src/human_design/rag/hybrid_retriever.py) checks ingestion identity before either query, merges only by canonical chunk ID and rejects conflicting text/source metadata. RRF adds `1 / (rrf_k + rank)` for each present rank, never combining raw scores. Ordering is descending RRF, ascending best rank, then lexical chunk ID; truncation to `fusion_top_k` follows fusion.

`NoOpReranker` preserves RRF order. Optional Cohere receives the semantic query and fused candidate text, maps provider indexes back to canonical chunks and preserves provenance. It requires the optional dependency, selected provider, model, key and API opt-in. There is no silent reranking fallback. Up to `final_top_k` selected chunks proceed to generation.

### Prompt, citations and privacy

Only final sources receive `S1`, `S2`, etc.; only selected chart facts enter `PromptContext`. User questions and passages are escaped untrusted data, including legitimate path-like text. Structured filesystem provenance and retrieval scores are omitted. Names, birth details, images, confidence, uncertain items and raw provider payloads are never projected into the prompt as chart metadata.

Generation uses one OpenAI Responses request with structured output, `store=False` and no tools or repair call. It requires `HD_RAG_REAL_GENERATION=1`, a configured generation model and `OPENAI_API_KEY`.

Returned source IDs and chart-fact paths must belong to the supplied context. Every bracket citation must also appear in `used_source_ids`; unknown references fail. Grouped citations such as `[S1, S2]` or `[S1; S2]` cite each ID, and every `S`-prefixed token in such a bracket must be a supplied ID. An OK answer always has at least one valid bracket citation. Answers must not contain Markdown links, images or URLs, because rendered Markdown can fetch or follow them; these fail as `unsafe_markdown`. Repeating a key, the rendered prompt or a whole final passage of at least 80 characters fails as `private_output`; shorter passages such as headings and page labels are exempt. Public citations include only bracket-cited sources; valid IDs reported in `used_source_ids` but not cited add a safe warning instead of a public citation.

Errors use safe project-owned messages. Never log prompts, full passages, keys, image/base64 content, birth data or private provider payloads. Keep secrets, PDFs, private charts, generated indexes and predictions out of Git. Human Design is framed as reflective information without diagnosis or deterministic guarantees. `REFUSED` is reserved; there is no automatic refusal classifier.

### Web app conversations

[scripts/web_app.py](../scripts/web_app.py) is a chat over the same pipeline. [reading/conversations.py](../src/human_design/reading/conversations.py) stores conversations, their public answers and validated charts in SQLite (schema version 1; the file is created with mode 0600). Every row belongs to an owner ID that only the store issues and the browser holds as an HttpOnly, SameSite=Strict cookie; an unknown ID is never adopted. Charts are saved per owner by the SHA-256 digest of the image, as the validated `BodyGraphExtractionResult` serialized with `dataclasses.asdict` and rebuilt by `bodygraph_result_from_dict`; images are never stored. Invalid or failed extractions are not saved; a valid extraction is saved before answering, so it survives a later answer failure. A question in a conversation with a chart calls the typed chart core and skips Vision, while still selecting facts, retrieving and generating a fresh answer. Failed requests are not saved. Deleting a conversation also deletes the owner's charts that no remaining conversation uses.

### Conversation memory

A question asked in an existing conversation carries that conversation's latest turns (question and shown answer). [reading/history.py](../src/human_design/reading/history.py) keeps at most `MAX_TURNS` (6) turns and `MAX_CHARACTERS` (6,000), truncates each answer to `MAX_ANSWER_CHARACTERS` and removes citation markers, because source IDs are renumbered for every answer. The latest turn is always kept.

The pipeline order is: validate the question, check broad scope, adapt the chart, then load configuration, select the recent turns and call `rewrite_question` in [reading/generator.py](../src/human_design/reading/generator.py). That is one strict-schema Responses request with the generation opt-in, model and key, `store=False` and no retries; the restated question must pass `validate_query`. A restatement that asks for a full reading returns `needs_focus`. Fact selection and retrieval use the restated question; the prompt gets the original question, the restated one and the turns, all escaped, and the template treats turns as context that is never cited or used as evidence. `AnswerResult.resolved_question` carries the restatement when it differs from the question. Rewrite failures raise `ReadingPipelineError` as `Follow-up rewrite failed [code]` before any retrieval. A question without history makes no rewrite request. Each chart-image CLI invocation performs a new extraction. Both interfaces preserve the same validation, scope, citation and provider gates.

### Timings and token counts

[tracing.py](../src/human_design/tracing.py) records how long each stage of one request takes and the token counts that each OpenAI Responses reply reports. The web app writes one line per answer request to stderr, so `docker compose logs` shows it too; `ask_human_design.py --trace` prints the same summary to stderr after the answer. Without an open trace the stage markers do nothing.

```text
2026-11-30 18:02:11,482 INFO answer {"http":200,"status":"ok","seconds":14.204,"stages":[{"name":"rewrite","seconds":1.802,"model":"gpt-6.2-astra","input_tokens":820,"cached_input_tokens":0,"output_tokens":45,"reasoning_tokens":0},{"name":"index_load","seconds":0.121},...]}
```

Stages appear in the order they finish: `chart_extraction` (Vision, only for an image without a saved chart), `rewrite` (follow-ups only), `index_load` (opening the Chroma and BM25 indexes, once per question), `dense_retrieval` (includes the query embedding request), `sparse_retrieval`, `rerank` and `generation`. A request that stops early, such as `needs_focus` or `insufficient_evidence`, lists only the stages it ran. A failed stage adds `error` with the exception class name only. `status` is the answer status and is absent when the request failed; failed (5xx) requests log at `WARNING`. Token counts are recorded before the reply is parsed, because an incomplete or invalid reply is billed too. Embedding and Cohere usage are timed but not counted. Lines never contain the question, answers, passages, chart facts, file names, conversation or owner IDs, or client addresses.

The web app also saves each answer's time and token total with the answer as `usage` (`seconds` until the answer is saved, and `tokens`: input plus output over every reply that reported counts, which already include cached input and reasoning) and shows it below the answer, for example `12.3 s · 6,800 tokens`. The token part is left out when no reply reported counts; an answer for which no stage ran, such as `needs_focus`, and answers saved before this change show nothing.

## CLI source map

Each CLI script owns its argument parsing. Look for `parser.add_argument(...)` below, or run `uv run python scripts/<script>.py --help` with the [offline environment](#offline-verification).

| Tool | Source | Parser location |
| --- | --- | --- |
| Focused Q&A | [ask_human_design.py](../scripts/ask_human_design.py) | `_build_parser()`; query, `--bodygraph`, `--json`, `--trace` |
| Hybrid index build | [build_hybrid_index.py](../scripts/build_hybrid_index.py) | `main()`; only `--help`, settings come from configuration |
| Chart extraction | [extract_bodygraph.py](../scripts/extract_bodygraph.py) | `_build_parser()` |
| Chart evaluation | [evaluate_bodygraph_extraction.py](../scripts/evaluate_bodygraph_extraction.py) | `_build_parser()` |
| Retrieval evaluation | [evaluate_hybrid_retrieval.py](../scripts/evaluate_hybrid_retrieval.py) | `main()` |
| Web app | [web_app.py](../scripts/web_app.py) | `main()`; `--host`, `--port`, `--db` |
| Offline smoke check | [smoke_offline.py](../scripts/smoke_offline.py) | `main()`; `--browser`, `--work-dir` |

`uv run --extra rerank` is parsed by uv and selects the optional dependency in [pyproject.toml](../pyproject.toml); it does not enable Cohere calls.

Environment settings come from [rag/config.py](../src/human_design/rag/config.py) (`load_config()`) and [vision/config.py](../src/human_design/vision/config.py) (`load_vision_config()`). Process values override `.env`, including provider opt-ins. API keys alone never enable paid calls.

### Offline verification

Default tests are offline, free and credential-independent; they use fakes and temporary storage. The explicit process values below override paid opt-ins in `.env`; unsetting inherited keys alone is not enough, because `.env` can supply them again.

```sh
uv sync --locked --all-extras
env \
  -u OPENAI_API_KEY \
  -u COHERE_API_KEY \
  HD_RAG_REAL_EMBEDDINGS=0 \
  HD_RAG_REAL_GENERATION=0 \
  HD_RAG_RERANK_PROVIDER=none \
  HD_RAG_REAL_RERANK_API=0 \
  HD_VISION_REAL_API=0 \
  uv run pytest
uv run ruff check .
uv run ruff format --check .
PYRIGHT_PYTHON_IGNORE_WARNINGS=1 uv run pyright
git diff --check
git status --short
```

`--all-extras` installs the optional Cohere dependency so Pyright can check that integration. [CI](../.github/workflows/ci.yml) runs these checks, the browser smoke check and a Docker build of the `app` stage on every push to main and every pull request, with no keys or `.env`. Pyright runs on Node.js and uses an installed `node`; without one, its wrapper downloads Node on first use. `PYRIGHT_PYTHON_IGNORE_WARNINGS=1` skips the wrapper's online version check. To view the web app offline, use the same `env` prefix and replace `uv run pytest` with `uv run python scripts/web_app.py`; focused submissions then show safe configuration guidance.

### Tests and diagnostics

Use the [offline environment](#offline-verification) for routine checks and smoke tests. Tests use fake providers, sanitized fixtures and temporary storage, never production indexes. Add filenames after `uv run pytest` to run a subset:

- Index build/reload: `test_ingestion.py`, `test_chunking.py`, `test_embeddings.py`, `test_hybrid_index.py`, `test_bm25.py`, `test_retriever.py`.
- Charts: `test_bodygraph_parser.py`, `test_bodygraph_interpreter.py`, `test_bodygraph_validation.py`, `test_bodygraph_evaluation.py`, `test_extract_bodygraph.py`.
- Answers/interfaces: `test_reading_pipeline.py`, `test_generation.py`, `test_ask_human_design.py`, `test_web_app.py`, `test_conversations.py`, `test_conversation_memory.py`, `test_tracing.py`.
- End to end: `test_smoke_offline.py` runs the [offline smoke check](verification.md) over a synthetic index and the real app.

Tests that need a chart build it from one sanitized response with the helpers in [tests/chart_fixtures.py](../tests/chart_fixtures.py), such as `payload_with_gates(24, 61)`; [tests/conftest.py](../tests/conftest.py) provides the `chart` and `invalid_chart` fixtures.

For an extraction smoke test, use the same offline environment and replace `uv run pytest` with:

```sh
uv run python scripts/extract_bodygraph.py \
  tests/fixtures/bodygraph/test1.png \
  --mock-response tests/fixtures/bodygraph/test1_raw_response.json --json
```

### Evaluation tools

`scripts/evaluate_bodygraph_extraction.py` compares saved predictions with manually verified labels for the same chart/case ID without calling Vision. Golden labels use `phase2_golden_labels_v2`; wrapped predictions use `phase2_predictions_v1`. [golden_labels.example.json](../data/bodygraph_samples/golden_labels.example.json) is synthetic, not ground truth for private charts. Keep private images, labels and predictions in the ignored `data/bodygraph_samples/` directories.

Chart evaluation reports activation exact matches, set precision/recall/F1, basic-info matches and warning metrics. Missing applicable predictions count as failures; malformed data fails validation. Golden labels get the same value checks as predictions, so a typo in a label raises an error naming the field instead of counting as a model miss. Golden basic-info values must be null (unlabeled) or a value the interpreter can derive, including `Needs Review` for an Authority the rules cannot determine. Optional aggregate thresholds can fail evaluation.

`scripts/evaluate_hybrid_retrieval.py` independently reports dense-only, BM25-only and RRF metrics: Hit@5, MRR@20, exact entity hits and expected source/page hits. It reloads indexes without rebuilding them. Aggregate thresholds determine exit status; unlabeled metrics are excluded. Real dense evaluation requires the embeddings opt-in and incurs cost.

Manual answer review checks relevance, groundedness, citation usefulness, clarity and reflective framing. Chart facts should match the validated chart, book claims should be supported by the cited passages, and answers must not give diagnoses, guarantees or medical, legal or financial advice. Automated tests do not use an LLM judge.
