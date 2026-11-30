# Human Design RAG

A local chat app and CLI for focused Human Design questions. Answers cite passages from the indexed books and can use facts from your uploaded BodyGraph chart image.

Ask about one topic at a time: Type, Strategy, Authority, Profile, Definition, or a Center, Gate or Channel. Full-chart readings are not supported. Answers are reflective information, not medical, legal or financial advice.

## Use Docker

You need Docker with Compose (Docker Desktop includes both) and your own OpenAI API key. The image already contains the app and the complete knowledge index; no clone, Python or PDFs are needed.

1. Download [hd-rag-starter-0.2.1.tar.gz](https://github.com/ctkuo2438/HD_rag/releases/download/v0.2.1/hd-rag-starter-0.2.1.tar.gz) from the [v0.2.1 release](https://github.com/ctkuo2438/HD_rag/releases/tag/v0.2.1) and extract it. In that folder, copy `.env.example` to `.env` and fill in your key:

   ```dotenv
   OPENAI_API_KEY=replace-with-your-openai-key
   ```

2. Start the app, then open http://127.0.0.1:8501 (stop anything else using port 8501 first):

   ```sh
   docker compose pull
   docker compose up -d
   ```

3. Stop it with `docker compose down`. Conversations and parsed charts stay in the Compose volume `history`; `docker compose down -v` deletes them.

**Submitting a question makes paid OpenAI calls with your key**; opening the page does not. Model defaults come from [compose.yaml](compose.yaml), so your account needs access to those models. Optional Cohere reranking and changing settings are covered in the [Docker guide](docker/README.md).

## Run from source

Requires Python 3.11+ and [uv](https://docs.astral.sh/uv/). A checkout contains no keys and no index.

```sh
uv sync
cp -n .env.example .env
```

In `.env`, set your key and a generation model that supports Responses API structured output, then turn on the paid calls you want. Every paid switch is off by default, and process environment values override `.env`. `HD_VISION_REAL_API` is only needed for chart images.

```dotenv
OPENAI_API_KEY=replace-with-your-openai-key
HD_RAG_GENERATION_MODEL=replace-with-your-responses-model
HD_RAG_REAL_EMBEDDINGS=1
HD_RAG_REAL_GENERATION=1
HD_VISION_REAL_API=1
```

Build the index once from your PDFs in `data/pdfs/`. This sends the PDF text to OpenAI for embeddings and costs money; existing indexes are never overwritten ([rebuild details](docs/development.md#hybrid-index-rebuilds)).

```sh
HD_RAG_REAL_EMBEDDINGS=1 uv run python scripts/build_hybrid_index.py
```

Start the web app and open http://127.0.0.1:8501; stop it with Ctrl+C:

```sh
uv run python scripts/web_app.py
```

Attach a chart image (PNG, JPEG, WebP or GIF, up to 20 MB) with **+** and keep asking in the same conversation. The first read can take a few minutes; later questions reuse the saved chart. Click the chart name at the top to see the facts answers can use. Conversations are saved to `storage/web_app.sqlite3`; `--host`, `--port` and `--db` change the defaults.

Or ask from the CLI; `--help` lists the options:

```sh
uv run python scripts/ask_human_design.py "What is Sacral Authority?"
uv run python scripts/ask_human_design.py "How should I make decisions?" --bodygraph path/to/chart.png --json
```

For Cohere reranking, also set `COHERE_API_KEY`, `HD_RAG_RERANK_MODEL`, `HD_RAG_RERANK_PROVIDER=cohere` and `HD_RAG_REAL_RERANK_API=1`, and start with `uv run --extra rerank ...`. To run your source in Docker against a local index, see [local development](docker/README.md#optional-local-development) in the Docker guide.

## How it works

Each question searches the same book chunks two ways, by meaning (Chroma) and by keywords (BM25). Reciprocal rank fusion merges the results, optional Cohere reranks them, and the top passages are cited as `[S1]`, `[S2]`. A chart image is read once by OpenAI Vision, checked with deterministic rules, and saved with the conversation; only facts relevant to the question reach the answer. A follow-up such as "What does that mean?" is first restated as a standalone question, shown as "Answered as". Requests for a full reading return `needs_focus`, and invalid charts or missing evidence stop before an answer is generated. See [docs/development.md](docs/development.md) for details.

## Costs and privacy

You pay for your own API usage. OpenAI receives the question for embeddings, chart images for Vision, and the question with the selected passages and chart facts for the answer. A follow-up also sends the conversation's recent turns, once to restate it and once with the answer. Optional Cohere receives the question and candidate passages.

Each answer shows how long it took and how many OpenAI tokens it used. The web app also logs one line per answer with each stage's duration and token counts, never its content ([format](docs/development.md#timings-and-token-counts)).

Conversations and parsed charts are kept in a local SQLite file readable only by your user account and tied to your browser by a cookie; chart images are never stored. Deleting a conversation removes it, and deleting the file removes all history. The app listens only on localhost and loads nothing from other sites.

Never commit keys, `.env`, PDFs, chart images or `storage/`. The release image includes indexed book passages but no PDFs, keys or private data.

## Development

Tests are offline and free. Run the [full offline check](docs/development.md#offline-verification) before committing; it sets every paid switch to 0 explicitly, because `.env` can turn them on. `uv run python scripts/smoke_offline.py --browser` runs the real app with fake providers in headless Chrome, and the [feature map](docs/verification.md) lists what each check verifies. Project rules are in [AGENTS.md](AGENTS.md).
