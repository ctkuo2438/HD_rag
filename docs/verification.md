# Verification and feature map

Unit tests check each module in isolation, and passing them does not prove the app works for a user. This page lists the user-facing features, how a user reaches each one, what correct behavior looks like, and which automated check verifies it. When you add or change a user-facing feature, update its row and add a smoke check when the feature crosses modules.

## Offline smoke check

[scripts/smoke_offline.py](../scripts/smoke_offline.py) builds a synthetic PDF and a temporary hybrid index. It then runs scripted questions through real PDF extraction, chunking, Chroma, BM25, RRF, prompt rendering, answer validation and the web app. Only the embedding model, the answer model and Vision extraction are deterministic fakes. The fake answers use shapes real models produce, such as grouped citations and Markdown images. The corpus includes heading-only and page-number pages, as real books do.

The check never reads `.env`, production indexes or private charts, and calls no provider. Its output names statuses, error codes and citation IDs, never passages or prompts. Use the [offline environment](development.md#offline-verification) and replace `uv run pytest` with:

```sh
uv run python scripts/smoke_offline.py            # pipeline and web app checks
uv run python scripts/smoke_offline.py --browser  # also drive headless Chrome
```

The default test run already includes the pipeline and web app checks through `tests/test_smoke_offline.py`. The web app checks call the real FastAPI routes in process.

The browser checks are opt-in, because they need Chrome or Chromium on macOS or Linux; set `HD_SMOKE_CHROME` to use another executable. They run the real app in a local uvicorn server and drive it with headless Chrome. They also count requests to a local server that stands in for an attacker: the server is shown to record requests, and the page's Content-Security-Policy must stop the browser from reaching it. After a reload, the saved conversation must reopen from the sidebar, and a follow-up there must show the question it was answered as. A chart attached in a new chat must appear in the saved chart panel. Screenshots of the light, dark and phone layouts, the reopened conversation and the phone sidebar are saved under `<work-dir>/screenshots`; the work directory is printed and kept. Run the browser checks after changing the page, answer rendering or Markdown validation.

## Feature map

| ID | Feature | How a user reaches it | Correct behavior | Automated checks |
| --- | --- | --- | --- | --- |
| F1 | Knowledge question | Ask without uploading a chart | An answer with bracket citations; sources list file and page | smoke: pipeline; `test_reading_pipeline.py` |
| F2 | Grouped citations | The model writes `[S1, S2]` | Every grouped ID is validated and listed under Sources | smoke: pipeline, web, browser; `test_generation.py` |
| F3 | Short pages as sources | A heading-only or page-number page reaches the final sources | A normal answer, not a `private_output` failure | smoke: pipeline; `test_generation.py` |
| F4 | Links and images in answers | The model returns a Markdown link, image or URL | Rejected as `unsafe_markdown`; the browser fetches nothing | smoke: pipeline, web, browser; `test_generation.py`, `test_reading_models.py`, `test_web_app.py` |
| F5 | Unknown citations | The model cites an ID it was not given | Rejected as `unknown_citation` | smoke: pipeline; `test_generation.py` |
| F6 | Full-reading requests | Ask for a complete chart reading | `needs_focus` before any provider | smoke: pipeline; `test_reading_pipeline.py`, `test_web_app.py` |
| F7 | Chart question | Upload a chart image and ask | The answer uses only the chart facts selected for the question | smoke: pipeline; `test_query_builder.py`, `test_reading_pipeline.py` |
| F8 | Underivable Authority | Ask about a chart whose Authority the rules cannot derive | No `Needs Review` fact in prompts or retrieval queries | smoke: pipeline; `test_chart_context.py` |
| F9 | Invalid chart | Upload a chart that fails validation | `invalid_chart` before retrieval or generation | smoke: pipeline; `test_reading_pipeline.py` |
| F10 | Same chart, next question | Ask again in the same conversation | The saved chart is reused without the image or a new extraction | smoke: web; `test_web_app.py` |
| F11 | Insufficient evidence | Retrieval returns no final sources | `insufficient_evidence` without generation | `test_reading_pipeline.py` |
| F12 | Hybrid index build and reload | Run `scripts/build_hybrid_index.py`, then ask | Matching Chroma and BM25 identity; queries never rebuild | `test_hybrid_index.py`, `test_bm25.py`; the smoke check also builds and reloads a real index |
| F13 | Chart extraction CLI | Run `scripts/extract_bodygraph.py` | Parsed, derived and validated chart JSON | `test_extract_bodygraph.py`; the [mock-response smoke command](development.md#tests-and-diagnostics) |
| F14 | Real providers | Enable paid opt-ins with real keys | Real embeddings, answers, Vision and optional Cohere work | Manual only, after explicit authorization |
| F15 | Conversation history | Reload the page or pick a conversation in the sidebar | Saved questions and answers reappear; other browsers see none of them; deleting removes the answers and charts no other conversation uses | smoke: web, browser; `test_web_app.py`, `test_conversations.py` |
| F16 | Follow-up questions | Ask "What does that mean?" after an answer | The follow-up is retrieved and scoped as a standalone question shown as "Answered as"; recent turns reach the prompt as untrusted context without old citation IDs | smoke: web, browser; `test_conversation_memory.py`, `test_web_app.py` |
| F17 | Saved chart panel | Click the chart name in the top bar | The panel lists the facts answers can use: basics, Definition groups, Channels, Centers, Gates and activations; values the rules could not derive are left out | smoke: web, browser; `test_web_app.py` |
| F18 | Answer time and tokens | Ask any question | Below the answer, its time and OpenAI input plus output tokens, the same after reopening; nothing for `needs_focus` | smoke: web, browser; `test_web_app.py`, `test_tracing.py` |

## Not covered offline

- Whether a real model follows the prompt, for example by citing correctly or avoiding links, and whether it restates follow-ups faithfully. Validation rejects violations, but only a paid answer review shows how often they happen.
- Retrieval quality with real embeddings. Use `scripts/evaluate_hybrid_retrieval.py`, which incurs embedding cost.
- Vision accuracy on real charts. Use `scripts/evaluate_bodygraph_extraction.py` with manually verified labels.
- Visual layout beyond the browser screenshots.
