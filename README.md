# LRAG: a locally stored employee handbook RAG system

LRAG answers questions about an employee handbook. Search runs on your computer. Generation runs in the cloud.

- **Search (local):** [sentence-transformers](https://sbert.net) with `Qwen/Qwen3-Embedding-0.6B` finds chunks. `Qwen/Qwen3-Reranker-0.6B` sorts them again. The handbook does not leave the computer.
- **Generation (cloud):** the Gemini API free tier. The system sends only the question and the top 3 chunks.

![LRAG demo](docs/demo.gif)

The 14 documents in `data/` (127 chunks) are for a fictional company, Starriver Tech. Two more files in `data/` (5 chunks) are OCR output from `scans/`. You can make them again with `rag.py ocr`.

## Quick start (Docker)

You need:

- Docker, with at least 10 GB of memory.
- A free Gemini API key from [aistudio.google.com](https://aistudio.google.com).

1. Create the settings file. Put your `GEMINI_API_KEY` in `.env`.

   ```bash
   cp .env.example .env
   ```

2. Pull the image (`vincentkuo0310/lrag` on Docker Hub) and start the server. The first start downloads the models (about 2.5 GB).

   ```bash
   docker compose up -d
   docker compose logs -f
   ```

3. Wait until the server is ready.

   ```bash
   curl -s http://127.0.0.1:8000/health
   ```

4. Ask a question.

   ```bash
   curl -s http://127.0.0.1:8000/ask -H 'content-type: application/json' \
     -d '{"question": "What do I do if I forget to clock in?"}'
   ```

5. Stop the server. The models and the index stay in Docker volumes. `docker compose down -v` also deletes them.

   ```bash
   docker compose down
   ```

The interactive API docs are at http://127.0.0.1:8000/docs. For the endpoints, see [API server](#api-server). The `Dockerfile` and `compose.yaml` are in this repository.

## Run natively on macOS

Use this path if you'd like to change some codes, run some experiments, or use the command line version of LRAG.

### Requirements

- A Gemini API key, only for `ask` feature.
- Tesseract, only for `ocr` feature: `brew install tesseract`.

### Install and run

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
export GEMINI_API_KEY=...
.venv/bin/python rag.py index
.venv/bin/python rag.py ask "What do I do if I forget to clock in?"
.venv/bin/python rag.py eval
```

To read the sample scans with OCR, run these commands. Then run `index` again.

```bash
brew install tesseract
.venv/bin/python rag.py ocr
```

### Commands

| Command                       | What it does                                                                                                             | Needs the key? |
| ----------------------------- | ------------------------------------------------------------------------------------------------------------------------ | -------------- |
| `rag.py index`                | Reads `data/*.md`, splits, embeds, and stores the chunks in `chroma_db/`. It deletes the old index and builds a new one. | No             |
| `rag.py search "question"`    | Shows the top 3 chunks and their scores. Does not call the LLM.                                                          | No             |
| `rag.py ask "question"`       | Searches, reranks, builds the prompt, and streams the answer from Gemini.                                                | Yes            |
| `rag.py eval [file.json]`     | Measures hit@1 and hit@3, with and without rerank. The default file is `eval/questions.json`.                            | No             |
| `rag.py serve`                | Starts the API server. See [API server](#api-server).                                                                    | Only `/ask`    |
| `rag.py ocr [file-or-folder]` | Reads scanned PDFs and images (default folder: `scans/`) with Tesseract. Writes `data/<name>.md`. Run `index` after it.  | No             |

Any other input prints the help text.

### Tests

```bash
.venv/bin/python -m unittest discover tests
```

The tests cover the API and the model fallback. They need no models and no network.

## API server

The command line loads the models on each run. The API server (`lrag/server.py`, FastAPI) loads them once and keeps them in memory. If there is no index, it builds one before it accepts requests.

```bash
export GEMINI_API_KEY=...
.venv/bin/python rag.py serve
```

The server listens on http://127.0.0.1:8000.

| Endpoint       | Body                                  | Result                                                                      |
| -------------- | ------------------------------------- | --------------------------------------------------------------------------- |
| `GET /`        | (none)                                | Redirects to `/docs`.                                     |
| `GET /health`  | (none)                                | `{"status": "ok", "chunks": 132}`.                        |
| `POST /search` | `{"question": "...", "k": 3}`         | `{"results": [{"score", "source", "text"}]}`. `k` is optional (1 to 20).    |
| `POST /ask`    | `{"question": "..."}`                 | `{"answer", "model", "sources"}`                                            |
| `POST /ask`    | `{"question": "...", "stream": true}` | Server-sent events: `sources`, then `token` events, then `done` or `error`. |
| `POST /index`  | (none)                                | Rebuilds the index from `data/*.md`: `{"chunks": 132}`                      |

Status codes:

- 409: no documents to index. The old index stays.
- 422: bad input.
- 502: all Gemini models failed.
- 503: no index, or no `GEMINI_API_KEY`.

- **Access:** the API has no login and no HTTPS. By default, only the same computer can connect. Do not set `LRAG_HOST=0.0.0.0` (or `LRAG_BIND=0.0.0.0` in Docker) on an untrusted network.
- **One process:** searches and index rebuilds run one at a time. A search waits while the index rebuilds. Do not start more than one worker.
- **Reindex:** while the server runs, use `POST /index`. Do not run `rag.py index` from a second process on the same index.

## Configuration

Settings are in `lrag/config.py`. These environment variables change them:

| Variable         | Default                     | Meaning                                                                                  |
| ---------------- | --------------------------- | ---------------------------------------------------------------------------------------- |
| `GEMINI_API_KEY` | (none)                      | The Gemini API key. Only `ask` (command or endpoint) needs it.                           |
| `EMBED_MODEL`    | `Qwen/Qwen3-Embedding-0.6B` | The embedding model. If you change it, run `index` again.                                |
| `RERANK_MODEL`   | `Qwen/Qwen3-Reranker-0.6B`  | The reranker model.                                                                      |
| `RERANK`         | `1`                         | `RERANK=0` turns off rerank. Search then uses only the vector order.                     |
| `CHAT_MODEL`     | `gemini-flash-latest`       | The Gemini model for the answer. If it fails, the code tries `gemini-flash-lite-latest`. |
| `OCR_LANG`       | `eng`                       | The Tesseract language. Join several with `+`, for example `eng+chi_tra`.                |
| `OCR_DPI`        | `300`                       | The resolution to draw a scanned PDF page before OCR.                                    |
| `LRAG_HOST`      | `127.0.0.1`                 | The address of the API server. The Docker image sets `0.0.0.0`.                          |
| `LRAG_PORT`      | `8000`                      | The port of the API server. With compose, it is the port on your computer.               |

`TOP_K` (3 chunks in the prompt) and `CANDIDATES` (20 chunks from the vector search) are constants in `lrag/config.py`.

## Troubleshooting

| Problem                                              | Cause and fix                                                                                               |
| ---------------------------------------------------- | ----------------------------------------------------------------------------------------------------------- |
| `ask` fails with an API key error                    | Set `GEMINI_API_KEY` in the same shell. `search` and `eval` do not need it.                                 |
| `ask` is slow, or the model is busy (HTTP 429 / 503) | The free tier is often busy. The code retries with `gemini-flash-lite-latest`. Wait a minute and try again. |
| Search results look wrong after a model change       | The index has vectors from the old model. Run `index` again.                                                |
| New or changed file in `data/` has no effect         | Run `index` again. `ocr` does not update the index.                                                         |
| `Tesseract is not installed`                         | Run `brew install tesseract`. It is a program, not a Python package.                                        |
| `Missing package (pytesseract...)`                   | Run `.venv/bin/pip install -r requirements.txt`.                                                            |
| OCR text has strange letters or words                | Normal for OCR. Fix `data/<name>.md` by hand, or use a higher `OCR_DPI`. Then run `index` again.            |
| `eval` stops with a JSON error                       | Check the commas in your questions file. Every item needs a comma after it, except the last.                |
| The first command is very slow                       | It downloads a model (about 1 GB). Later runs use the cache in `~/.cache/huggingface/hub/`.                 |

## How it works

An LLM did not see your company handbook during training. RAG (Retrieval-Augmented Generation) **finds the related text first, then puts that text in the prompt**. The LLM then answers from that text. A **chunk** is one part of a document. The system stores, finds, and sends each chunk as one unit.

```
Offline (ocr)    scans/*.pdf, *.png ─OCR─▶ data/*.md   (optional: only for scans and images)
Offline (index)  data/*.md ─split─▶ chunks ─embed─▶ vectors ─▶ chroma_db/
Online (ask)     question ─embed─▶ vector ─cosine similarity─▶ top 20 chunks ─rerank─▶ top 3 chunks ─add to prompt─▶ LLM ─▶ answer
```

| Step         | Location                          | Key points                                                                                                                                                           |
| ------------ | --------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Chunking     | `lrag/chunking.py` `split()`      | Splits the text at each `##` heading. A chunk that is too large dilutes its vector. A chunk that is too small loses its context.                                     |
| Embedding    | `lrag/embedding.py` `Qwen3EF`     | Sentences with a similar meaning get similar vectors. Use the **same** model for questions and chunks. Qwen3 needs the `query` prompt for questions, not for chunks. |
| Retrieval    | `lrag/vector_store.py` `search()` | Sorts the chunks by cosine similarity and takes the top 20 candidates.                                                                                               |
| Rerank       | `lrag/rerank.py` `rerank()`       | A cross-encoder reads the question and each candidate together, and keeps the best 3. `RERANK=0` turns it off.                                                       |
| Augmentation | `lrag/llm.py` `SYSTEM_PROMPT`     | Gives the model three rules: use only the reference material, give the source, and say "I do not know" when the answer is missing. These rules reduce hallucination. |
| Generation   | `lrag/llm.py` `generate()`        | Calls the Gemini API and streams the answer. Retrieval and generation can use models from different vendors.                                                         |

Code path:

- `rag.py index` calls `pipeline.build_index()`, then `chunking.load_chunks()`, then `vector_store.build()`.
- `rag.py ask` calls `pipeline.ask()`, then `vector_store.search()` (20 candidates), then `rerank.rerank()` (best 3), then `llm.generate()`.
- `rag.py eval` calls `vector_store.search()` and `rerank.rerank()`. It does not call the LLM.

### Project structure

```
rag.py              Command-line entry point: index / search / ask / eval / ocr / serve
lrag/
  config.py         Settings: paths, model names, Top-K, rerank
  timing.py         tick(): prints the time of each step
  ocr.py            Step 0: OCR. Reads scans/ with Tesseract, writes data/*.md
  chunking.py       Step 1: chunking
  embedding.py      Step 2: embedding (Qwen3EF)
  vector_store.py   Step 3: Chroma index and search
  rerank.py         Step 3b: rerank with Qwen3-Reranker
  llm.py            Step 4: prompt and Gemini generation
  pipeline.py       Connects steps 1–4: build_index() / search() / ask()
  server.py         The API server (FastAPI)
  evaluate.py       hit@1 and hit@3, with and without rerank
data/               The documents to search (*.md): 14 handbook files and the OCR output
scans/              OCR inputs: the sample PDF, its script (make_sample_scan.py), and a sample image
eval/
  questions.json      54 handbook questions, with the correct chunk for each
  ocr_questions.json  11 OCR questions (10 about the travel guide, 1 about the image)
docs/demo.gif       The demo GIF for this README
chroma_db/          The vector index (git ignores it)
tests/              Tests for the API server, the model fallback, and chunking
Dockerfile          The image of the API server
compose.yaml        Runs the image as a background service, with volumes for the models and the index
.env.example        A template for the .env file that compose reads
requirements.txt    The Python packages, with pinned versions
```

### Test set format

`eval/*.json` is a list of questions. `expected` is the first line of the correct chunk: "document title > section heading".

```json
[
  {
    "q": "When does my salary arrive each month?",
    "expected": "Starriver Tech Compensation and Payroll Policy > Pay Day"
  }
]
```

A question is a hit@k when its `expected` chunk is in the first k results. If you rename a heading in `data/`, update `expected` too.
