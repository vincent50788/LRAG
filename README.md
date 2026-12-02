# LRAG: a locally stored employee handbook RAG system

LRAG answers questions about an employee handbook. Search runs on your computer. Generation runs in the cloud.

- **Search (local):** [sentence-transformers](https://sbert.net) with `Qwen/Qwen3-Embedding-0.6B` finds chunks. `Qwen/Qwen3-Reranker-0.6B` sorts them again. The handbook does not leave the computer.
- **Generation (cloud):** the Gemini API free tier. The system sends only the question and the top 3 chunks.

![LRAG demo](docs/demo.gif)

The 14 documents in `data/` (127 chunks) are for a fictional company, Starriver Tech. Three more files in `data/` (6 chunks) are OCR output from `scans/`. See [OCR input](#ocr-input).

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

Use this path to change the code, run the experiments, or use the command line.

### Requirements

- Python 3 with `venv` (tested on Python 3.14, Apple Silicon).
- About 2.5 GB of disk space for the two models. They download on first use to `~/.cache/huggingface/hub/`.
- A Gemini API key, only for `ask`.
- Tesseract, only for `ocr`: `brew install tesseract`.

### Install and run

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
export GEMINI_API_KEY=...
.venv/bin/python rag.py index
.venv/bin/python rag.py ask "What do I do if I forget to clock in?"
.venv/bin/python rag.py eval
```

The first `index` downloads the embedding model (1.1 GB). The first `ask` downloads the reranker (1.2 GB).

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
| `GET /`        | (none)                                | Redirects to `/docs`. Needs no API key.                                     |
| `GET /health`  | (none)                                | `{"status": "ok", "chunks": 133}`. Needs no API key.                        |
| `POST /search` | `{"question": "...", "k": 3}`         | `{"results": [{"score", "source", "text"}]}`. `k` is optional (1 to 20).    |
| `POST /ask`    | `{"question": "..."}`                 | `{"answer", "model", "sources"}`                                            |
| `POST /ask`    | `{"question": "...", "stream": true}` | Server-sent events: `sources`, then `token` events, then `done` or `error`. |
| `POST /index`  | (none)                                | Rebuilds the index from `data/*.md`: `{"chunks": 133}`                      |

Status codes:

- 401: wrong API key.
- 409: no documents to index. The old index stays.
- 422: bad input.
- 502: all Gemini models failed.
- 503: no index, or no `GEMINI_API_KEY`.

With `stream`, a Gemini failure comes as an `error` event, because the status is already 200.

- **Access:** by default, only the same computer can connect, and there is no password. Before you allow other computers (`LRAG_HOST=0.0.0.0`), set `LRAG_API_KEY`. Clients then send the header `X-API-Key`. The server does not use HTTPS. On an untrusted network, put a reverse proxy with HTTPS in front of it.
- **One process:** searches and index rebuilds run one at a time. A search waits while the index rebuilds. Do not start more than one worker.
- **Reindex:** while the server runs, use `POST /index`. Do not run `rag.py index` from a second process on the same index.

## Docker notes

- **Documents:** compose mounts `./data` into the container. Edit the files, then call `POST /index`. A restart does not rebuild the index.
- **OCR and eval:** run `docker compose exec lrag python rag.py eval`. `ocr` writes to your `data/` folder. On Linux, the container user (UID 1000) needs write access to it.
- **Memory:** give Docker at least 10 GB. We measured up to 8.4 GB with both models loaded. `RERANK=0` needs less.
- **Speed:** Docker on a Mac cannot use the Apple GPU. A full index took 36 s to more than 100 s, and a search with rerank took 14 s to 34 s. On the Mac itself, they take about 7 s and 2 s. `RERANK=0` makes search much faster but less accurate.
- **Very slow or stuck:** set `OMP_NUM_THREADS` in `.env` to less than the number of CPUs in Docker (for example, 8 of 10). In one test with 10 threads, indexing did not finish in 30 minutes. With 8 threads, it took 84 s. Other runs with 10 threads were normal.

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
| `LRAG_API_KEY`   | (none)                      | If set, the API needs the header `X-API-Key` (except `/health`).                         |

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
| Embedding    | `lrag/embedding.py` `Qwen3EF`     | Sentences with a similar meaning get similar vectors. Use the **same** model for questions and chunks. Qwen3 needs the `query` prompt for questions, not for chunks.  |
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
scans/              OCR inputs: the sample PDF, its script (make_sample_scan.py), and two sample images
eval/
  questions.json      54 handbook questions, with the correct chunk for each
  ocr_questions.json  11 OCR questions (10 about the travel guide, 1 about the image)
docs/demo.gif       The demo GIF for this README
chroma_db/          The vector index (git ignores it)
tests/              Tests for the API server and the model fallback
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

### Vector store: Chroma

`build(chunks)` stores the chunks. `search(q, k)` returns the top k as `[(similarity, chunk), ...]`. The index is in `chroma_db/`.

- The code gives Chroma only text. The custom `Qwen3EF` calculates the vectors. For chunks, Chroma calls `__call__`. For questions, Chroma calls `embed_query`, which adds the `query` prefix.
- Chroma uses an HNSW graph index. A search visits only part of the graph, so it stays fast with many chunks. The results are **approximate**. A search can miss the true first result.
- Chroma supports persistent storage and metadata filters.

### Rerank

- The embedding model is a **bi-encoder**. It encodes the question and each chunk separately. The index stores the chunk vectors in advance, so search is fast. The model never sees the question and the chunk together.
- The reranker is a **cross-encoder**. It reads the question and one chunk together and gives one score. It is more accurate, but it needs one model call for each chunk and cannot use an index.
- The vector search gets 20 candidates fast. The reranker reads only those 20 and keeps the best 3.
- Rerank only changes the order. If the correct chunk is not in the 20 candidates, rerank cannot find it.
- With rerank, `search` shows P("yes") from the reranker (0–1), not the cosine similarity. Do not compare the two scores.

Results of `rag.py eval` (54 questions, 127 chunks, Apple Silicon):

| Method          | hit@1 | hit@3 | Time for each question |
| --------------- | ----- | ----- | ---------------------- |
| Vector only     | 48/54 | 52/54 | --                     |
| Vector + rerank | 48/54 | 54/54 | +2.1 s                 |

Rerank finds the correct chunk in the top 3 for all questions. It also moves some correct chunks down from position 1, so hit@1 does not change. A test set of 54 questions is small, so a difference of 1 or 2 questions can be chance. With only 2 documents (11 chunks), rerank was not useful: the 20 candidates were all the chunks, and all chunks fit in the prompt.

## OCR input

OCR (Optical Character Recognition) reads the text in a picture. It is not a RAG step. It runs **before** chunking and only makes text.

```
scans/*.pdf, *.png, *.webp ─Tesseract─▶ data/<name>.md ─▶ index ─▶ ask
```

- Tesseract is a program, not a Python package. It reads English by default. For another language, run `brew install tesseract-lang` and set `OCR_LANG`, for example `OCR_LANG=eng+chi_tra`.
- `rag.py ocr [file-or-folder]` reads one file or a folder (default: `scans/`). The code copies a PDF page that has a text layer, because OCR would only add errors. It draws a page with no text layer as a picture and reads it with OCR. An image (PNG, JPG, WebP, TIFF) always goes to OCR.
- OCR text has no headings, but the chunker needs `##` headings. The loader writes one `## Page N` for each page, and each page becomes one chunk. The page number also gives each answer a source: "Overseas Travel Guide > Page 2".
- The output is a normal file in `data/`. Look for OCR mistakes and fix them by hand. The comment at the top records the source file and the settings. OCR is a separate command on purpose: you can check the text before it goes into the index.
- A page is a coarse chunk. If your pages are dense, try to split each page into paragraphs and compare the `eval` results.

The sample is `scans/starriver-tech-overseas-travel-guide.pdf`: 4 pages, no text layer, a small tilt, blur, and noise. `scans/make_sample_scan.py` makes it. The text in that script is the right answer for OCR. The guide gives the overseas limits that the handbook only mentions.

Run the questions about the guide with `rag.py eval eval/ocr_questions.json`. The correct chunks in that file use the headings that the loader writes (`... > Page 2`), not text that OCR read. If the key were OCR text, an OCR mistake would look like a retrieval miss.

`scans/` also has two images that are not part of the Starriver story. They test the image path (one `## Page 1` for each image):

- `she_sells_sea_shell.jpg`: a children's poster. OCR reads the poem well but misreads the decorative title ("Ssastotin" instead of "Seashells").
- `safety_check_word.jpg`: a logo with only the word "SIMPLE". It makes a chunk with one word. `eval/ocr_questions.json` has one question for it ("what's the word for saftey check?"). The typo is on purpose.

To remove them from the index, delete their `.md` files from `data/` and run `index` again.

### Results on the travel guide

We measured these before we added the two images (10 questions, 131 chunks, 300 DPI). The file now has 11 questions and the index has 133 chunks. Run `rag.py eval eval/ocr_questions.json` for the current numbers.

| Method          | hit@1 | hit@3 |
| --------------- | ----- | ----- |
| Vector only     | 8/10  | 10/10 |
| Vector + rerank | 10/10 | 10/10 |

### Experiment: make the OCR worse

Lower `OCR_DPI`, run `rag.py ocr`, then `index`, then `eval eval/ocr_questions.json`. At the end, run `rag.py ocr` without `OCR_DPI` to restore the text.

| OCR_DPI | Text compared with the 300 DPI text | Vector only (hit@1, hit@3) | Vector + rerank (hit@1, hit@3) |
| ------- | ----------------------------------- | -------------------------- | ------------------------------ |
| 300     | the reference                       | 8/10, 10/10                | 10/10, 10/10                   |
| 100     | 99.8% the same                      | 8/10, 10/10                | 10/10, 10/10                   |
| 72      | 97.7% the same                      | 9/10, 10/10                | 10/10, 10/10                   |
| 50      | 47.1% the same                      | 7/10, 10/10                | 8/10, 10/10                    |
| 36      | 10.7% the same                      | 4/10, 9/10                 | 2/10, 6/10                     |

"The same" is the `difflib` ratio between the two OCR texts. It is not an accuracy against the original text.

- At 72 DPI, the text has visible mistakes ("Startiver", "approvesit"), but retrieval does not get worse. The embedding encodes the meaning of the whole chunk, so a few wrong letters change the vector very little.
- At 50 DPI, about half of the text is different, and the correct page is still in the top 3 for all 10 questions.
- Retrieval breaks only at 36 DPI, when almost all of the text is lost. Then the reranker is **worse** than the vector search (6/10 against 9/10 at hit@3). With 10 questions, this is a hint, not a proof.
- hit@k checks only that the right page is found. It does not check the numbers on it. If OCR changes "NT$4,500" to "NT$4,800", retrieval still works but the answer is wrong. When numbers matter, compare the answer with the scan.

## Experiments

1. Run `RERANK=0 .venv/bin/python rag.py search "Can I use my own phone for work?"`. The correct chunk, "Device Use", is in position 3. Top-3 retrieval still finds it. **This is why K is not 1.** Run the same search without `RERANK=0`. The reranker moves Device Use to position 1.
2. Change `split()` in `lrag/chunking.py` to split at each line. Run `index` again. Search the same question and compare the scores.
3. Run `ask "Does the company give parking spaces to employees?"`. The handbook does not answer this. Check if the model says that it does not know.
4. Remove the rules from `SYSTEM_PROMPT` in `lrag/llm.py`. Ask question 3 again and look for hallucination.
5. Add a new .md file to `data/` and run `index` again. You can then ask about the new content with no code change.
6. Run `EMBED_MODEL=Qwen/Qwen3-Embedding-4B .venv/bin/python rag.py index`, then run `search`. **Do not compare scores from different models directly.** Compare the gap between result 1 and result 2. A larger gap shows that the model separates the correct chunk better.
7. Search with a question in a different language, for example Spanish. A multilingual embedding model can search across languages.
8. Run `rag.py eval`. Look at the questions that go down with rerank, not only the ones that go up. Then add your own questions to `eval/questions.json`. Without a test set, you cannot know if a change helps.

## Not included on purpose

- Hybrid search (BM25 keywords and vectors). Vector search often fails on proper nouns and ID numbers.
- Word and other file types (OCR reads only PDFs and images), multi-turn conversation, a web UI.
- HTTPS, user accounts, and rate limits for the API server.
- Layout-aware OCR. Tesseract reads tables and multiple columns in the wrong order. For such scans, try a tool such as [Docling](https://docling.ai).
- A local LLM for generation (for example, `ollama pull qwen3:8b`). Generation then runs offline, and no data leaves the company.
