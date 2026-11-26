"""A minimal local RAG system that answers questions about the employee handbook.
sentence-transformers makes the embeddings on this computer. The Gemini API generates the answers.

    python rag.py index                # Offline step: read the documents, split, embed, and store the chunks.
    python rag.py search "question"    # Search only. Shows the chunks that the search finds. Does not call the LLM.
    python rag.py ask "question"       # Full RAG: search, build the prompt, and generate the answer with Gemini.
    python rag.py eval [file.json]     # Measure retrieval with eval/questions.json (or another file): vector only, and vector + rerank.
    python rag.py serve                # Start the API server. It keeps the models in memory. API docs: http://127.0.0.1:8000/docs
    python rag.py ocr [file-or-folder] # Read scanned PDFs and images (default folder: scans/) with Tesseract. Writes data/<name>.md.

Embedding runs on this computer with Qwen3-Embedding from Hugging Face.
Generation uses the Gemini API (free tier). Only the top chunks go to the cloud.
The code is in lrag/. Each file does one step. See lrag/__init__.py.
"""
import sys

from lrag.timing import tick  # Import this first. It starts the timer, so the timer also measures the next import.
from lrag import evaluate, pipeline  # noqa: E402  Loads torch, sentence-transformers, chromadb, and genai.

tick("Import packages (torch, sentence-transformers, chromadb, genai)")


def main():
    cmd, *rest = sys.argv[1:] or ["help"]
    if cmd == "index":
        pipeline.build_index()
    elif cmd == "search" and rest:
        for score, c in pipeline.search(rest[0]):
            print(f"[{score:.3f}] ({c['source']})\n{c['text']}\n")
    elif cmd == "ask" and rest:
        pipeline.ask(rest[0])
    elif cmd == "eval":
        evaluate.run(*rest[:1])  # Optional: a different questions file.
    elif cmd == "serve":
        import uvicorn

        from lrag.config import API_KEY, HOST, PORT

        if HOST != "127.0.0.1" and not API_KEY:
            print(f"Warning: the server listens on {HOST} without LRAG_API_KEY. Anyone who can connect can use it.")
        uvicorn.run("lrag.server:app", host=HOST, port=PORT)
    elif cmd == "ocr":
        from lrag import ocr  # Load it here, not at the top. The OCR packages are optional for the other commands.

        ocr.run(*rest[:1])  # Optional: one file or one folder. The default folder is scans/.
    else:
        print(__doc__)


if __name__ == "__main__":
    main()
