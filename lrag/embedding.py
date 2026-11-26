"""Step 2, embedding: change text into vectors. Text with a similar meaning gets a vector with a similar direction.

Use the same model for the questions and the chunks. If you change the model, run index again.
"""
from functools import cached_property

import torch
from chromadb import EmbeddingFunction
from sentence_transformers import SentenceTransformer

from .config import EMBED_MODEL


def model_kwargs():
    """The models are saved as bfloat16. On many CPUs (for example, in Docker) bfloat16 is very slow: we measured 10x.
    Thus without a GPU, load as float32. It needs twice the memory. With a GPU (CUDA or Apple MPS), keep the default."""
    if torch.cuda.is_available() or torch.backends.mps.is_available():
        return {}
    return {"dtype": torch.float32}


class Qwen3EF(EmbeddingFunction):
    """The embedding function (EF) that Chroma uses.
    Qwen3-Embedding is asymmetric. It encodes a chunk as it is. It adds the `query` prefix to a question.
    The Chroma built-in SentenceTransformerEmbeddingFunction does not override embed_query.
    With that class, questions do not get the prefix."""

    def __init__(self, model_name=EMBED_MODEL):
        self.model_name = model_name  # Do not use self.name. EmbeddingFunction already has a name() method.

    @cached_property
    def model(self):  # Loads the model (~1.1 GB) only at its first use.
        try:  # Read the local cache first, with no network access. This saves the update check (~7 s) on each run.
            return SentenceTransformer(self.model_name, local_files_only=True, model_kwargs=model_kwargs())
        except OSError:  # No local copy. Download the model from Hugging Face to ~/.cache/huggingface/.
            return SentenceTransformer(self.model_name, model_kwargs=model_kwargs())

    def __call__(self, input):  # Chroma calls this in add() for chunks. No prefix.
        return self.model.encode(list(input)).tolist()

    def embed_query(self, input):  # Chroma calls this in query(query_texts=...) for questions. Adds the prefix.
        return self.model.encode(list(input), prompt_name="query").tolist()
