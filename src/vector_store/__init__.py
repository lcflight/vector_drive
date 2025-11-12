"""Vector Store - A local file-based vector store with OpenAI embeddings support."""

from .store import VectorStore
from .embeddings import get_embedding

__all__ = ['VectorStore', 'get_embedding']
__version__ = '0.1.0'

