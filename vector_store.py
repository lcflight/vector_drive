"""Vector store operations using local file-based storage with numpy."""
import json
import os
import uuid
from typing import List, Dict, Any
import numpy as np


class VectorStore:
    """Manages local vector storage using file-based storage with numpy for similarity search."""
    
    def __init__(self, persist_directory: str = "./vector_db"):
        """
        Initialize file-based vector store.
        
        Args:
            persist_directory: Directory to persist vector database
        """
        self.persist_directory = persist_directory
        self.data_file = os.path.join(persist_directory, "vectors.json")
        self.vectors_file = os.path.join(persist_directory, "vectors.npy")
        
        # Create directory if it doesn't exist
        os.makedirs(persist_directory, exist_ok=True)
        
        # Load existing data
        self.vectors = []
        self.metadata = []
        
        if os.path.exists(self.vectors_file) and os.path.exists(self.data_file):
            self.vectors = np.load(self.vectors_file)
            with open(self.data_file, 'r') as f:
                self.metadata = json.load(f)
    
    def _cosine_similarity(self, vec1: np.ndarray, vec2: np.ndarray) -> float:
        """Calculate cosine similarity between two vectors."""
        dot_product = np.dot(vec1, vec2)
        norm1 = np.linalg.norm(vec1)
        norm2 = np.linalg.norm(vec2)
        if norm1 == 0 or norm2 == 0:
            return 0.0
        return dot_product / (norm1 * norm2)
    
    def _cosine_distance(self, vec1: np.ndarray, vec2: np.ndarray) -> float:
        """Calculate cosine distance (1 - similarity) between two vectors."""
        return 1.0 - self._cosine_similarity(vec1, vec2)
    
    def store_vector(self, text: str, vector: List[float], metadata: Dict[str, Any] = None) -> str:
        """
        Store a vectorized text in the vector store.
        
        Args:
            text: Original text that was vectorized
            vector: Embedding vector
            metadata: Optional metadata to store with the vector
            
        Returns:
            ID of the stored vector
        """
        vector_id = str(uuid.uuid4())
        if metadata is None:
            metadata = {}
        
        # Add text to metadata for retrieval
        metadata["text"] = text
        metadata["id"] = vector_id
        
        # Convert vector to numpy array
        vector_array = np.array(vector, dtype=np.float32)
        
        # Add to in-memory storage
        if len(self.vectors) == 0:
            self.vectors = vector_array.reshape(1, -1)
        else:
            self.vectors = np.vstack([self.vectors, vector_array.reshape(1, -1)])
        
        self.metadata.append(metadata)
        
        # Persist to disk
        self._save()
        
        return vector_id
    
    def _save(self):
        """Save vectors and metadata to disk."""
        np.save(self.vectors_file, self.vectors)
        with open(self.data_file, 'w') as f:
            json.dump(self.metadata, f, indent=2)
    
    def search_vectors(self, query_vector: List[float], top_k: int = 10) -> List[Dict[str, Any]]:
        """
        Search for similar vectors in the store.
        
        Args:
            query_vector: Embedding vector to search for
            top_k: Number of top results to return
            
        Returns:
            List of dictionaries containing id, distance, metadata, and document
        """
        if len(self.vectors) == 0:
            return []
        
        query_array = np.array(query_vector, dtype=np.float32)
        
        # Calculate cosine distances
        distances = []
        for stored_vector in self.vectors:
            distance = self._cosine_distance(query_array, stored_vector)
            distances.append(distance)
        
        # Get top k indices
        distances = np.array(distances)
        top_indices = np.argsort(distances)[:top_k]
        
        # Format results
        formatted_results = []
        for idx in top_indices:
            meta = self.metadata[idx].copy()
            text = meta.pop("text", "")
            vector_id = meta.pop("id", "")
            
            formatted_results.append({
                "id": vector_id,
                "distance": float(distances[idx]),
                "metadata": meta,
                "document": text
            })
        
        return formatted_results
    
    def delete_vector(self, vector_id: str) -> bool:
        """
        Delete a vector from the store by its ID.
        
        Args:
            vector_id: ID of the vector to delete
            
        Returns:
            True if vector was found and deleted, False otherwise
        """
        if len(self.vectors) == 0:
            return False
        
        # Find the index of the vector with the given ID
        index_to_delete = None
        for i, meta in enumerate(self.metadata):
            if meta.get("id") == vector_id:
                index_to_delete = i
                break
        
        if index_to_delete is None:
            return False
        
        # Remove from both vectors and metadata
        self.vectors = np.delete(self.vectors, index_to_delete, axis=0)
        self.metadata.pop(index_to_delete)
        
        # Handle empty case
        if len(self.vectors) == 0:
            self.vectors = []
        
        # Persist to disk
        self._save()
        
        return True

