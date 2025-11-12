"""OpenAI embeddings wrapper for vectorization."""
import os
from typing import List
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()


def get_embedding(text: str, model: str = "text-embedding-3-small") -> List[float]:
    """
    Get embedding vector for text using OpenAI API.
    
    Args:
        text: Text to vectorize
        model: OpenAI embedding model to use
        
    Returns:
        List of floats representing the embedding vector
        
    Raises:
        ValueError: If API key is not set
        Exception: If API call fails
    """
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise ValueError("OPENAI_API_KEY environment variable is not set. Please set it in .env file.")
    
    client = OpenAI(api_key=api_key)
    
    try:
        response = client.embeddings.create(
            model=model,
            input=text
        )
        return response.data[0].embedding
    except Exception as e:
        raise Exception(f"Failed to get embedding from OpenAI: {str(e)}")

