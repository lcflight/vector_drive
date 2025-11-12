# OpenAI Vector Store

A Python package and CLI tool for storing and searching text vectors using OpenAI's embedding API and a local file-based vector store.

## Project Structure

```
vector-test/
├── src/
│   └── vector_store/          # Main package
│       ├── __init__.py        # Package exports
│       ├── store.py           # VectorStore class
│       ├── embeddings.py      # OpenAI embedding functions
│       ├── cli.py             # CLI interface
│       └── cli_entry.py       # CLI entry point
├── vector_db/                 # Vector database storage
├── data_stored/               # Stored data files
├── vstore                     # CLI wrapper script
└── requirements.txt
```

## Features

- **Store**: Vectorize text using OpenAI embeddings and save to local vector database
- **Search**: Vectorize a query and find the top 10 most similar stored vectors (without storing the query)

## Setup

1. Create a virtual environment (recommended):
```bash
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Create a `.env` file in the project root:
```
OPENAI_API_KEY=your_openai_api_key_here
```

4. The `vstore` wrapper script is already executable. You can use it directly:
```bash
./vstore store "This is some text to store"
./vstore search "Find similar text"
```

**Optional**: Add to your PATH for global access:
```bash
# Add to ~/.bashrc or ~/.zshrc
export PATH="$PATH:/home/luke/Documents/Development/vector-test"
# Then you can use from anywhere:
vstore store "text"
vstore search "query"
```

## Usage

### Store a vector
```bash
./vstore store "This is some text to store"
```

### Store multiple vectors from a file
```bash
# From a text file (one text per line)
./vstore store --file texts.txt

# From a JSON file (array of strings)
./vstore store --file texts.json

# Example texts.txt:
# First text to store
# Second text to store
# Third text to store

# Example texts.json:
# ["First text", "Second text", "Third text"]
```

### Search for similar vectors
```bash
./vstore search "Find similar text"
# or with custom number of results
./vstore search "Find similar text" --top-k 5
# or using the short form
./vstore search "Find similar text" -k 20
```

### Remove a vector by ID
```bash
# Remove a vector using its ID (shown in search results)
./vstore remove "123e4567-e89b-12d3-a456-426614174000"
```

## Using as a Python Module

The package can be imported and used in other Python applications:

```python
from vector_store import VectorStore, get_embedding

# Initialize the vector store
store = VectorStore(persist_directory="./vector_db")

# Get an embedding
vector = get_embedding("Some text to vectorize")

# Store a vector
vector_id = store.store_vector("Some text to vectorize", vector, metadata={"source": "example"})

# Search for similar vectors
results = store.search_vectors(vector, top_k=5)

# Delete a vector
store.delete_vector(vector_id)
```

## How it works

1. **Vectorization**: Uses OpenAI's `text-embedding-3-small` model to convert text into 1536-dimensional vectors
2. **Storage**: Vectors are stored locally using a file-based system with numpy in the `./vector_db/` directory
3. **Search**: Uses cosine similarity to find the most similar vectors

## Requirements

- Python 3.8+
- OpenAI API key
- Internet connection (for OpenAI API calls)

## Notes

- The vector database is stored locally in `./vector_db/` directory
- Each vector is approximately 6KB (1536 dimensions × 4 bytes)
- The search operation does not store the query text, only the store operation saves vectors
- Uses numpy for efficient cosine similarity calculations

