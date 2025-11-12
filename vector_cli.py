#!/usr/bin/env python3
"""CLI tool for storing and searching vectors using OpenAI embeddings."""
import click
import json
from pathlib import Path
from embeddings import get_embedding
from vector_store import VectorStore


@click.group()
def cli():
    """Vector Store CLI - Store and search text vectors using OpenAI."""
    pass


@cli.command()
@click.argument('text', type=str, required=False)
@click.option('--file', '-f', type=click.Path(exists=True, readable=True), help='Read texts from a file (one per line, or JSON array)')
def store(text: str, file: str):
    """Store text(s) by vectorizing and saving to the vector store.
    
    TEXT: The text to vectorize and store (optional if --file is used).
    
    Examples:
        ./vstore store "Single text"
        ./vstore store --file texts.txt
        ./vstore store --file texts.json
    """
    texts_to_store = []
    
    # Read from file if provided
    if file:
        file_path = Path(file)
        try:
            if file_path.suffix.lower() == '.json':
                # Try to parse as JSON array
                with open(file_path, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    if isinstance(data, list):
                        texts_to_store = [str(item) for item in data if item]
                    else:
                        click.echo("Error: JSON file must contain an array of strings.", err=True)
                        return
            else:
                # Read line by line
                with open(file_path, 'r', encoding='utf-8') as f:
                    texts_to_store = [line.strip() for line in f if line.strip()]
        except json.JSONDecodeError:
            click.echo("Error: Invalid JSON file. Use a text file (one per line) or valid JSON array.", err=True)
            return
        except Exception as e:
            click.echo(f"Error reading file: {str(e)}", err=True)
            return
        
        if not texts_to_store:
            click.echo("Error: No valid texts found in file.", err=True)
            return
    elif text:
        # Single text argument
        if not text.strip():
            click.echo("Error: Text cannot be empty.", err=True)
            return
        texts_to_store = [text]
    else:
        click.echo("Error: Either provide TEXT argument or use --file option.", err=True)
        return
    
    # Process all texts
    try:
        store = VectorStore()
        total = len(texts_to_store)
        successful = 0
        failed = 0
        
        click.echo(f"Processing {total} text(s)...")
        
        for i, text_item in enumerate(texts_to_store, 1):
            try:
                if i % 10 == 0 or i == 1:
                    click.echo(f"  [{i}/{total}] Vectorizing and storing...", nl=False)
                
                vector = get_embedding(text_item)
                vector_id = store.store_vector(text_item, vector)
                successful += 1
                
                if i % 10 == 0 or i == total:
                    click.echo(f"\r  [{i}/{total}] ✓ Stored {successful} text(s) successfully")
                
            except Exception as e:
                failed += 1
                click.echo(f"\n  Error processing text {i}: {str(e)}", err=True)
                continue
        
        click.echo(f"\n✓ Completed: {successful} stored, {failed} failed")
        
        if total == 1:
            click.echo(f"  Text: {texts_to_store[0][:100]}{'...' if len(texts_to_store[0]) > 100 else ''}")
            
    except ValueError as e:
        click.echo(f"Error: {str(e)}", err=True)
    except Exception as e:
        click.echo(f"Error: {str(e)}", err=True)


@cli.command()
@click.argument('text', type=str)
@click.option('--top-k', '-k', default=10, type=int, help='Number of results to return (default: 10)')
def search(text: str, top_k: int):
    """Search for similar vectors by vectorizing the query text.
    
    Returns the top N most similar stored vectors. Does not store the query.
    
    TEXT: The text to search for.
    """
    if not text or not text.strip():
        click.echo("Error: Text cannot be empty.", err=True)
        return
    
    if top_k < 1:
        click.echo("Error: --top-k must be at least 1.", err=True)
        return
    
    try:
        click.echo("Vectorizing query with OpenAI...")
        query_vector = get_embedding(text)
        
        click.echo("Searching local vector database...")
        store = VectorStore()
        results = store.search_vectors(query_vector, top_k=top_k)
        
        if not results:
            click.echo("No results found in the vector store.")
            return
        
        click.echo(f"\nFound {len(results)} similar vectors:\n")
        click.echo("=" * 80)
        
        for i, result in enumerate(results, 1):
            click.echo(f"\n{i}. Similarity: {1 - result['distance']:.4f} (distance: {result['distance']:.4f})")
            click.echo(f"   ID: {result['id']}")
            click.echo(f"   Text: {result['document']}")
            if result['metadata']:
                # Don't show text in metadata since we already show document
                metadata_display = {k: v for k, v in result['metadata'].items() if k != 'text'}
                if metadata_display:
                    click.echo(f"   Metadata: {metadata_display}")
        
        click.echo("\n" + "=" * 80)
    except ValueError as e:
        click.echo(f"Error: {str(e)}", err=True)
    except Exception as e:
        click.echo(f"Error: {str(e)}", err=True)


@cli.command()
@click.argument('vector_id', type=str)
def remove(vector_id: str):
    """Remove a vector from the store by its ID.
    
    VECTOR_ID: The ID of the vector to remove (shown in search results).
    
    Example:
        ./vstore remove "123e4567-e89b-12d3-a456-426614174000"
    """
    if not vector_id or not vector_id.strip():
        click.echo("Error: Vector ID cannot be empty.", err=True)
        return
    
    try:
        store = VectorStore()
        if store.delete_vector(vector_id):
            click.echo(f"✓ Successfully removed vector with ID: {vector_id}")
        else:
            click.echo(f"Error: Vector with ID '{vector_id}' not found.", err=True)
    except Exception as e:
        click.echo(f"Error: {str(e)}", err=True)


if __name__ == "__main__":
    cli()

