#!/usr/bin/env python3
"""Entry point script for vector_store CLI."""
import sys
import os

# Add parent directory to path so we can import vector_store
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from vector_store.cli import cli

if __name__ == "__main__":
    cli()

