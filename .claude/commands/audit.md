This audit command does three things:

1. Runs pytest to find failing or broken tests
2. Checks for unused imports and dead code with flake8
3. Verifies GPU/CUDA compatibility with torch (if available)

Usage: `python -m pytest tests/ -v && python -m flake8 . --count --select=E9,F63,F7,F82`
