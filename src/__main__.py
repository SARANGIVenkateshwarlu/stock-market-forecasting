#!/usr/bin/env python3
"""Main entry point for stock-forecast package."""

import sys
import os

# Add src to Python path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from stock_forecast.src.cli.main import main

if __name__ == "__main__":
    main()
