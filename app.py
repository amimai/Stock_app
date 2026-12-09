"""CLI launcher for Stock_app web application server.

Provides a minimal entrypoint delegating to stock_app.server.
"""

from __future__ import annotations

import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

from stock_app.server import main

if __name__ == "__main__":
    main()
