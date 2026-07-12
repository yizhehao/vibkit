"""Enable `python -m vibkit.web` to start the web server."""

from __future__ import annotations

import os

from vibkit.web.app import create_app

if __name__ == "__main__":
    port = int(os.environ.get("VIBKIT_PORT", "5000"))
    debug = os.environ.get("VIBKIT_DEBUG", "0") == "1"
    app = create_app()
    print(f"VibKit Web Dashboard starting on http://0.0.0.0:{port} (debug={debug})")
    app.run(host="0.0.0.0", port=port, debug=debug)
