#!/usr/bin/env python3
"""Command-line entry point: start the sttweb server."""

from __future__ import annotations

import argparse
import logging


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="sttweb",
        description="Speech-to-text web app powered by NVIDIA Parakeet TDT 0.6B v3",
    )
    parser.add_argument("--host", help="bind address (default: $STTWEB_HOST or 127.0.0.1)")
    parser.add_argument("--port", type=int, help="bind port (default: $STTWEB_PORT or 8000)")
    args = parser.parse_args(argv)

    from sttweb.config import Settings
    from sttweb.server import create_app

    settings = Settings.from_env()
    host = args.host or settings.host
    port = args.port or settings.port

    logging.basicConfig(
        level=getattr(logging, settings.log_level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    log = logging.getLogger("sttweb")

    if not settings.auth_enabled:
        log.warning(
            "STTWEB_PASSWORD is not set - the web app is UNPROTECTED. "
            "Set a password before exposing the server to the internet!"
        )

    import uvicorn

    log.info("Starting sttweb on http://%s:%d (model: %s)", host, port, settings.model_id)
    uvicorn.run(create_app(settings), host=host, port=port, log_level=settings.log_level)


if __name__ == "__main__":
    main()