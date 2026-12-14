"""FastAPI app exposing TermDrawEnvironment over OpenEnv HTTP / WebSocket."""

from __future__ import annotations

import os

from openenv.core.env_server.http_server import create_app

try:
    from models import TermDrawAction, TermDrawObservation
except ImportError:
    from ..models import TermDrawAction, TermDrawObservation

from .termdraw_environment import TermDrawEnvironment

max_concurrent = int(os.getenv("MAX_CONCURRENT_ENVS", "16"))


def create_termdraw_environment() -> TermDrawEnvironment:
    return TermDrawEnvironment()


app = create_app(
    create_termdraw_environment,
    TermDrawAction,
    TermDrawObservation,
    env_name="termdraw_env",
    max_concurrent_envs=max_concurrent,
)


def main() -> None:
    import argparse

    import uvicorn

    parser = argparse.ArgumentParser(description="Serve TermDraw OpenEnv.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
