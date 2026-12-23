from __future__ import annotations

import argparse
import logging
from multiprocessing import freeze_support
from pathlib import Path

from orba.infrastructure.runtime_paths import RuntimePaths
from orba.infrastructure.sam_server.app import create_app
from orba.infrastructure.sam_server.backends import UnavailableSamBackend, build_backend
from orba.infrastructure.sam_server.configuration import (
    SamResourceDefaults, discover_packaged_server_defaults, resolve_server_resources,
)


logger = logging.getLogger(__name__)


def main(argv: list[str] | None = None, *, resource_defaults: SamResourceDefaults | None = None) -> int:
    parser = argparse.ArgumentParser(prog="dnao-sam-server", description="Standalone SAM segmentation server")
    parser.add_argument("--backend", choices=("sam2", "sam3"), default="sam2")
    parser.add_argument("--sam-repo-path", type=Path, default=None)
    parser.add_argument("--model-checkpoint", type=Path, default=None)
    parser.add_argument("--model-config", default=None)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--apply-postprocessing", action="store_true")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8008)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    try:
        import uvicorn
    except ImportError as error:
        raise RuntimeError("uvicorn is required to run the SAM server") from error

    if args.backend == "sam3":
        if args.sam_repo_path is not None or args.model_config is not None or args.apply_postprocessing:
            parser.error("--sam-repo-path, --model-config and --apply-postprocessing apply to SAM2.")
        checkpoint = args.model_checkpoint
        backend = build_backend(
            backend="sam3", checkpoint_path=checkpoint.expanduser().resolve() if checkpoint else None,
            device=args.device,
        )
        uvicorn.run(create_app(backend), host=args.host, port=args.port)
        return 0

    try:
        defaults = resource_defaults
        if defaults is None:
            defaults = discover_packaged_server_defaults(
                RuntimePaths.discover(),
                checkpoint_overridden=args.model_checkpoint is not None,
                config_overridden=args.model_config is not None,
            )
        resources = resolve_server_resources(
            sam_repo_path=args.sam_repo_path, checkpoint_path=args.model_checkpoint,
            model_config=args.model_config, defaults=defaults,
        )
    except (OSError, ValueError) as error:
        logger.exception("Could not resolve SAM server resources")
        backend = UnavailableSamBackend(f"Could not resolve SAM server resources: {error}")
    else:
        backend = build_backend(
            backend=args.backend, checkpoint_path=resources.checkpoint_path,
            device=args.device, sam_repo_path=resources.sam_repo_path,
            model_config=resources.model_config, apply_postprocessing=args.apply_postprocessing,
        )
    app = create_app(backend)
    uvicorn.run(app, host=args.host, port=args.port)
    return 0


if __name__ == "__main__":
    freeze_support()
    raise SystemExit(main())
