from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from orba.infrastructure.project_initialization import DefaultProjectInitializationError, prepare_project
from orba.infrastructure.project_database import (
    OutdatedProjectDatabaseError, ProjectDatabaseError,
)
from orba.infrastructure.project_migration import open_current_writable_engine
from orba.infrastructure.runtime_paths import RuntimePaths

from orba.application.register_image import RegisterImage, RegisterImageCommand
from orba.application.run_segmentation import (
    RunSegmentation, RunSegmentationCommand, SegmentationFailureReason,
)
from orba.application.segmentation_ports import (
    InvalidSegmentationConfigurationError, SamRoiMode, validate_sam_exemplar_box,
)

from orba.domain.segmentation import SegmentationJobStatus

from orba.infrastructure.database import (create_session_factory, session_scope,)
from orba.infrastructure.image_metadata import PillowImageMetadataReader
from orba.infrastructure.mask_postprocessing import MaskFilterSettings
from orba.infrastructure.mock_segmentation import MockSegmentationStrategy
from orba.infrastructure.sam_http_client import HttpSamGateway, SamGatewayError
from orba.infrastructure.sam_preprocessing import PillowSamInputPreprocessor
from orba.infrastructure.sam_strategy import SamSegmentationStrategy
from orba.infrastructure.sqlalchemy_repositories import (SqlAlchemyImageRepository, SqlAlchemySegmentationCandidateRepository, SqlAlchemySegmentationJobRepository,)
from orba.infrastructure.visualization import PillowSegmentationVisualizationWriter


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command != "init" and not hasattr(args, "handler"):
        parser.print_help()
        return 1
    
    if args.command == "sam":
        return args.handler(args)
    runtime = RuntimePaths.discover()
    # Check an explicit dangling symlink before resolving it into a missing target.
    if args.db_path and args.db_path.is_symlink() and not args.db_path.exists():
        print(f"The project path is a broken link: {args.db_path}", file=sys.stderr)
        return 1
    paths = runtime.project_paths(database_path=args.db_path, artifact_root=args.artifact_root)
    args.db_path, args.artifact_root = paths.database_path, paths.artifact_root
    try:
        if args.command == "init":
            backup = prepare_project(paths, runtime)
            if backup:
                print(f"Verified backup: {backup}")
            print(f"Initialized database: {paths.database_path}")
            print(f"Artifact root: {paths.artifact_root}")
            return 0
        try:
            engine = open_current_writable_engine(args.db_path, runtime)
        except OutdatedProjectDatabaseError:
            print(f'This project requires an update. Run dnao --db-path "{args.db_path}" init', file=sys.stderr)
            return 1
        try:
            args.session_factory = create_session_factory(engine)
            return args.handler(args)
        finally:
            engine.dispose()
    except (ProjectDatabaseError, DefaultProjectInitializationError, OSError) as error:
        print(str(error), file=sys.stderr)
        return 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="dnao", description="DNA origami analysis CLI")
    parser.add_argument("--db-path", type=Path, default=None)
    parser.add_argument("--artifact-root", type=Path, default=None)

    subparsers = parser.add_subparsers(dest="command")
    subparsers.add_parser("init", help="Create local storage and run database migrations")

    images_parser = subparsers.add_parser("images", help="Manage registered images")
    image_subparsers = images_parser.add_subparsers(dest="images_command")
    register_parser = image_subparsers.add_parser("register", help="Register one PNG/TIF image")
    register_parser.add_argument("path", type=Path)
    register_parser.set_defaults(handler=_handle_register_image)
    list_parser = image_subparsers.add_parser("list", help="List registered images")
    list_parser.set_defaults(handler=_handle_list_images)

    segment_parser = subparsers.add_parser("segment", help="Run and inspect segmentation jobs")
    segment_subparsers = segment_parser.add_subparsers(dest="segment_command")
    run_parser = segment_subparsers.add_parser("run", help="Run segmentation for an image")
    run_parser.add_argument("image_id")
    run_parser.add_argument("--strategy", choices=("mock", "sam"), default="mock")
    run_parser.add_argument("--sam-server-url", default="http://127.0.0.1:8008")
    run_parser.add_argument(
        "--sam-exemplar-box", nargs=4, type=float, metavar=("X0", "Y0", "X1", "Y1"),
        help="SAM3 exemplar box in source-image pixel-edge coordinates.",
    )
    run_parser.add_argument(
        "--sam-roi-mode", choices=tuple(mode.value for mode in SamRoiMode),
        default=SamRoiMode.AUTOMATIC.value,
        help="AFM scan region: automatic detection or explicit full image, including decorations",
    )
    run_parser.add_argument("--visualize", action="store_true")
    run_parser.add_argument("--min-confidence", type=float, default=0.0)
    run_parser.add_argument("--min-area-px", type=float, default=None, help="Set the minimum SAM mask area in source pixels squared (default: scan-based).")
    run_parser.add_argument("--max-area-px", type=float, default=None)
    run_parser.add_argument("--disable-nms", action="store_true")
    run_parser.add_argument("--nms-iou-threshold", type=float, default=0.3)
    run_parser.add_argument("--nms-mode", choices=("bbox",), default="bbox")
    run_parser.set_defaults(handler=_handle_segment_run)
    show_parser = segment_subparsers.add_parser("show", help="Show segmentation job details")
    show_parser.add_argument("job_id")
    show_parser.set_defaults(handler=_handle_segment_show)

    sam_parser = subparsers.add_parser("sam", help="Run and inspect the standalone SAM server")
    sam_subparsers = sam_parser.add_subparsers(dest="sam_command")
    health_parser = sam_subparsers.add_parser("health", help="Check SAM server health")
    health_parser.add_argument("--sam-server-url", default="http://127.0.0.1:8008")
    health_parser.set_defaults(handler=_handle_sam_health)
    serve_parser = sam_subparsers.add_parser("serve", help="Run the standalone SAM server")
    serve_parser.add_argument("--backend", choices=("sam2", "sam3"), default="sam2")
    serve_parser.add_argument("--sam-repo-path", type=Path, default=None)
    serve_parser.add_argument("--model-checkpoint", type=Path, default=None)
    serve_parser.add_argument("--model-config", default=None)
    serve_parser.add_argument("--device", default="cpu")
    serve_parser.add_argument("--apply-postprocessing", action="store_true")
    serve_parser.add_argument("--host", default="127.0.0.1")
    serve_parser.add_argument("--port", type=int, default=8008)
    serve_parser.set_defaults(handler=_handle_sam_serve)

    return parser


def _handle_register_image(args: argparse.Namespace) -> int:
    with session_scope(args.session_factory) as session:
        image_repository = SqlAlchemyImageRepository(session)
        handler = RegisterImage(image_repository, PillowImageMetadataReader())
        image = handler.handle(RegisterImageCommand(image_path=args.path))

    print(f"Registered image: {image.image_id}")
    print(f"Name: {image.display_name}")
    print(f"Dimensions: {image.width_px}x{image.height_px}")
    print(f"SHA-256: {image.content_sha256[:12]}")

    return 0


def _handle_list_images(args: argparse.Namespace) -> int:
    with session_scope(args.session_factory) as session:
        images = SqlAlchemyImageRepository(session).list()

    if not images:
        print("No registered images.")
        return 0
    
    for image in images:
        print(f"{image.image_id}  {image.display_name}  {image.width_px}x{image.height_px}  {image.image_format}")

    return 0


def _handle_segment_run(args: argparse.Namespace) -> int:
    if args.sam_exemplar_box is not None:
        if args.strategy != "sam":
            print("--sam-exemplar-box requires --strategy sam.")
            return 1
        try:
            args.sam_exemplar_box = validate_sam_exemplar_box(args.sam_exemplar_box)
        except InvalidSegmentationConfigurationError as error:
            print(str(error), file=sys.stderr)
            return 1
        logging.basicConfig(level=logging.INFO)
    with session_scope(args.session_factory) as session:
        image_repository = SqlAlchemyImageRepository(session)
        job_repository = SqlAlchemySegmentationJobRepository(session)
        candidate_repository = SqlAlchemySegmentationCandidateRepository(session)

        strategy = _build_segmentation_strategy(args)
        handler = RunSegmentation(image_repository, job_repository, candidate_repository, strategy, PillowSegmentationVisualizationWriter(), args.artifact_root,)

        result = handler.handle(RunSegmentationCommand(image_id=args.image_id, write_visualization=args.visualize,))

    print(f"Segmentation job: {result.job.job_id}")
    print(f"Status: {result.job.status.value}")
    print(f"Strategy: {result.job.strategy_name}")
    print(f"Candidates: {len(result.candidates)}")

    if result.visualization_path:
        print(f"Visualization: {result.visualization_path}")

    if result.job.status is SegmentationJobStatus.FAILED:
        print(f"Error: {result.job.error_message}")
        if result.failure_reason is SegmentationFailureReason.ROI_DETECTION_FAILED:
            print(
                "Hint: if the entire image contains the AFM scan, retry with "
                "--sam-roi-mode full_image."
            )
        return 1
    
    return 0


def _handle_segment_show(args: argparse.Namespace) -> int:
    with session_scope(args.session_factory) as session:
        job_repository = SqlAlchemySegmentationJobRepository(session)
        candidate_repository = SqlAlchemySegmentationCandidateRepository(session)
        job = job_repository.get(args.job_id)

        if job is None:
            print(f"Segmentation job not found: {args.job_id}")
            return 1
        
        candidates = candidate_repository.list_for_job(job.job_id)

    print(f"Job: {job.job_id}")
    print(f"Image: {job.image_id}")
    print(f"Strategy: {job.strategy_name}")
    print(f"Status: {job.status.value}")

    if job.error_message:
        print(f"Error: {job.error_message}")

    if job.visualization_path:
        print(f"Visualization: {job.visualization_path}")

    print(f"Candidates: {len(candidates)}")
    
    for candidate in candidates:
        print(f"{candidate.candidate_id}  confidence={candidate.confidence:.2f}  " f"area={candidate.area_px:.1f}  points={len(candidate.contour_points)}")
        
    return 0


def _handle_sam_health(args: argparse.Namespace) -> int:
    try:
        health = HttpSamGateway(args.sam_server_url, timeout_seconds=5.0).health()
    except SamGatewayError as error:
        print(f"SAM server health check failed: {error}")
        return 1

    print(f"Reachable: {health.reachable}")
    print(f"Compatible: {health.compatible}")
    print(f"Model loaded: {health.model_loaded}")
    print(f"Usable: {health.usable}")

    if health.model_name:
        print(f"Model: {health.model_name}")
    if health.backend:
        print(f"Backend: {health.backend}")

    print(f"Detail: {health.detail}")
    return 0 if health.usable else 1


def _handle_sam_serve(args: argparse.Namespace) -> int:
    from orba.infrastructure.sam_server.cli import main as sam_server_main

    server_args = ["--backend", args.backend, "--device", args.device, "--host", args.host, "--port", str(args.port),]

    if args.model_checkpoint is not None:
        server_args.extend(["--model-checkpoint", str(args.model_checkpoint)])

    if args.sam_repo_path is not None:
        server_args.extend(["--sam-repo-path", str(args.sam_repo_path)])

    if args.model_config is not None:
        server_args.extend(["--model-config", str(args.model_config)])

    if args.apply_postprocessing:
        server_args.append("--apply-postprocessing")

    try:
        return sam_server_main(server_args)
    except RuntimeError as error:
        print(f"Could not start SAM server: {error}")
        return 1


def _build_segmentation_strategy(args: argparse.Namespace):
    if args.strategy == "mock":
        return MockSegmentationStrategy()

    filter_settings = MaskFilterSettings(min_confidence=args.min_confidence, min_area_px=args.min_area_px, max_area_px=args.max_area_px, nms_enabled=not args.disable_nms, nms_iou_threshold=args.nms_iou_threshold, nms_mode=args.nms_mode,)
    return SamSegmentationStrategy(
        preprocessor=PillowSamInputPreprocessor(
            roi_mode=SamRoiMode(args.sam_roi_mode), verify_source=args.sam_exemplar_box is not None,
        ),
        gateway=HttpSamGateway(args.sam_server_url),
        filter_settings=filter_settings,
        exemplar_box=args.sam_exemplar_box,
    )



if __name__ == "__main__":
    raise SystemExit(main())
