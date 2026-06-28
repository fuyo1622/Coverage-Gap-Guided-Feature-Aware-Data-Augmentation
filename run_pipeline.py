"""Top-level selector for feature generation and augmentation pipelines.

This small wrapper keeps the public entry point stable. Users choose `feature`
or `augmentation`, and every argument after that pipeline name is forwarded to
the selected internal runner.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Sequence


ROOT = Path(__file__).resolve().parent
PIPELINE_SCRIPTS = {
    "feature": ROOT / "gen_feature" / "run_feature_pipeline.py",
    "augmentation": ROOT / "aug_image" / "run_augmentation_pipeline.py",
}


def run_command(command: list[Any]) -> None:
    """Execute the selected pipeline with cache folders kept inside the project."""
    env = os.environ.copy()
    cache_root = ROOT / ".cache"
    cache_root.mkdir(exist_ok=True)
    env.setdefault("MPLCONFIGDIR", str(cache_root / "matplotlib"))
    env.setdefault("HF_HOME", str(cache_root / "huggingface"))
    print(" ".join(str(part) for part in command))
    subprocess.run([str(part) for part in command], check=True, env=env)


def build_root_parser() -> argparse.ArgumentParser:
    """Build help for the root-level selector only."""
    parser = argparse.ArgumentParser(
        usage="run_pipeline.py [--python-exe PYTHON_EXE] {feature,augmentation} ...",
        description="Choose which thesis pipeline to run and forward the remaining arguments.",
    )
    parser.add_argument(
        "--python-exe",
        default=sys.executable,
        help="Python executable used to run the selected pipeline.",
    )
    parser.add_argument(
        "pipeline",
        choices=sorted(PIPELINE_SCRIPTS),
        help="'feature' runs Chapter 4.1 gen_feature; 'augmentation' runs Chapter 4.2 aug_image.",
    )
    return parser


def parse_args(argv: Sequence[str] | None = None) -> tuple[SimpleNamespace, list[str]]:
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = build_root_parser()
    if not argv or argv[0] in {"-h", "--help"}:
        parser.print_help()
        raise SystemExit(0)

    python_exe = sys.executable
    if argv[:1] == ["--python-exe"]:
        # --python-exe is a root-level option, so it must appear before the
        # pipeline name. Pipeline-specific options are intentionally forwarded.
        if len(argv) < 3:
            parser.error("--python-exe requires a value and a pipeline name.")
        python_exe = argv[1]
        argv = argv[2:]

    pipeline = argv[0]
    if pipeline not in PIPELINE_SCRIPTS:
        parser.error(f"invalid choice: {pipeline!r} (choose from 'augmentation', 'feature')")

    # Everything after the pipeline name belongs to that pipeline, including --help.
    return SimpleNamespace(pipeline=pipeline, python_exe=python_exe), argv[1:]


def main() -> None:
    args, forwarded = parse_args()
    script = PIPELINE_SCRIPTS[args.pipeline]
    run_command([args.python_exe, script, *forwarded])


if __name__ == "__main__":
    main()
