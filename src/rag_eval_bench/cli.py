"""Command-line entrypoint for rag-eval-bench."""

from __future__ import annotations

import argparse
from collections.abc import Sequence


def build_parser() -> argparse.ArgumentParser:
    """Build the top-level CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="rag-eval-bench",
        description="Automated RAG Regression Testing, Hybrid Retrieval & Benchmarking Engine",
    )
    parser.add_argument(
        "--version",
        action="version",
        version="rag-eval-bench 0.1.0",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the rag-eval-bench CLI."""
    parser = build_parser()
    parser.parse_args(argv)
    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
