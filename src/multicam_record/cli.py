"""Unified command-line entry point (`multicam`)."""
import argparse
import sys

from . import __version__


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="multicam",
        description="Synchronized multi-camera acquisition recorder and session inspector.",
    )
    parser.add_argument(
        "-V",
        "--version",
        action="version",
        version=f"multicam-record {__version__}",
    )
    sub = parser.add_subparsers(dest="command", metavar="{recorder,inspector,analyze}")

    p_rec = sub.add_parser(
        "recorder",
        help="Launch the multi-camera Recorder GUI",
        description="Launch the MultiCam Recorder GUI.",
    )
    p_rec.add_argument("--rig", help="Path to rig profile TOML file")
    p_rec.add_argument("--debug", action="store_true", help="Enable verbose debug logging")

    p_ins = sub.add_parser(
        "inspector",
        help="Launch the Zarr session Inspector GUI",
        description="Launch the MultiCam Session Inspector GUI.",
    )
    p_ins.add_argument("session", nargs="?", help="Optional .zarr session directory to open")
    p_ins.add_argument("--debug", action="store_true", help="Enable verbose debug logging")

    p_ana = sub.add_parser(
        "analyze",
        help="Audit a .zarr session for multi-view 3D reconstruction consistency",
        description="Analyze multi-view sync precision, drops, and pacing uniformity of a .zarr session.",
    )
    p_ana.add_argument("session", help="Path to the recorded .zarr session directory")
    p_ana.add_argument(
        "-o",
        "--out-dir",
        help="Optional output directory (defaults to inside <session.zarr>/, overwriting analysis.json & analysis.png)",
    )

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "recorder":
        from .gui.recorder import run_recorder

        return run_recorder(rig_path=args.rig, debug=args.debug)

    if args.command == "inspector":
        from .gui.inspector import run_inspector

        return run_inspector(session=args.session, debug=args.debug)

    if args.command == "analyze":
        from .analyze import analyze_session

        _, text_summary, _, _ = analyze_session(args.session, out_dir=args.out_dir)
        print(text_summary)
        return 0

    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
