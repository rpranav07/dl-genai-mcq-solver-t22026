"""Command line interface: `smart-mcq <train|ensemble|submit|run|predict>`."""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from .config import load_config
from .pipeline import (
    format_submission,
    load_data,
    run_all,
    run_ensemble,
    train_models,
    write_submission,
)
from .utils import ensure_dir, get_logger, setup_logging

logger = get_logger(__name__)


def _common(p: argparse.ArgumentParser) -> None:
    p.add_argument("-c", "--config", default=None, help="Path to a YAML config.")
    p.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE",
                   help="Override a config value, e.g. --set bilstm.epochs=3 (repeatable).")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="smart-mcq", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("train", help="Train one or more models and save their predictions.")
    _common(p)
    p.add_argument("-m", "--models", nargs="+", help="Subset of: tfidf bilstm roberta.")

    p = sub.add_parser("ensemble", help="Fit ensemble weights from saved validation predictions.")
    _common(p)
    p.add_argument("-m", "--models", nargs="+")

    p = sub.add_parser("submit", help="Write the submission CSV from saved test predictions.")
    _common(p)

    p = sub.add_parser("run", help="Full pipeline: train -> ensemble -> submission -> report.")
    _common(p)
    p.add_argument("-m", "--models", nargs="+")

    p = sub.add_parser("predict", help="Score a CSV with the saved ensemble.")
    _common(p)
    p.add_argument("-i", "--input", required=True, help="CSV with id, prompt, A..E columns.")
    p.add_argument("-o", "--output", default="predictions.csv")
    return parser


def main(argv: list[str] | None = None) -> None:
    setup_logging()
    args = build_parser().parse_args(argv)
    cfg = load_config(args.config, args.overrides)
    names = getattr(args, "models", None) or list(cfg.models)

    if args.command == "train":
        train_models(cfg, names, load_data(cfg))
    elif args.command == "ensemble":
        run_ensemble(cfg, names, load_data(cfg))
    elif args.command == "submit":
        write_submission(cfg, names, load_data(cfg))
    elif args.command == "run":
        run_all(cfg, names)
    elif args.command == "predict":
        from .data.loader import prepare_text_columns
        from .inference import Predictor

        df = prepare_text_columns(pd.read_csv(args.input))
        predictor = Predictor.from_artifacts(cfg.artifacts_dir, cfg.device)
        out = format_submission(predictor.predict_proba(df), df, None)
        ensure_dir(Path(args.output).parent)
        out.to_csv(args.output, index=False)
        logger.info("Wrote %s (%d rows)", args.output, len(out))


if __name__ == "__main__":
    main()
