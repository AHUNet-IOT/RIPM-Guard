"""Command-line interfaces for training, evaluation, audits and reports."""
from __future__ import annotations

import argparse

from .constants import ABLATIONS, ATTACKS, TASKS
from .data import audit_command
from .evaluation import eval_command
from .experiments import suite_command
from .metrics import report_command
from .training import train_command


def protocol_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--task", choices=TASKS, required=True)
    parser.add_argument("--attack-type", choices=ATTACKS, required=True)
    parser.add_argument("--judge-cache", default=None)
    parser.add_argument("--enable-ma-judge", action="store_true")
    parser.add_argument("--ma-judge-model", default="gpt-4o-mini")
    parser.add_argument("--ma-base-url", default=None)
    parser.add_argument("--ma-api-key", default=None)
    parser.add_argument("--ma-label-source", choices=("auto", "semantic", "dataset"), default="auto")


def judge_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--judge-cache", default=None)
    parser.add_argument("--enable-ma-judge", action="store_true")
    parser.add_argument("--ma-judge-model", default="gpt-4o-mini")
    parser.add_argument("--ma-base-url", default=None)
    parser.add_argument("--ma-api-key", default=None)
    parser.add_argument("--ma-label-source", choices=("auto", "semantic", "dataset"), default="auto")


def train_hyperparams(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--ablation", choices=ABLATIONS, default="none")
    parser.add_argument("--encoder-name", default="sentence-transformers/all-MiniLM-L6-v2")
    parser.add_argument("--encoder-device", default=None); parser.add_argument("--word-dim", type=int, default=256); parser.add_argument("--char-dim", type=int, default=128)
    parser.add_argument("--hidden-dim", type=int, default=192); parser.add_argument("--dropout", type=float, default=0.25)
    parser.add_argument("--valid-ratio", type=float, default=0.2); parser.add_argument("--epochs", type=int, default=120); parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--min-epochs", type=int, default=0); parser.add_argument("--ma-min-epochs", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=8); parser.add_argument("--lr", type=float, default=4e-4); parser.add_argument("--weight-decay", type=float, default=2e-4)
    parser.add_argument("--focal-gamma", type=float, default=1.2); parser.add_argument("--onset-weight", type=float, default=0.55); parser.add_argument("--recovery-weight", type=float, default=0.35)
    parser.add_argument("--calibration-weight", type=float, default=0.10); parser.add_argument("--exclusivity-weight", type=float, default=0.04); parser.add_argument("--sparsity-weight", type=float, default=0.01); parser.add_argument("--grad-clip", type=float, default=3.0)
    parser.add_argument("--ma-infected-weight-multiplier", type=float, default=1.55); parser.add_argument("--ma-onset-weight-multiplier", type=float, default=1.25)
    parser.add_argument("--consistency-weight", type=float, default=0.18); parser.add_argument("--view-dropout", type=float, default=0.10); parser.add_argument("--edge-dropout", type=float, default=0.08)
    parser.add_argument("--trust-threshold", type=float, default=None)
    parser.add_argument("--repair-beta", type=float, default=None)
    parser.add_argument("--log-every", type=int, default=5); parser.add_argument("--seed", type=int, default=42); parser.add_argument("--device", default=None)


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(description="RIPM-Guard training and detection")
    commands = root.add_subparsers(dest="command", required=True)
    train = commands.add_parser("train"); protocol_args(train)
    train.add_argument("--train-json", nargs="+", required=True); train.add_argument("--model-out", required=True)
    train.add_argument("--validation-out", help="Optionally export the exact held-out validation subset")
    train_hyperparams(train)
    train.set_defaults(func=train_command)
    evaluate = commands.add_parser("eval"); protocol_args(evaluate)
    evaluate.add_argument("--model", required=True); evaluate.add_argument("--eval-json", nargs="+", required=True)
    evaluate.add_argument("--out", default=None); evaluate.add_argument("--comparison-csv", default=None); evaluate.add_argument("--node-csv", default=None); evaluate.add_argument("--device", default=None); evaluate.add_argument("--ablation", choices=ABLATIONS, default=None)
    evaluate.add_argument("--prefix-replay", action="store_true",
                          help="Rebuild each prefix before recording that round's detection decisions")
    evaluate.set_defaults(func=eval_command)
    suite = commands.add_parser("suite"); judge_args(suite); train_hyperparams(suite)
    suite.add_argument("--data-root", required=True)
    suite.add_argument("--output-dir", required=True)
    suite.add_argument("--tasks", nargs="+", choices=TASKS, default=list(TASKS))
    suite.add_argument("--attack-types", nargs="+", choices=ATTACKS, default=list(ATTACKS))
    suite.add_argument("--eval-only", action="store_true")
    suite.add_argument("--write-node-csv", action="store_true")
    suite.set_defaults(func=suite_command)
    audit = commands.add_parser("audit"); protocol_args(audit)
    audit.add_argument("--json-paths", nargs="+", required=True)
    audit.add_argument("--out", default=None)
    audit.set_defaults(func=audit_command)
    report = commands.add_parser("report")
    report.add_argument("--inputs", nargs="+", required=True)
    report.add_argument("--out", default=None)
    report.set_defaults(func=report_command)
    return root


def main(argv: list[str] | None = None) -> None:
    args = parser().parse_args(argv)
    args.func(args)
