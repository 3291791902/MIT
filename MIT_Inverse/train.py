"""Command-line entry point for generic MIT inverse-model training."""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any


ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from MIT_Inverse.training import DEFAULT_DATA_PATH, DEFAULT_MODEL_CLASS, TrainingConfig, run_training  # noqa: E402


def _json_dict(value: str) -> dict[str, Any]:
    try:
        parsed = json.loads(value)
    except json.JSONDecodeError as exc:
        relaxed_value = re.sub(r"(?<=[{,])\s*([A-Za-z_][A-Za-z0-9_]*)\s*:", r'"\1":', value)
        try:
            parsed = json.loads(relaxed_value)
        except json.JSONDecodeError:
            raise argparse.ArgumentTypeError(
                f"model kwargs must be a JSON object, such as '{{\"hidden_width\":8}}': {exc}"
            ) from exc
    if not isinstance(parsed, dict):
        raise argparse.ArgumentTypeError("model kwargs JSON must decode to an object")
    return parsed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train an MIT inverse model from sensor-value vectors to conductivity grids."
    )
    parser.add_argument("--data-path", type=Path, default=DEFAULT_DATA_PATH)
    parser.add_argument("--test-ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=20260520)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--epochs", type=int, default=800)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1.0e-3)
    parser.add_argument("--weight-decay", type=float, default=1.0e-4)
    parser.add_argument("--model-class", default=DEFAULT_MODEL_CLASS)
    parser.add_argument("--model-kwargs", type=_json_dict, default={})
    parser.add_argument("--max-params", type=int, default=5_000_000)
    parser.add_argument("--vacuum-loss-weight", type=float, default=0.1)
    parser.add_argument("--print-every", type=int, default=50)
    parser.add_argument("--show-samples", type=int, default=5)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = TrainingConfig(
        data_path=args.data_path,
        test_ratio=args.test_ratio,
        seed=args.seed,
        device=args.device,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        model_class=args.model_class,
        model_kwargs=args.model_kwargs,
        max_params=args.max_params,
        vacuum_loss_weight=args.vacuum_loss_weight,
        print_every=args.print_every,
        show_samples=args.show_samples,
    )
    run_training(config)


if __name__ == "__main__":
    main()
