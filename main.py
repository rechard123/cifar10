from __future__ import annotations

from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))


def print_usage() -> None:
    print(
        "Usage:\n"
        "  python main.py train [train args]\n"
        "  python main.py export [run dirs]\n\n"
        "Examples:\n"
        "  python main.py train --model simple-cnn --epochs 30\n"
        "  python main.py export runs/cifar10/simple-cnn\n"
    )


def main() -> None:
    if len(sys.argv) < 2 or sys.argv[1] in {"-h", "--help"}:
        print_usage()
        return

    command = sys.argv[1].lower()
    sys.argv = [f"{Path(sys.argv[0]).name} {command}", *sys.argv[2:]]

    if command in {"train", "fit"}:
        from cifar10.train import main as train_main

        train_main()
        return

    if command in {"export", "figures", "export-figures"}:
        from cifar10.export_figures import main as export_main

        export_main()
        return

    print(f"Unknown command: {command}")
    print_usage()
    raise SystemExit(2)


if __name__ == "__main__":
    main()

