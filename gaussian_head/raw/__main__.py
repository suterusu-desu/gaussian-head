"""Build from a raw video manifest in a new private output directory."""

import argparse
from pathlib import Path

from .pipeline import APPEARANCE_PASSES, run


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("config", type=Path)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--gnm-python", type=Path, help="Python with Google GNM Prediction and JAX installed")
    cli.add_argument("--start", help="Start at this stage in an existing run with matching source hashes")
    cli.add_argument("--through", help="Stop after this stage")
    cli.add_argument("--parent-pass", choices=("binding", "expression"),
                     help="Split the parent stage at stage1.pt. Use --start parent --through parent")
    cli.add_argument("--appearance-pass", choices=APPEARANCE_PASSES,
                     help="Run one checkpoint on a shared GPU. Use --start appearance --through appearance")
    args = cli.parse_args()
    run(args.config, args.out, gnm_python=args.gnm_python, start=args.start, through=args.through,
        parent_pass=args.parent_pass, appearance_pass=args.appearance_pass)


if __name__ == "__main__":
    main()
