"""Run symbolic theory and numerical theory without any empirical inputs."""

import argparse
from pathlib import Path

from theory_math import write_math
from theory_simulation import simulate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="New directory for theory output.")
    parser.add_argument("--beta", type=float, default=2.)
    parser.add_argument("--alpha", type=float, default=-1.)
    parser.add_argument("--delta", type=float, default=1.)
    parser.add_argument("--gamma-mean", type=float, default=0.)
    parser.add_argument("--gamma-sd", type=float, default=1.25)
    args = parser.parse_args()
    args.output.mkdir(parents=True)

    # (A) Derive and verify the price derivatives.
    write_math(args.output / "math")

    # (B) Solve the model across types and information regimes.
    simulate(args.output / "simulation", args.beta, args.alpha, args.delta,
             args.gamma_mean, args.gamma_sd)


if __name__ == "__main__":
    main()
