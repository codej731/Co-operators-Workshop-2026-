"""End-to-end pipeline runner.

Runs the two pipeline stages in sequence:

  1. train            - engineer features from telematics, assign
                        driver_risk_tier using the chosen production model
                        (SemiSupervised GMM→Ridge, k=6), fit the Gamma-GLM,
                        and produce test-set predictions in
                        data/LC_test_predictions.csv.
  2. generate_report  - produce all 16 PNG figures in report/.

For model selection / exploration, run src_model_selection/classify_drivers.py.
or classify_drivers.py directly.

Usage
-----
    python run_all.py
"""

import random

import numpy as np

from generate_report import main as run_report
from train import main as run_train


def _banner(step: int, total: int, title: str) -> None:
    print("=" * 60)
    print(f"Step {step} / {total}  -  {title}")
    print("=" * 60)


def main():
    np.random.seed(0)
    random.seed(0)

    _banner(1, 2, "Production training (SemiSupervised GMM→Ridge, k=6)")
    run_train()

    print()
    _banner(2, 2, "Report generation")
    run_report()

    print()
    print("All done.")


if __name__ == "__main__":
    main()
