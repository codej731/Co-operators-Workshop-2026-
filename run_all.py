"""End-to-end pipeline runner.

Runs the three pipeline stages in sequence:

  1. classify_drivers  - engineer features from telematics, select the best
                          clustering model, assign driver_risk_tier to every
                          policy in LC_train.csv and LC_test.csv.
  2. fit_loss_cost     - fit the fixed Gamma-GLM with driver_risk_tier and
                          produce test-set predictions in
                          data/LC_test_predictions.csv.
  3. generate_report   - produce all 11 PNG figures in report/.

Usage
-----
    python run_all.py
"""

import numpy as np
import random


from classify_drivers import run_classification
from fit_loss_cost import run_model
from generate_report import main as run_report


def _banner(step: int, total: int, title: str) -> None:
    print("=" * 60)
    print(f"Step {step} / {total}  -  {title}")
    print("=" * 60)


def main():
    np.random.seed(0)
    np.random.default_rng(0)
    random.seed(0)

    _banner(1, 3, "Driver classification")
    run_classification()

    print()
    _banner(2, 3, "Loss cost GLM")
    run_model()

    print()
    _banner(3, 3, "Report generation")
    run_report()

    print()
    print("All done.")


if __name__ == "__main__":
    main()
