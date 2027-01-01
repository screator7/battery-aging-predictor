import argparse
from pathlib import Path
from statistics import linear_regression

import joblib
import numpy as np
import pandas as pd


MODEL_PATH = Path(__file__).resolve().parent / "models" / "rwth_cycle500_v1.joblib"


def predict_cycle500(readings, condition, bundle):
    columns = ["cycle", "discharge_capacity_ah"]
    if not set(columns).issubset(readings.columns):
        raise ValueError("CSV must contain cycle and discharge_capacity_ah columns.")

    condition_means = bundle["condition_means"]
    if condition not in condition_means.index:
        supported = ", ".join(condition_means.index)
        raise ValueError(f"Unknown condition. Supported conditions: {supported}")

    readings = readings[columns].apply(pd.to_numeric).sort_values("cycle")
    expected = list(range(1, bundle["input_cycles"] + 1))
    if readings["cycle"].tolist() != expected:
        raise ValueError("CSV must have exactly one reading for each cycle from 1 to 50.")

    capacity = readings["discharge_capacity_ah"].to_numpy()
    if not np.isfinite(capacity).all() or (capacity <= 0).any():
        raise ValueError("Discharge capacities must be finite and positive.")

    start, end = bundle["reference_cycles"]
    reference_ah = capacity[start - 1:end].mean()
    retention = 100 * capacity / reference_ah
    slope = linear_regression(expected, retention).slope

    features = bundle["features"]
    new_X = pd.DataFrame([[retention[-5:].mean(), slope]], columns=features)
    center = condition_means.loc[condition]
    baseline = float(center[bundle["target_column"]])
    adjusted = baseline + float(bundle["model"].predict(new_X - center[features])[0])

    return {
        "baseline_pct": baseline,
        "forecast_pct": adjusted,
        "forecast_ah": reference_ah * adjusted / 100,
    }


def main():
    parser = argparse.ArgumentParser(description="RWTH cycle-500 capacity benchmark")
    parser.add_argument("capacity_csv", type=Path)
    parser.add_argument("condition", help="Example: 25C_1C_rate")
    args = parser.parse_args()

    try:
        bundle = joblib.load(MODEL_PATH)
        readings = pd.read_csv(args.capacity_csv)
        result = predict_cycle500(readings, args.condition, bundle)
    except (OSError, ValueError) as error:
        parser.error(str(error))

    print(f"Condition: {args.condition}")
    print(f"Same-condition average: {result['baseline_pct']:.3f}%")
    print(f"Cycle-500 retention:   {result['forecast_pct']:.3f}%")
    print(f"Cycle-500 capacity:    {result['forecast_ah']:.4f} Ah")


if __name__ == "__main__":
    main()