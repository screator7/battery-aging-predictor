# Sodium-ion Battery Aging

A reusable Python model that predicts discharge capacity at cycle 500 from
the first 50 cycles of a sodium-ion cell. The command-line tool loads a saved
model and returns predicted capacity in Ah and retention as a percentage of
the mean capacity over cycles 1–5.

## Install

```bash
python -m pip install -r requirements.txt
```

## Run a prediction

Provide a CSV with the columns `cycle` and `discharge_capacity_ah`, with
one row per cycle from 1 through 50.

```bash
python predict_rwth_cycle500.py path/to/first50.csv 25C_1C_rate
```

Supported conditions are `25C_1C_rate`, `25C_2C_rate`, `40C_1C_rate`, and
`40C_2C_rate`. All four use 100% depth of discharge. The raw RWTH archive
is only needed to reconstruct the training data.

## Validation

The model was trained on 11 commercial sodium-ion cells from the RWTH
dataset. On one held-out replicate, it predicted 100.008% capacity retention
at cycle 500, versus 99.897% measured. The absolute error was about
0.11 percentage points, compared with 0.23 for the same-condition average.

This result applies to one held-out cell from the same study. Performance
on other cell families, temperatures, or cycling protocols is unverified.

## Data source

[RWTH Aachen sodium-ion aging dataset](https://publications.rwth-aachen.de/record/987579)