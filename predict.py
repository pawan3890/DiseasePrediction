"""Ask for one patient's values in the terminal and predict the chance of disease.
Press Enter on any question to use the typical (median) value shown in brackets.

    python predict.py -d heart
"""
import argparse
import os
import sys

import joblib
import pandas as pd

from data import DATASETS

HINTS = {  # codes used by the heart dataset
    "sex": "1 = male, 0 = female",
    "chest": "chest pain type 1-4, 4 = no symptoms",
    "fasting_blood_sugar": "1 if above 120 mg/dl, else 0",
    "exercise_induced_angina": "1 = yes, 0 = no",
    "thal": "3 = normal, 6 = fixed defect, 7 = reversible defect",
}


def ask(feature, default):
    hint = f" ({HINTS[feature]})" if feature in HINTS else ""
    while True:
        raw = input(f"{feature}{hint} [{default:g}]: ").strip()
        if not raw:
            return default
        try:
            return float(raw)
        except ValueError:
            print("  please type a number, or press Enter for the default")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("-d", "--dataset", choices=DATASETS, required=True)
    args = parser.parse_args()

    path = f"models/{args.dataset}.joblib"
    if not os.path.exists(path):
        sys.exit(f"No trained model at {path}. Run: python train.py -d {args.dataset}")
    bundle = joblib.load(path)

    print(f"Model: {bundle['model_name']} trained on the {args.dataset} dataset\n")
    patient = {f: ask(f, bundle["defaults"][f]) for f in bundle["features"]}
    prob = bundle["model"].predict_proba(pd.DataFrame([patient]))[0, 1]

    verdict = "LIKELY to have the disease" if prob >= 0.5 else "UNLIKELY to have the disease"
    print(f"\nChance of {args.dataset.replace('_', ' ')}: {prob:.1%} -> {verdict}")
    print("(Student project, not medical advice.)")


if __name__ == "__main__":
    try:
        main()
    except (KeyboardInterrupt, EOFError):  # Ctrl-C / end of input while answering
        sys.exit("\nCancelled.")
