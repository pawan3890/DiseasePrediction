"""Load the three UCI medical datasets as (features, label) with label 1 = disease present."""
import numpy as np
from sklearn.datasets import fetch_openml, load_breast_cancer

DATA_DIR = "data"  # OpenML downloads are cached here (git-ignored)


def load(name):
    if name == "breast_cancer":
        X, y = load_breast_cancer(return_X_y=True, as_frame=True)
        return X, (y == 0).astype(int)  # sklearn uses 0 = malignant; flip so 1 = disease

    if name == "heart":
        X, y = fetch_openml("heart-statlog", version=1, return_X_y=True, as_frame=True, data_home=DATA_DIR)
        return X.astype(float), (y == "present").astype(int)

    if name == "diabetes":
        X, y = fetch_openml("diabetes", version=1, return_X_y=True, as_frame=True, data_home=DATA_DIR)
        X = X.astype(float)
        X.columns = ["pregnancies", "glucose", "blood_pressure", "skin_thickness",
                     "insulin", "bmi", "diabetes_pedigree", "age"]
        # In the Pima data a 0 in these columns means "not measured", not a real reading.
        missing_as_zero = ["glucose", "blood_pressure", "skin_thickness", "insulin", "bmi"]
        X[missing_as_zero] = X[missing_as_zero].replace(0, np.nan)
        return X, (y == "tested_positive").astype(int)

    raise ValueError(f"unknown dataset: {name}")


DATASETS = ["heart", "diabetes", "breast_cancer"]
