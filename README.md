# Disease Prediction from Medical Data

This project predicts how likely it is that a patient has a disease, using structured medical data. It runs entirely in the terminal.

Three UCI datasets are used:

| Dataset | Patients | Features | With disease | Source |
|---|---|---|---|---|
| Heart disease (Statlog) | 270 | 13 (age, sex, chest pain, blood pressure, cholesterol…) | 120 | OpenML `heart-statlog` |
| Diabetes (Pima Indians) | 768 | 8 (glucose, BMI, insulin, age…) | 268 | OpenML `diabetes` |
| Breast cancer (Wisconsin) | 569 | 30 (cell nucleus measurements) | 212 malignant | bundled with scikit-learn |

Four classifiers are compared on each dataset: **Logistic Regression, SVM, Random Forest and XGBoost**. The one with the best ROC-AUC is saved.

## How it works
1. `data.py` loads each dataset so that label `1` always means *disease present*. In the diabetes data, a `0` for glucose, blood pressure, skin thickness, insulin or BMI means "not measured", so those zeros become missing values.
2. `train.py` splits off a stratified 20 % test set and runs each model as *median imputation → standard scaling → classifier*. It prints Accuracy, Precision, Recall, F1 and ROC-AUC for all four models, a full report and confusion matrix for the best one, and saves that model to `models/`.
3. `predict.py` asks for one patient's values in the terminal and prints the chance of disease. Pressing Enter on a question uses the typical (median) value.

## Results (test set, seed 42)

**Heart disease**: best model is Logistic Regression

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| **Logistic Regression** | 0.852 | 0.786 | 0.917 | 0.846 | **0.899** |
| SVM | 0.815 | 0.769 | 0.833 | 0.800 | 0.886 |
| Random Forest | 0.833 | 0.800 | 0.833 | 0.816 | 0.863 |
| XGBoost | 0.796 | 0.741 | 0.833 | 0.784 | 0.865 |

**Diabetes**: best model is XGBoost

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression | 0.708 | 0.600 | 0.500 | 0.545 | 0.813 |
| SVM | 0.740 | 0.652 | 0.556 | 0.600 | 0.796 |
| Random Forest | 0.740 | 0.659 | 0.537 | 0.592 | 0.816 |
| **XGBoost** | 0.760 | 0.673 | 0.611 | 0.641 | **0.821** |

**Breast cancer**: best model is Logistic Regression

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| **Logistic Regression** | 0.965 | 0.975 | 0.929 | 0.951 | **0.996** |
| SVM | 0.974 | 0.976 | 0.952 | 0.964 | 0.995 |
| Random Forest | 0.974 | 1.000 | 0.929 | 0.963 | 0.994 |
| XGBoost | 0.956 | 1.000 | 0.881 | 0.937 | 0.994 |

In medicine, **recall** (the share of sick patients who are caught) matters most, because a missed case costs more than a false alarm. On heart disease, the best model catches 22 of 24 sick patients. Diabetes is the hardest dataset: about 39 % of diabetic patients are still missed.

## Run it

Requires Python 3.10 or newer (built with 3.12).

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows  (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt

python train.py                 # train and compare models on all 3 datasets
python train.py -d diabetes     # or just one: heart | diabetes | breast_cancer
python predict.py -d heart      # enter a patient's values, get a prediction
python test_data.py             # self-check: dataset sizes and labels
```

The heart and diabetes data download from OpenML on first run and are cached in `data/`.

## Project structure
```
data.py         load and clean the datasets
train.py        train, compare and save models
predict.py      interactive prediction in the terminal
test_data.py    self-check for the data loader
```

> Student project for learning purposes. It is not medical advice.
