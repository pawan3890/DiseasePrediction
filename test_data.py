"""Self-check: each dataset has the published size and disease count, so labels are not flipped.

    python test_data.py
"""
from data import load

EXPECTED = {"heart": (270, 120), "diabetes": (768, 268), "breast_cancer": (569, 212)}

for name, (rows, sick) in EXPECTED.items():
    X, y = load(name)
    assert len(X) == rows and int(y.sum()) == sick, f"{name}: got {len(X)} rows, {int(y.sum())} sick"
    assert set(y.unique()) == {0, 1}
    print(f"ok  {name}: {rows} patients, {sick} with disease")
