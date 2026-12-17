"""Opt-in Hypothesis contracts: run explicitly with pytest tests/quality_hypothesis.py."""
from fractions import Fraction

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from src.analysis.matrix_domain import (
    _macro_acc_from_cm,
    _micro_acc_from_cm,
    _per_class_acc_from_cm,
)
from src.analysis.rotation_metrics import circular_delta, curve_metrics


@st.composite
def matrices(draw):
    n = draw(st.integers(2, 8))
    counts = draw(st.lists(st.integers(0, 10**6), min_size=n*n, max_size=n*n))
    if not any(counts):
        counts[0] = 1
    permutation = draw(st.permutations(tuple(range(n))))
    return np.array(counts,dtype=np.int64).reshape(n,n), list(permutation)


@given(matrices(), st.integers(1,1000))
@settings(max_examples=150, deadline=None)
def test_metrics_exact_oracle_and_invariance(case, scale):
    matrix, order = case
    total = sum(map(int,matrix.flat))
    micro = Fraction(sum(int(matrix[i,i]) for i in range(len(matrix))),total)
    recalls = [Fraction(int(row[i]),sum(map(int,row))) if row.any() else None for i,row in enumerate(matrix)]
    observed = [r for r in recalls if r is not None]
    macro = sum(observed,Fraction(0))/len(observed)
    for cm in (matrix, matrix*scale, matrix[np.ix_(order,order)]):
        assert _micro_acc_from_cm(cm) == pytest.approx(float(micro),rel=0,abs=1e-14)
        assert _macro_acc_from_cm(cm) == pytest.approx(float(macro),rel=0,abs=1e-14)
    expected = [float(r) if r is not None else np.nan for r in recalls]
    np.testing.assert_allclose(_per_class_acc_from_cm(matrix),expected,rtol=0,atol=1e-14,equal_nan=True)


@given(st.integers(-100000,100000),st.integers(-100000,100000),st.integers(-100000,100000),st.integers(-100,100))
@settings(max_examples=200,deadline=None)
def test_circular_geometry(a,b,c,k):
    d = circular_delta(a,b)
    assert 0 <= d <= 180
    assert d == circular_delta(b,a) == circular_delta(a+360*k,b)
    assert d <= circular_delta(a,c)+circular_delta(c,b)


@given(st.lists(st.integers(0,100),min_size=13,max_size=13))
@settings(max_examples=100,deadline=None)
def test_auc_trapezoid_oracle(values):
    x = list(range(0,181,15)); y = np.array(values)/100
    # exact trapezoid weights on 12 equal intervals
    expected = Fraction(values[0]+values[-1]+2*sum(values[1:-1]),2400)
    metrics = curve_metrics(x,y,15)
    # Existing public tuple starts with AUC; test AUC explicitly.
    assert metrics[0] == pytest.approx(float(expected),rel=0,abs=1e-14)
