# Tokenized Money as Safe Assets — Numerical Code

Code that generates the figures in the paper *Tokenized Money as Safe Assets* by Emre Ozdenoren, Kathy Yuan, and Shengxing Zhang.

## Scripts

- `collateral_multiplier.py` — generates `fig_collateral_multiplier.pdf`, the three-channel decomposition of the funding difference `F^T - F^N` between pooling tokenized money jointly with the risky asset versus pledging them separately (Section 5.4).
- `numerical_examples.py` — generates `fig_inflation.pdf` (Section 5: impact of monetary policy) and `fig_adverseselection.pdf` (Section 5: impact of adverse selection).

## Calibration

Both scripts use the same baseline calibration:

| Parameter | Value |
|-----------|-------|
| Dividend distributions | exponential, rates `l_H=1`, `l_L=10` |
| Low-type probability `λ` | 0.9 |
| Productivity `z` | 1.05 |
| Discount factor `β` | 0.9 |
| Inflation `μ` | 1.10 |
| Utility | CRRA, `u'(c) = c^{-σ}` with `σ = 0.5` |

`numerical_examples.py` sweeps `μ ∈ [1.001, 1.15]` for the inflation figure and `λ ∈ [0.60, 0.99]` for the adverse-selection figure, at three values of the pledgeability `α ∈ {0, 0.5, 1}`.

## Requirements

Python 3.9+ with:

```
numpy
scipy
matplotlib
```

Install with:

```bash
pip install -r requirements.txt
```

## Running

```bash
python collateral_multiplier.py
python numerical_examples.py
```

Each script writes its output as both `.pdf` and `.png` in the current directory.
