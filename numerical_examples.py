"""
Re-do the Numerical Examples figures (inflation and adverse selection)
using the same calibration as collateral_multiplier.py:
  exponential dividends with l_H=1, l_L=10
  lambda = 0.9 (baseline; varied in adverse-selection figure)
  z = 1.05, beta = 0.9
  mu = 1.10 baseline (varied in inflation figure)
  CRRA u'(c) = c^{-gamma}, gamma = 0.5

Plots 4 quantities (debt threshold delta, investment p, real balance Z_2,
asset price phi_a) for three regimes alpha in {0, 0.5, 1}.

We use the joint-portfolio formulation; alpha=0 reduces to the
no-tokenized (traditional fiat) regime.
"""

import numpy as np
from scipy.optimize import brentq
import matplotlib.pyplot as plt

# ---------- baseline parameters ----------
lH, lL    = 1.0, 10.0
LAM_BASE  = 0.9
Z         = 1.05
BETA      = 0.9
MU_BASE   = 1.10
GAMMA     = 0.5

ALPHA_LEVELS = [1.0, 0.5, 0.0]
# color + linestyle + marker for grayscale-robust legibility
STYLES       = [
    dict(color='tab:blue',   linestyle='-',  marker='o', markersize=6),
    dict(color='tab:green',  linestyle='--', marker='s', markersize=6),
    dict(color='tab:red',    linestyle='-.', marker='^', markersize=6),
]
LABELS       = [r'$\alpha=1$ (tokenized)', r'$\alpha=0.5$', r'$\alpha=0$ (no token)']


def G(delta, l):
    return (1.0 - np.exp(-l*delta)) / l


def make_solver(lam, mu):
    Es   = lam/lL + (1-lam)/lH
    hbar = (1.0 - BETA*Z) / (1.0 - BETA*(Z-1))

    def G_pool(d):
        return lam*G(d, lL) + (1-lam)*G(d, lH)

    def asset_price(h):
        lev = Z*(1-h) + h
        return BETA*lev/(1.0 - BETA*lev) * Es

    def delta_from_haircut(h, m_coll):
        phi_a = asset_price(h)
        target = (1-h)*Es - h*(phi_a + m_coll)
        if target <= 0: return 0.0
        if target >= G_pool(50.0): return 50.0
        return brentq(lambda d: G_pool(d) - target, 1e-10, 50.0)

    def pooling_residual(h, m_coll):
        d = delta_from_haircut(h, m_coll)
        phi_a = asset_price(h)
        return (phi_a + m_coll) \
               - ((1-Z*(1-lam))/(Z-1))*G(d, lH) \
               + (Z*lam/(Z-1))*G(d, lL)

    def Z1_T_given_h(h, alpha):
        lev = 1.0 + alpha*(Z-1)*(1-h)
        Z2 = ((BETA/mu)*lev)**(1.0/GAMMA)
        return Z2**(1-GAMMA)

    def solve(alpha):
        def resid(h):
            Z1 = Z1_T_given_h(h, alpha)
            return pooling_residual(h, alpha*Z1)
        lo, hi = 1e-7, hbar - 1e-7
        f_lo, f_hi = resid(lo), resid(hi)
        # in case the bracket fails, expand search
        if f_lo * f_hi > 0:
            grid = np.linspace(lo, hi, 200)
            vals = [resid(x) for x in grid]
            for k in range(len(vals)-1):
                if vals[k]*vals[k+1] < 0:
                    h = brentq(resid, grid[k], grid[k+1])
                    break
            else:
                # accept boundary
                h = lo if abs(f_lo) < abs(f_hi) else hi
        else:
            h = brentq(resid, lo, hi)
        Z1 = Z1_T_given_h(h, alpha)
        d  = delta_from_haircut(h, alpha*Z1)
        phi_a = asset_price(h)
        # investment p (per unit risky asset, = debt price)
        p = phi_a + alpha*Z1 + lam*G(d, lL) + (1-lam)*G(d, lH)
        # debt face value D = delta + phi_a + alpha*Z1
        D = d + phi_a + alpha*Z1
        # Z_2 (consumption)
        lev = 1.0 + alpha*(Z-1)*(1-h)
        Z2 = ((BETA/mu)*lev)**(1.0/GAMMA)
        return dict(h=h, delta=d, phi_a=phi_a, Z1=Z1, Z2=Z2, p=p, D=D)

    return solve


def sweep(param_name, param_grid):
    """For each alpha level and each value of the swept parameter,
    return arrays of all model quantities."""
    keys = ['h','delta','phi_a','Z1','Z2','p','D']
    out = {a: {k: np.zeros_like(param_grid, dtype=float) for k in keys}
           for a in ALPHA_LEVELS}
    for j, v in enumerate(param_grid):
        if param_name == 'mu':
            solve = make_solver(LAM_BASE, v)
        elif param_name == 'lam':
            solve = make_solver(v, MU_BASE)
        else:
            raise ValueError
        for a in ALPHA_LEVELS:
            r = solve(a)
            for k in r:
                out[a][k][j] = r[k]
    return out


def plot_panel(ax, x, results, key, ylabel, xlabel, title):
    mev = max(1, len(x)//7)
    for a, sty, lab in zip(ALPHA_LEVELS, STYLES, LABELS):
        ax.plot(x, results[a][key], lw=2.2, markevery=mev, label=lab, **sty)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(True, alpha=0.3)


def plot_panel_pct(ax, x, results, key, ylabel, xlabel, title, base_alpha=0.0):
    """Plot percent deviation of `key` from the regime at base_alpha."""
    base = results[base_alpha][key]
    mev = max(1, len(x)//7)
    for a, sty, lab in zip(ALPHA_LEVELS, STYLES, LABELS):
        ax.plot(x, (results[a][key]/base - 1.0)*100.0,
                lw=2.2, markevery=mev, label=lab, **sty)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(True, alpha=0.3)


def make_figure(x, results, xlabel, savename, phi_a_as_pct=False):
    """3x2 grid of: D, p, Z_2, phi_a, Z_1, h."""
    fig, axes = plt.subplots(3, 2, figsize=(11.0, 11.0))
    plot_panel(axes[0,0], x, results, 'D',     r'debt face value $D$',           xlabel, '(A) Debt face value')
    plot_panel(axes[0,1], x, results, 'p',     r'investment $p$  (output $=z\,p$)', xlabel, r'(B) Investment $p$ and output $z\,p$')
    plot_panel(axes[1,0], x, results, 'Z2',    r'consumption $Z_{2}$',           xlabel, '(C) Consumption')
    if phi_a_as_pct:
        plot_panel_pct(axes[1,1], x, results, 'phi_a',
                       r'asset price (\% above $\alpha=0$)',
                       xlabel, r'(D) Risky asset price (\% deviation from $\alpha=0$)')
    else:
        plot_panel(axes[1,1], x, results, 'phi_a', r'asset price $\phi_{1}^{a}$', xlabel, '(D) Risky asset price')
    plot_panel(axes[2,0], x, results, 'Z1',    r'real money balance $Z_{1}$',    xlabel, '(E) Real money balance')
    plot_panel(axes[2,1], x, results, 'h',     r'haircut $h$',                   xlabel, '(F) Haircut')
    axes[0,0].legend(loc='best', fontsize=9)
    plt.tight_layout()
    plt.savefig(savename + '.pdf', bbox_inches='tight')
    plt.savefig(savename + '.png', dpi=160, bbox_inches='tight')
    print(f'saved {savename}.{{pdf,png}}')


# ===================== Figure 1: Inflation =====================
mu_grid = np.linspace(1.001, 1.15, 50)
res_mu  = sweep('mu', mu_grid)
make_figure(mu_grid, res_mu, r'inflation $\mu$', 'fig_inflation')

# ===================== Figure 2: Adverse selection (lambda) =====================
lam_grid = np.linspace(0.60, 0.99, 50)
res_lam  = sweep('lam', lam_grid)
make_figure(lam_grid, res_lam, r'$\lambda$', 'fig_adverseselection',
            phi_a_as_pct=True)

# ---------- print a few sanity values ----------
print("\nInflation sweep (mu=1.00 vs 1.15) at alpha=1:")
for j in [0, len(mu_grid)-1]:
    s = res_mu[1.0]
    print(f"  mu={mu_grid[j]:.3f}  h={s['h'][j]:.4f}  d={s['delta'][j]:.4f}  p={s['p'][j]:.4f}  Z2={s['Z2'][j]:.4f}  phi_a={s['phi_a'][j]:.4f}")
print("\nLambda sweep (lam=0.60 vs 0.99) at alpha=1:")
for j in [0, len(lam_grid)-1]:
    s = res_lam[1.0]
    print(f"  lam={lam_grid[j]:.3f}  h={s['h'][j]:.4f}  d={s['delta'][j]:.4f}  p={s['p'][j]:.4f}  Z2={s['Z2'][j]:.4f}  phi_a={s['phi_a'][j]:.4f}")
