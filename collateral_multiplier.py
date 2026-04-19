"""
Numerical illustration of the three-channel decomposition of
F^T - F^N from the Comparison subsection in 08_CBDC.tex.

Regime N: tokenized money pledged separately from the risky asset
          (no portfolio; delta and h identical to the traditional
          fiat-money case; money has leverage 1 + alpha*(z-1)).

Regime T: tokenized money pooled into the joint collateral
          portfolio with the risky asset (delta and h endogenously
          respond; money has leverage 1 + alpha*(z-1)*(1-h^T)).

Decomposition:

    F^T - F^N = a*(phi_a^T - phi_a^N)               (i)   asset-price feedback
              + a*[G_pool(delta^T) - G_pool(delta^N)] (ii)  pledgeable-dividend expansion
              + alpha*m*(phi_m^T - phi_m^N).         (iii) money-price adjustment

Normalization: a = m = 1, so phi_m * m = Z_1.
"""

import numpy as np
from scipy.optimize import brentq
import matplotlib.pyplot as plt

# ---------- parameters ----------
lH, lL = 1.0, 10.0
lam    = 0.9
z      = 1.05
beta   = 0.9
mu     = 1.10
gamma  = 0.5

Es   = lam/lL + (1-lam)/lH
hbar = (1.0 - beta*z) / (1.0 - beta*(z-1))   # max feasible haircut


def G(delta, l):
    return (1.0 - np.exp(-l*delta)) / l


def G_pool(delta):
    return lam*G(delta, lL) + (1-lam)*G(delta, lH)


def asset_price(h):
    lev = z*(1-h) + h
    return beta*lev/(1.0 - beta*lev) * Es


# ---------- given h and a "money collateral" m_coll, solve delta from binding haircut ----------
def delta_from_haircut(h, m_coll):
    """Binding haircut: h*(phi_a + m_coll) + G_pool(delta) = (1-h)*Es."""
    phi_a = asset_price(h)
    target = (1-h)*Es - h*(phi_a + m_coll)
    if target <= 0:
        return 0.0
    if target >= G_pool(50.0):
        return 50.0
    return brentq(lambda d: G_pool(d) - target, 1e-8, 50.0)


def pooling_residual(h, m_coll):
    """phi_a + m_coll - [(1-z(1-lam))/(z-1)]*G_H + [z*lam/(z-1)]*G_L."""
    delta = delta_from_haircut(h, m_coll)
    phi_a = asset_price(h)
    return (phi_a + m_coll) \
           - ((1-z*(1-lam))/(z-1))*G(delta, lH) \
           + (z*lam/(z-1))*G(delta, lL)


# ---------- Regime N: m_coll = 0 in the joint constraint ----------
def solve_regime_N():
    h = brentq(lambda h: pooling_residual(h, 0.0), 1e-6, hbar - 1e-6)
    delta = delta_from_haircut(h, 0.0)
    return h, delta, asset_price(h)


def Z1_N(alpha):
    lev = 1.0 + alpha*(z-1)
    Z2 = ((beta/mu)*lev)**(1.0/gamma)
    return Z2**(1-gamma)


# ---------- Regime T: jointly solve (h, Z_1) with delta pinned by haircut ----------
def Z1_T_given_h(h, alpha):
    lev = 1.0 + alpha*(z-1)*(1-h)
    Z2 = ((beta/mu)*lev)**(1.0/gamma)
    return Z2**(1-gamma)


def solve_regime_T(alpha):
    """Outer solve on h; inner uses Z_1(h, alpha) consistent with money FOC."""
    def resid(h):
        Z1 = Z1_T_given_h(h, alpha)
        return pooling_residual(h, alpha*Z1)
    # bracket
    lo, hi = 1e-6, hbar - 1e-6
    f_lo, f_hi = resid(lo), resid(hi)
    if f_lo * f_hi > 0:
        # try shrinking upper bound
        hi = max(lo*2, hi*0.5)
        f_hi = resid(hi)
    h = brentq(resid, lo, hi)
    Z1 = Z1_T_given_h(h, alpha)
    delta = delta_from_haircut(h, alpha*Z1)
    return h, delta, asset_price(h), Z1


# ---------- sweep ----------
hN, deltaN, phi_aN = solve_regime_N()
print(f"Regime N: h={hN:.4f}  delta={deltaN:.4f}  phi_a={phi_aN:.4f}  G_pool={G_pool(deltaN):.4f}")
print(f"hbar={hbar:.4f}")

alphas = np.linspace(0.02, 1.0, 60)
ch_i, ch_ii, ch_iii, total = [], [], [], []
hT_v, deltaT_v, phi_aT_v, Z1T_v, Z1N_v = [], [], [], [], []

for a in alphas:
    Z1n = Z1_N(a)
    h, d, phi_a, Z1 = solve_regime_T(a)
    ch_i.append(phi_a - phi_aN)
    ch_ii.append(G_pool(d) - G_pool(deltaN))
    ch_iii.append(a*(Z1 - Z1n))
    total.append(ch_i[-1] + ch_ii[-1] + ch_iii[-1])
    hT_v.append(h); deltaT_v.append(d); phi_aT_v.append(phi_a)
    Z1T_v.append(Z1); Z1N_v.append(Z1n)

ch_i  = np.array(ch_i);  ch_ii = np.array(ch_ii)
ch_iii= np.array(ch_iii); total = np.array(total)
hT_v  = np.array(hT_v);  deltaT_v = np.array(deltaT_v)
phi_aT_v = np.array(phi_aT_v)
Z1T_v = np.array(Z1T_v); Z1N_v = np.array(Z1N_v)

F_N_arr = phi_aN + G_pool(deltaN) + alphas*Z1N_v
pct = 100.0 / F_N_arr

print(f"alpha=1: ch_i={ch_i[-1]:+.5f}  ch_ii={ch_ii[-1]:+.5f}  ch_iii={ch_iii[-1]:+.5f}  total={total[-1]:+.5f}")
print(f"as %% of F^N: ch_i={ch_i[-1]*pct[-1]:+.3f}%%  ch_ii={ch_ii[-1]*pct[-1]:+.3f}%%  ch_iii={ch_iii[-1]*pct[-1]:+.3f}%%  total={total[-1]*pct[-1]:+.3f}%%")

# ---------- plot ----------
fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.0))

ax = axes[0, 0]
ax.plot(alphas, ch_i,   'b-',  lw=2.0, label=r'(i) asset-price feedback $\hat a(\phi_1^{a,T}-\phi_1^{a,N})$')
ax.plot(alphas, ch_ii,  'g--', lw=2.0, label=r'(ii) pledgeable-dividend $\hat a\,\Delta\mathbb{E}\min(\tilde s,\delta^{c})$')
ax.plot(alphas, ch_iii, 'r-.', lw=2.0, label=r'(iii) money-price $\alpha(Z_1^{T}-Z_1^{N})$')
ax.plot(alphas, total,  'k:',  lw=2.6, label=r'total $F^T-F^N$')
ax.axhline(0, color='gray', lw=0.5)
ax.set_xlabel(r'pledgeability $\alpha$')
ax.set_ylabel('contribution (level)')
ax.set_title(r'(A) Decomposition of $F^T-F^N$')
ax.legend(loc='upper left', fontsize=8.5, frameon=True)
ax.grid(True, alpha=0.3)

ax = axes[0, 1]
ax.plot(alphas, ch_i*pct,   'b-',  lw=2.0, label=r'(i)')
ax.plot(alphas, ch_ii*pct,  'g--', lw=2.0, label=r'(ii)')
ax.plot(alphas, ch_iii*pct, 'r-.', lw=2.0, label=r'(iii)')
ax.plot(alphas, total*pct,  'k:',  lw=2.6, label=r'total')
ax.axhline(0, color='gray', lw=0.5)
ax.set_xlabel(r'pledgeability $\alpha$')
ax.set_ylabel(r'contribution (% of $F^N$)')
ax.set_title(r'(B) Same decomposition, normalized by $F^N$')
ax.legend(loc='upper left', fontsize=9, frameon=True)
ax.grid(True, alpha=0.3)

ax = axes[1, 0]
ax2 = ax.twinx()
l1, = ax.plot(alphas, hT_v, 'b-', lw=2, label=r'$h^{*,T}$')
l2  = ax.axhline(hN, color='b', ls=':', lw=1.6, label=r'$h^{*,N}$')
l3, = ax2.plot(alphas, deltaT_v, 'r-', lw=2, label=r'$\delta^{c,T}$')
l4  = ax2.axhline(deltaN, color='r', ls=':', lw=1.6, label=r'$\delta^{c,N}$')
ax.set_xlabel(r'$\alpha$')
ax.set_ylabel(r'haircut $h$', color='b')
ax2.set_ylabel(r'pledgeable threshold $\delta^c$', color='r')
ax.tick_params(axis='y', labelcolor='b')
ax2.tick_params(axis='y', labelcolor='r')
ax.set_title(r'(C) Haircut and pledgeable threshold')
ax.legend([l1, l2, l3, l4], [ln.get_label() for ln in [l1, l2, l3, l4]], fontsize=9, loc='center right')
ax.grid(True, alpha=0.3)

ax = axes[1, 1]
ax.plot(alphas, Z1T_v, 'b-',  lw=2, label=r'$Z_1^{T}$ (portfolio)')
ax.plot(alphas, Z1N_v, 'r-.', lw=2, label=r'$Z_1^{N}$ (separate pledge)')
ax.set_xlabel(r'$\alpha$')
ax.set_ylabel(r'real money balance $Z_1$')
ax.set_title(r'(D) Money real balance')
ax.legend(fontsize=9)
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('fig_collateral_multiplier.pdf', bbox_inches='tight')
plt.savefig('fig_collateral_multiplier.png', dpi=160, bbox_inches='tight')
print("saved fig_collateral_multiplier.{pdf,png}")
