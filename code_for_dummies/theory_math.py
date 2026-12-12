"""Theory A. Differentiate the two-period monopoly problem symbolically."""

import sympy as sp


# =============================== #
# 1. Demand and terminal pricing  #
# =============================== #

def derive():
    p, p1, p2j, p20 = sp.symbols("p p_1 p_{2j} p_{20}", real=True)
    alpha = sp.symbols("alpha", negative=True)
    beta, gamma, h = sp.symbols("beta gamma h", real=True)
    cost, delta = sp.symbols("c delta", nonnegative=True)
    share = 1 / (1 + sp.exp(-(beta + alpha * p + gamma * h)))
    share_derivative = sp.diff(share, p)
    assert sp.simplify(share_derivative - alpha * share * (1 - share)) == 0

    terminal_profit = (p - cost) * share
    terminal_score = share * (1 + alpha * (1 - share) * (p - cost))
    assert sp.simplify(sp.diff(terminal_profit, p) - terminal_score) == 0

    # Keep stocks/history separate from utility symbols while differentiating.
    # Delta_R is the value of arriving in period two after a yogurt purchase
    # rather than after no yogurt. Terminal prices are fixed in this derivative.
    value_j, value_0 = sp.symbols("R_{2j} R_{20}", real=True)
    share1 = share.subs(p, p1)
    first_profit = delta * value_0 + share1 * (p1 - cost + delta * (value_j - value_0))
    first_score = share1 * (1 + alpha * (1 - share1) *
                            (p1 - cost + delta * (value_j - value_0)))
    assert sp.simplify(sp.diff(first_profit, p1) - first_score) == 0

    # Actual experienced utility keeps gamma on the outside alternative when
    # history is yogurt. This term cancels in choice odds but matters for welfare.
    probability2j = share.subs({p: p2j, h: -1})
    probability20 = share.subs({p: p20, h: 1})
    expected_price2 = share1 * p2j + (1 - share1) * p20
    utility_inside, utility_outside = sp.symbols("V_j V_0", real=True)
    surplus = sp.log(sp.exp(utility_inside) + sp.exp(utility_outside)) / (-alpha)

    # Finite type mixture under fixed beliefs. The continuation difference
    # can vary with type even though each terminal offer is common to the firm.
    weight = sp.symbols("w", real=True)
    gamma_a, gamma_b = sp.symbols("gamma_a gamma_b", real=True)
    delta_a, delta_b = sp.symbols("D_a D_b", real=True)
    mixture_score = (
        weight * first_score.subs({gamma: gamma_a, value_j: value_0 + delta_a})
        + (1 - weight) * first_score.subs({gamma: gamma_b, value_j: value_0 + delta_b})
    )

    # For an interior terminal optimum F(p,gamma)=0, implicit differentiation
    # gives p'(gamma)=-F_gamma/F_p. At a binding floor use the constrained solution.
    terminal_foc = terminal_score / share
    terminal_gamma_slope = -sp.diff(terminal_foc, gamma) / sp.diff(terminal_foc, p)
    price_ratio = p1 / p2j

    return {
        "Share": share, "Share derivative": share_derivative,
        "Terminal profit": terminal_profit, "Terminal price score": terminal_score,
        "Initial profit plus continuation": first_profit, "Initial price score": first_score,
        "Terminal purchase probability after yogurt": probability2j,
        "Terminal purchase probability after no yogurt": probability20,
        "Expected second-period price": expected_price2, "Expected consumer surplus": surplus,
        "Two-type initial price score under fixed beliefs": mixture_score,
        "Interior terminal price derivative with respect to gamma": terminal_gamma_slope,
        "Price ratio after period-one yogurt": price_ratio,
    }


def write_math(output):
    """Save formulas as readable text and a LaTeX fragment."""
    output.mkdir(parents=True)
    formulas = derive()
    text = [f"{label}: {expression}" for label, expression in formulas.items()]
    (output / "derivations.txt").write_text("\n".join(text) + "\n")
    latex = [r"\paragraph{" + label + r"}\[" + sp.latex(expression) + r"\]"
             for label, expression in formulas.items()]
    (output / "derivations.tex").write_text("\n".join(latex) + "\n")
    print("Verified symbolic price derivatives.", flush=True)
