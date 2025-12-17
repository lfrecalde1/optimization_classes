#!/usr/bin/env python3
"""
Regularized Newton + Armijo backtracking (Nocedal & Wright style)

Adds:
- Iteration plots: f, ||g||, alpha, tau, -g^T p vs k
- Function plot:
    * 1D: y=f(x) + iterate points (x_k, f(x_k))
    * 2D: contour plot + iterate trajectory
"""

import numpy as np
import casadi as ca
import matplotlib.pyplot as plt


def regularized_newton_armijo(
    f_expr, x_sym, x0,
    max_iter=60,
    tol=1e-10,
    c=1e-4,          # Armijo parameter
    rho=0.5,         # backtracking contraction
    alpha0=1.0,      # initial step length
    tau_min=1e-10,   # minimum regularization
    beta=1e-6,       # small positive shift
    tau_scale=2.0,   # tau growth factor
    alpha_min=1e-16,
    verbose=True
):
    # CasADi functions
    f_fun = ca.Function("f", [x_sym], [f_expr])
    g_fun = ca.Function("g", [x_sym], [ca.gradient(f_expr, x_sym)])
    H_fun = ca.Function("H", [x_sym], [ca.hessian(f_expr, x_sym)[0]])

    x = np.array(x0, dtype=float).reshape((-1,))
    n = x.size
    I = np.eye(n)

    hist = {
        "k": [],
        "f": [],
        "grad_norm": [],
        "alpha": [],
        "tau": [],
        "gtp": [],
        "x": []
    }

    for k in range(max_iter):
        fk = float(f_fun(x))
        gk = np.array(g_fun(x)).astype(float).reshape((n,))
        grad_norm = float(np.linalg.norm(gk, 2))

        hist["k"].append(k)
        hist["f"].append(fk)
        hist["grad_norm"].append(grad_norm)
        hist["x"].append(x.copy())

        if verbose:
            print(f"[{k:02d}] f={fk:.6e} ||g||={grad_norm:.3e}")

        if grad_norm < tol:
            hist["alpha"].append(0.0)
            hist["tau"].append(0.0)
            hist["gtp"].append(0.0)
            break

        Hk = np.array(H_fun(x)).astype(float)

        # --- Increase tau until (Hk + tau I) is PD and yields a descent step ---
        diag_min = float(np.min(np.diag(Hk)))
        tau = 0.0 if diag_min > 0 else (-diag_min + beta)
        tau = max(tau, tau_min)

        while True:
            Bk = Hk + tau * I
            try:
                np.linalg.cholesky(Bk)            # PD check
                pk = np.linalg.solve(Bk, -gk)     # regularized Newton step
                gtp = float(gk @ pk)
                if gtp < 0.0:
                    break
            except np.linalg.LinAlgError:
                pass
            tau = max(tau_scale * tau, beta)

        # --- Armijo backtracking ---
        alpha = alpha0
        while True:
            x_trial = x + alpha * pk
            f_trial = float(f_fun(x_trial))
            if f_trial <= fk + c * alpha * gtp:
                break
            alpha *= rho
            if alpha < alpha_min:
                break

        hist["alpha"].append(alpha)
        hist["tau"].append(tau)
        hist["gtp"].append(gtp)

        if verbose:
            print(f"     tau={tau:.3e}, alpha={alpha:.3e}, g^T p={gtp:.3e}")

        x = x + alpha * pk

    return x, hist, f_fun


def plot_history(hist):
    k = np.array(hist["k"])
    fvals = np.array(hist["f"], dtype=float)
    gnorm = np.array(hist["grad_norm"], dtype=float)
    alpha = np.array(hist["alpha"], dtype=float)
    tau = np.array(hist["tau"], dtype=float)
    gtp = np.array(hist["gtp"], dtype=float)

    plt.figure()
    plt.semilogy(k, np.maximum(np.abs(fvals), 1e-30), marker="o")
    plt.xlabel("Iteration k")
    plt.ylabel("|f(x_k)| (log scale)")
    plt.title("Objective value vs iteration")
    plt.grid(True, which="both")

    plt.figure()
    plt.semilogy(k, np.maximum(gnorm, 1e-30), marker="o")
    plt.xlabel("Iteration k")
    plt.ylabel("||∇f(x_k)|| (log scale)")
    plt.title("Gradient norm vs iteration")
    plt.grid(True, which="both")

    plt.figure()
    plt.semilogy(k, np.maximum(alpha, 1e-30), marker="o")
    plt.xlabel("Iteration k")
    plt.ylabel("α_k (log scale)")
    plt.title("Armijo step length vs iteration")
    plt.grid(True, which="both")

    plt.figure()
    plt.semilogy(k, np.maximum(tau, 1e-30), marker="o")
    plt.xlabel("Iteration k")
    plt.ylabel("τ_k (log scale)")
    plt.title("Regularization τ vs iteration")
    plt.grid(True, which="both")

    plt.figure()
    plt.semilogy(k, np.maximum(-gtp, 1e-30), marker="o")
    plt.xlabel("Iteration k")
    plt.ylabel("-∇f^T p (log scale)")
    plt.title("Descent measure vs iteration")
    plt.grid(True, which="both")

    plt.show()


def plot_function_1d_with_iterates(f_fun, hist, xlim=(-4.0, 4.0), N=2000):
    xs = np.array(hist["x"]).reshape(-1)          # x_k
    fs = np.array(hist["f"], dtype=float).reshape(-1)  # f(x_k)

    xgrid = np.linspace(xlim[0], xlim[1], N)
    ygrid = np.array([float(f_fun([xi])) for xi in xgrid])

    plt.figure()
    plt.plot(xgrid, ygrid, linewidth=1.5)
    plt.plot(xs, fs, marker="o", linestyle="--")          # iterates on curve
    plt.scatter(xs[0], fs[0], marker="s", s=80)           # start
    plt.scatter(xs[-1], fs[-1], marker="*", s=140)        # end
    for k, (xi, fi) in enumerate(zip(xs, fs)):
        plt.annotate(str(k), (xi, fi), textcoords="offset points", xytext=(5, 5), fontsize=8)

    plt.xlabel("x")
    plt.ylabel("f(x)")
    plt.title("1D function with Newton iterates")
    plt.grid(True, which="both")
    plt.show()


def plot_function_contours_2d(f_fun, hist, xlim=(-2.0, 2.0), ylim=(-1.0, 3.0), N=400):
    xs = np.array(hist["x"])
    if xs.shape[1] != 2:
        raise ValueError("Contour plot only implemented for 2D problems (x in R^2).")

    x1 = np.linspace(xlim[0], xlim[1], N)
    x2 = np.linspace(ylim[0], ylim[1], N)
    X1, X2 = np.meshgrid(x1, x2)

    grid = np.vstack([X1.ravel(), X2.ravel()]).T
    Z = np.array([float(f_fun(p)) for p in grid]).reshape(X1.shape)

    Zpos = np.maximum(Z, 1e-16)
    levels = np.logspace(np.log10(np.percentile(Zpos, 5)),
                         np.log10(np.percentile(Zpos, 95)),
                         25)

    plt.figure()
    plt.contour(X1, X2, Zpos, levels=levels)
    plt.plot(xs[:, 0], xs[:, 1], marker="o")
    plt.scatter(xs[0, 0], xs[0, 1], marker="s", s=60)
    plt.scatter(xs[-1, 0], xs[-1, 1], marker="*", s=120)

    plt.xlabel("x1")
    plt.ylabel("x2")
    plt.title("2D function contours with Newton iterates")
    plt.grid(True, which="both")
    plt.show()


def plot_function_and_iterates(f_fun, hist, xlim=(-4.0, 4.0), ylim=(-4.0, 4.0), N=400):
    n = np.array(hist["x"]).shape[1]
    if n == 1:
        plot_function_1d_with_iterates(f_fun, hist, xlim=xlim, N=max(N, 800))
    elif n == 2:
        plot_function_contours_2d(f_fun, hist, xlim=xlim, ylim=ylim, N=N)
    else:
        raise ValueError("Function visualization implemented only for n=1 or n=2.")


def main():
    # Your 1D example
    x = ca.SX.sym("x", 1)
    f = x[0]**4 + x[0]**3 - x[0]**2 - x[0]

    x0 = [-0.2]
    x_star, hist, f_fun = regularized_newton_armijo(
        f_expr=f,
        x_sym=x,
        x0=x0,
        max_iter=60,
        tol=1e-10,
        verbose=True
    )

    print("\nInitial x0 =", x0)
    print("Solution x* =", x_star)

    # 1) Iteration metrics plots
    plot_history(hist)

    # 2) Function plot with iterates over it (1D) or contours (2D)
    plot_function_and_iterates(
        f_fun=f_fun,
        hist=hist,
        xlim=(-2.0, 1.5),
        ylim=(-2.0, 1.5),
        N=800
    )


if __name__ == "__main__":
    main()

