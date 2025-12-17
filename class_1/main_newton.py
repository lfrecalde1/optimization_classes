#!/usr/bin/env python3
import numpy as np
import casadi as ca
import matplotlib.pyplot as plt

def is_pos_def(H, jitter=0.0):
    H = 0.5 * (H + H.T)  # enforce symmetry
    n = H.shape[0]
    try:
        np.linalg.cholesky(H + jitter*np.eye(n))
        return True
    except np.linalg.LinAlgError:
        return False

def newton_method(f_expr, x_sym, x0, max_iter=60, verbose=True):
    # CasADi functions
    f_fun = ca.Function("f", [x_sym], [f_expr])
    g_fun = ca.Function("g", [x_sym], [ca.gradient(f_expr, x_sym)])
    H_fun = ca.Function("H", [x_sym], [ca.hessian(f_expr, x_sym)[0]])

    x = np.array(x0, dtype=float).reshape((-1,))
    n = x.size

    xs = [x.copy()]
    fs = [float(f_fun(x))]

    for k in range(max_iter):
        fk = float(f_fun(x))
        gk = np.array(g_fun(x)).astype(float).reshape((n,))
        Hk = np.array(H_fun(x)).astype(float)

        # Check for the regularization
        beta = 1.0
        while not(is_pos_def(Hk)):
             Hk = Hk + beta*np.eye(n)

        grad_norm = float(np.linalg.norm(gk, 2))

        if verbose:
            print(f"iter {k:02d} | x = {x} | f = {fk:.6e} | ||g|| = {grad_norm:.3e} | H = {float(Hk):.3e}")
        # Armijo
        alpha = 1.0
        c = 0.5
        b = 0.1
        pk = np.linalg.solve(Hk, -gk)

        while (f_fun(x + alpha*pk) > f_fun(x) + b*alpha*g_fun(x)*pk):
            alpha = alpha*c
        print(alpha)
        x = x + alpha*pk

        xs.append(x.copy())
        fs.append(float(f_fun(x)))

    return x, float(f_fun(x)), np.array(xs).reshape((-1, n)), np.array(fs)


def plot_behavior(f_fun, xs, fs):
    x_min = -2.0
    x_max =  2.0

    grid = np.linspace(x_min, x_max, 800)
    fgrid = np.array([float(f_fun([xi])) for xi in grid])

    # --- timeline colors (k = 0..K) ---
    K = xs.shape[0]  # number of stored points
    k_idx = np.arange(K)

    # 1) Function plot + iterates with timeline gradient
    plt.figure()
    plt.plot(grid, fgrid)

    # Scatter colored by iteration index
    sc = plt.scatter(xs[:, 0], fs, c=k_idx, marker="o")
    plt.colorbar(sc, label="iteration k")

    # Color the trajectory segments by time (k -> k+1)
    for k in range(K - 1):
        plt.plot(xs[k:k+2, 0], fs[k:k+2], c=sc.cmap(sc.norm(k)))

    plt.xlabel("x")
    plt.ylabel("f(x)")
    plt.title("Objective function with Newton iterates (timeline color)")
    plt.grid(True)

    # 2) Objective value vs iteration (optionally also color-coded)
    plt.figure()
    plt.plot(k_idx, fs, marker="o")
    plt.xlabel("iteration k")
    plt.ylabel("f(x_k)")
    plt.title("Objective value vs iteration")
    plt.grid(True)

    plt.show()


def main():
    # 1D example
    x = ca.SX.sym("x", 1)
    f = x[0]**4 + x[0]**3 - x[0]**2 - x[0]
    x0 = [0.0]

    # Rebuild f_fun here for plotting (or return it from newton_method)
    f_fun = ca.Function("f", [x], [f])

    x_opt, value, xs, fs = newton_method(f, x, x0, max_iter=10, verbose=True)

    print("\nInitial x0 =", x0)
    print("Final x_opt =", x_opt)
    print("Value at x_opt =", value)

    plot_behavior(f_fun, xs, fs)


if __name__ == "__main__":
    main()

