#!/usr/bin/env python3
import numpy as np
import casadi as ca
import matplotlib.pyplot as plt


def eval_grid(f_fun, x1_range, x2_range, N=200):
    x1 = np.linspace(*x1_range, N)
    x2 = np.linspace(*x2_range, N)
    X1, X2 = np.meshgrid(x1, x2)
    Z = np.zeros_like(X1, dtype=float)

    # Evaluate f on grid
    for i in range(N):
        for j in range(N):
            Z[i, j] = float(f_fun([X1[i, j], X2[i, j]]))
    return X1, X2, Z


def plot_contour_with_constraint_and_path(f_fun, c_plot, xs,
                                          x1_range=(-4.0, 4.0),
                                          x2_range=(-3.0, 4.0),
                                          N=200):
    X1, X2, Z = eval_grid(f_fun, x1_range, x2_range, N=N)

    # Constraint curve: x2 = x1^2 + 2 x1  (from your c_plot)
    x1_line = np.linspace(-3.0, 1.0, N)
    y_line = np.array(c_plot(x1_line)).reshape((-1,))

    xs = np.asarray(xs)
    plt.figure()
    cs = plt.contour(X1, X2, Z, levels=25)
    plt.clabel(cs, inline=True, fontsize=8)

    plt.plot(x1_line, y_line, linewidth=2, label="constraint: c(x)=0")
    plt.plot(xs[:, 0], xs[:, 1], marker="o", linewidth=2, label="Newton iterates")

    plt.xlabel(r"$x_1$")
    plt.ylabel(r"$x_2$")
    plt.title("Cost contours + equality constraint + KKT-Newton trajectory")
    plt.grid(True)
    plt.axis("equal")
    plt.legend()
    plt.show()


def kkt_newton_equality(f_expr, c_expr, x_sym, x0,
                        lam0=0.0,
                        max_iter=30,
                        tol=1e-10,
                        reg=0.0,
                        verbose=True):
    """
    Newton method for equality constrained problem:
        minimize f(x)
        s.t. c(x) = 0  (scalar constraint here, but code supports (m,1) too)

    Uses KKT system:
        [ H   J ] [dx]   = -[ g ]
        [ J^T 0 ] [dl]     [ c ]
    where:
        L = f + lam^T c
        g = ∇_x L
        H = ∇^2_xx L
        J = ∇c  (n×m)
    """

    lam_sym = ca.SX.sym("lam", 1)  # for scalar constraint; could be m×1

    # Lagrangian
    L = f_expr + lam_sym * c_expr

    # CasADi functions
    f_fun = ca.Function("f", [x_sym], [f_expr])
    c_fun = ca.Function("c", [x_sym], [c_expr])

    g_fun = ca.Function("g", [x_sym, lam_sym], [ca.gradient(L, x_sym)])          # (n,1)
    H_fun = ca.Function("H", [x_sym, lam_sym], [ca.hessian(f_expr, x_sym)[0]])        # (n,n)
    J_fun = ca.Function("J", [x_sym], [ca.jacobian(c_expr, x_sym).T])            # (n,1) = ∇c

    x = np.array(ca.DM(x0)).astype(float).reshape((-1,))
    lam = float(lam0)

    xs = [x.copy()]
    lams = [lam]
    fs = [float(f_fun(x))]
    cs = [float(c_fun(x))]

    n = x.size

    for k in range(max_iter):
        fval = float(f_fun(x))
        cval = float(c_fun(x))

        g = np.array(g_fun(x, lam)).astype(float).reshape((n,))          # n
        H = np.array(H_fun(x, lam)).astype(float)                        # n×n
        J = np.array(J_fun(x)).astype(float).reshape((n, 1))             # n×1

        # Optional symmetric + regularization (useful if H is ill-conditioned)
        KKT = np.block([
            [H,          J],
            [J.T,  np.zeros((1, 1))]
        ])

        rhs = -np.concatenate([g, np.array([cval])], axis=0)  # size (n+1,)

        # Solve for [dx; dlam]
        try:
            sol = np.linalg.solve(KKT, rhs)
        except np.linalg.LinAlgError:
            # fallback least squares if singular
            sol, *_ = np.linalg.lstsq(KKT, rhs, rcond=None)

        dx = sol[:n]
        dlam = sol[n]

        # Simple full step (often fine for quadratic + smooth constraint)
        x = x + dx
        lam = lam + float(dlam)

        xs.append(x.copy())
        lams.append(lam)
        fs.append(float(f_fun(x)))
        cs.append(float(c_fun(x)))

        gnorm = float(np.linalg.norm(g, 2))

        if verbose:
            print(
                f"iter {k:02d} | f = {fval:.6e} | c = {cval:+.3e} | "
                f"||g|| = {gnorm:.3e} | x = [{x[0]:+.6f}, {x[1]:+.6f}] | lam = {lam:+.6f}"
            )

        # Stopping: small constraint + small step
        if abs(cval) < tol and np.linalg.norm(dx, 2) < tol:
            break

    return np.array(xs), np.array(lams), np.array(fs), np.array(cs)


def main():
    # Decision variable x ∈ R^2
    x = ca.SX.sym("x", 2)

    # Quadratic cost
    desface = ca.DM([1.0, 0.0])
    Q = ca.DM([[0.5, 0.0],
               [0.0, 1.0]])
    f = 0.5 * (x - desface).T @ Q @ (x - desface)
    f_fun = ca.Function("f", [x], [f])

    # Equality constraint c(x)=0
    # Your constraint: c(x) = x1^2 + 2 x1 - x2
    c = x[0]**2 + 2*x[0] - x[1]

    # Initial condition (does NOT satisfy constraint in general)
    x0 = ca.DM([-3.0, 2.0])
    lam0 = 0.0

    xs, lams, fs, cs = kkt_newton_equality(
        f_expr=f,
        c_expr=c,
        x_sym=x,
        x0=x0,
        lam0=lam0,
        max_iter=6,
        tol=1e-12,
        reg=1e-10,      # tiny regularization for numerical stability
        verbose=True
    )

    # Constraint curve plotting helper: x2 = x1^2 + 2 x1
    x1_sym = ca.SX.sym("x1", 1)
    c_plot = ca.Function("c_plot", [x1_sym], [x1_sym**2 + 2*x1_sym])

    plot_contour_with_constraint_and_path(
        f_fun=f_fun,
        c_plot=c_plot,
        xs=xs,
        x1_range=(-4.0, 4.0),
        x2_range=(-3.0, 4.0),
        N=200
    )


if __name__ == "__main__":
    main()
