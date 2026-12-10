import numpy as np
import matplotlib.pyplot as plt

a = 1.0
b = 2.0
alpha, beta, ya = 0.0, 1.0, -1.0
delta, gamma, yb = 2.0, -4.0, 4.0


def exact(x):
    return 1 / x + 1


def p(x):
    return 0 * x


def q(x):
    return -2 / (x**2 * (x + 1))


def f(x):
    return 0 * x


def rhs(x, u):
    return np.array([u[1], f(x) - p(x) * u[1] - q(x) * u[0]])


def runge_kutta(x, u0, h):
    u = [u0]
    for k in range(len(x) - 1):
        k1 = h * rhs(x[k], u[k])
        k2 = h * rhs(x[k] + h / 2, u[k] + k1 / 2)
        k3 = h * rhs(x[k] + h / 2, u[k] + k2 / 2)
        k4 = h * rhs(x[k] + h, u[k] + k3)
        u.append(u[k] + (k1 + 2 * k2 + 2 * k3 + k4) / 6)
    return np.array(u)


def shot(x, h, eta):
    u = runge_kutta(x, np.array([eta, ya / beta]), h)
    phi = delta * u[-1, 0] + gamma * u[-1, 1] - yb
    return u[:, 0], phi


def shooting(x, h, eta0, eta1, eps):
    etas = [eta0, eta1]
    y0, phi0 = shot(x, h, eta0)
    y1, phi1 = shot(x, h, eta1)
    phis = [phi0, phi1]
    y = y1
    while abs(phis[-1]) > eps:
        if len(etas) > 50 or phis[-1] == phis[-2]:
            raise ValueError("Метод стрельбы не сошёлся")
        eta = etas[-1] - (etas[-1] - etas[-2]) / (phis[-1] - phis[-2]) * phis[-1]
        y, phi = shot(x, h, eta)
        etas.append(eta)
        phis.append(phi)
    return y, etas, phis


def finite_difference(x, h, order):
    n = len(x) - 1
    A = np.zeros((n + 1, n + 1))
    B = np.zeros(n + 1)

    if order == 1:
        A[0, 0] = alpha - beta / h
        A[0, 1] = beta / h
    else:
        A[0, 0] = alpha - 3 * beta / (2 * h)
        A[0, 1] = 4 * beta / (2 * h)
        A[0, 2] = -beta / (2 * h)
    B[0] = ya

    for k in range(1, n):
        A[k, k - 1] = 1 - p(x[k]) * h / 2
        A[k, k] = -2 + h**2 * q(x[k])
        A[k, k + 1] = 1 + p(x[k]) * h / 2
        B[k] = h**2 * f(x[k])

    if order == 1:
        A[n, n - 1] = -gamma / h
        A[n, n] = delta + gamma / h
    else:
        A[n, n - 2] = gamma / (2 * h)
        A[n, n - 1] = -4 * gamma / (2 * h)
        A[n, n] = delta + 3 * gamma / (2 * h)
    B[n] = yb

    return np.linalg.solve(A, B)


def print_table(name, order, x, y1, y2, y_exact, digits):
    error1 = np.abs(y1 - y_exact)
    error2 = np.abs(y2[::2] - y_exact)
    rr = np.abs(y2[::2] - y1) / (2**order - 1)

    print(f"\n{name} (порядок p = {order})")
    print(
        f"{'x':>6} {'y(h)':>12} {'Точное y':>12} "
        f"{'y(h/2)':>12} {'Погрешность h':>15} "
        f"{'Погрешность h/2':>17} {'Оценка РР':>12}"
    )

    for k in range(len(x)):
        print(
            f"{x[k]:6.2f} "
            f"{y1[k]:12.{digits}f} "
            f"{y_exact[k]:12.{digits}f} "
            f"{y2[2*k]:12.{digits}f} "
            f"{error1[k]:15.6f} "
            f"{error2[k]:17.6f} "
            f"{rr[k]:12.6f}"
        )

    print(f"\nМаксимальная погрешность при h:   {error1.max():.6f}")
    print(f"Максимальная погрешность при h/2: {error2.max():.6f}")
    print(f"Максимальная оценка Рунге — Ромберга: {rr.max():.6f}")

    return error1


def main():
    data = np.loadtxt("data_42.txt")
    h = data[0]
    digits = int(data[1])
    eps = data[2]
    eta0 = data[3]
    eta1 = data[4]
    order = int(data[5])
    if order not in (1, 2):
        raise ValueError("order должен быть равен 1 или 2")

    n = int(round((b - a) / h))
    if abs(n * h - (b - a)) > 1e-9 or n < 2:
        raise ValueError(
            "Шаг h должен укладываться в [a, b] целое число раз, не меньше 2 шагов"
        )
    x = np.linspace(a, b, n + 1)
    x2 = np.linspace(a, b, 2 * n + 1)
    y_exact = exact(x)

    print(
        "Краевая задача: x^2 (x+1) y'' - 2y = 0, x in [1, 2], y'(1) = -1, 2y(2) - 4y'(2) = 4"
    )
    print("Точное решение: y = 1/x + 1")
    print("h =", h, " h/2 =", h / 2)

    y_shoot1, etas1, phis1 = shooting(x, h, eta0, eta1, eps)
    y_shoot2, etas2, phis2 = shooting(x2, h / 2, eta0, eta1, eps)

    for step, etas, phis in [(h, etas1, phis1), (h / 2, etas2, phis2)]:
        print()
        print(
            "Метод стрельбы, шаг",
            step,
            ": eta = y(1), невязка Phi(eta) = 2y(2) - 4y'(2) - 4",
        )
        print("j   eta_j   Phi(eta_j)")
        for j in range(len(etas)):
            print(j, np.round(etas[j], digits), phis[j])

    y_diff1 = finite_difference(x, h, order)
    y_diff2 = finite_difference(x2, h / 2, order)

    error_shoot = print_table(
        "Метод стрельбы (Рунге-Кутта)", 4, x, y_shoot1, y_shoot2, y_exact, digits
    )
    error_diff = print_table(
        "Конечно-разностный метод", order, x, y_diff1, y_diff2, y_exact, digits
    )
    print()
    print(
        "В конечно-разностном методе граничные условия аппроксимированы с порядком",
        order,
    )

    xx = np.linspace(a, b, 200)
    plt.figure()
    plt.plot(xx, exact(xx), "r-", linewidth=2, label="Точное решение")
    plt.scatter(x, y_shoot1, color="tab:blue", label="Стрельба, h = " + str(h))
    plt.plot(x2, y_shoot2, color="tab:blue", label="Стрельба, h = " + str(h / 2))
    plt.scatter(x, y_diff1, color="tab:green", label="Конечные разности, h = " + str(h))
    plt.plot(
        x2, y_diff2, color="tab:green", label="Конечные разности, h = " + str(h / 2)
    )
    plt.title("4.2. Решение краевой задачи")
    plt.xlabel("x")
    plt.ylabel("y")
    plt.grid(True)
    plt.legend()
    plt.savefig("4.2_solution.png")

    plt.figure()
    plt.semilogy(x[1:], error_shoot[1:], "o-", label="Стрельба")
    plt.semilogy(x, error_diff, "s-", label="Конечные разности")
    plt.title("4.2. Абсолютная погрешность, h = " + str(h))
    plt.xlabel("x")
    plt.ylabel("|y численное - y точное|")
    plt.grid(True)
    plt.legend()
    plt.savefig("4.2_error.png")


if __name__ == "__main__":
    main()
