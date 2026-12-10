import numpy as np
import matplotlib.pyplot as plt

x0 = 0.0
xn = 1.0
u0 = np.array([3.0, 0.0])


def f(x, u):
    return np.array([u[1], 2 * u[0] + 4 * x**2 * np.exp(x**2)])


def exact(x):
    return np.exp(x**2) + np.exp(x * np.sqrt(2)) + np.exp(-x * np.sqrt(2))


def euler(x, h):
    u = [u0]
    for k in range(len(x) - 1):
        u.append(u[k] + h * f(x[k], u[k]))
    return np.array(u)


def runge_kutta(x, h):
    u = [u0]
    for k in range(len(x) - 1):
        k1 = h * f(x[k], u[k])
        k2 = h * f(x[k] + h / 2, u[k] + k1 / 2)
        k3 = h * f(x[k] + h / 2, u[k] + k2 / 2)
        k4 = h * f(x[k] + h, u[k] + k3)
        u.append(u[k] + (k1 + 2 * k2 + 2 * k3 + k4) / 6)
    return np.array(u)


def adams(x, h):
    u = list(runge_kutta(x[:4], h))
    fs = [f(x[k], u[k]) for k in range(4)]
    for k in range(3, len(x) - 1):
        u.append(
            u[k]
            + h / 24 * (55 * fs[k] - 59 * fs[k - 1] + 37 * fs[k - 2] - 9 * fs[k - 3])
        )
        fs.append(f(x[k + 1], u[k + 1]))
    return np.array(u)


def main():
    data = np.loadtxt("data_41.txt")
    h = data[0]
    digits = int(data[1])

    n = int(round((xn - x0) / h))
    if abs(n * h - (xn - x0)) > 1e-9 or n < 4:
        raise ValueError(
            "Шаг h должен укладываться в [x0, xn] целое число раз, не меньше 4 шагов"
        )
    x = np.linspace(x0, xn, n + 1)
    x2 = np.linspace(x0, xn, 2 * n + 1)
    y_exact = exact(x)

    methods = [
        ("Эйлер", 1, euler),
        ("Рунге-Кутта", 4, runge_kutta),
        ("Адамс", 4, adams),
    ]
    colors = ["tab:blue", "tab:orange", "tab:green"]

    print("Задача Коши: y'' - 2y - 4x^2 e^(x^2) = 0, y(0) = 3, y'(0) = 0, x in [0, 1]")
    print("Система: y' = z, z' = 2y + 4x^2 e^(x^2)")
    print("Точное решение: y = e^(x^2) + e^(x*sqrt(2)) + e^(-x*sqrt(2))")
    print("h =", h, " h/2 =", h / 2)

    results = []
    for name, p, method in methods:
        u1 = method(x, h)
        u2 = method(x2, h / 2)
        y1 = u1[:, 0]
        z1 = u1[:, 1]
        y2 = u2[:, 0]

        error1 = np.abs(y1 - y_exact)
        error2 = np.abs(y2[::2] - y_exact)
        rr = np.abs(y2[::2] - y1) / (2**p - 1)
        results.append((name, y1, y2, error1))

        print(f"\nМетод: {name} (порядок p = {p})")
        print("-" * 105)
        print(
            f"{'x':>5} {'y(h)':>10} {'z(h)':>10} "
            f"{'Точное':>10} {'y(h/2)':>10} "
            f"{'Погр. h':>12} {'Погр. h/2':>12} {'Оценка РР':>12}"
        )
        print("-" * 105)

        for k in range(n + 1):
            print(
                f"{x[k]:5.2f} "
                f"{y1[k]:10.{digits}f} "
                f"{z1[k]:10.{digits}f} "
                f"{y_exact[k]:10.{digits}f} "
                f"{y2[2*k]:10.{digits}f} "
                f"{error1[k]:12.6f} "
                f"{error2[k]:12.6f} "
                f"{rr[k]:12.6f}"
            )

        print("-" * 105)
        print(f"Наибольшая ошибка при h = {h}: {error1.max():.6f}")
        print(f"Наибольшая ошибка при h/2 = {h/2}: {error2.max():.6f}")
        print(f"Наибольшая оценка Рунге — Ромберга: {rr.max():.6f}")

    best = min(results, key=lambda r: r[3].max())
    print()
    print(f"\nНаиболее точный метод при шаге h = {h}: {best[0]}")

    xx = np.linspace(x0, xn, 200)
    plt.figure()
    plt.plot(xx, exact(xx), "r-", linewidth=2, label="Точное решение")
    for (name, y1, y2, error1), color in zip(results, colors):
        plt.scatter(x, y1, color=color, label=name + ", h = " + str(h))
        plt.plot(x2, y2, color=color, label=name + ", h = " + str(h / 2))
    plt.title("4.1. Решение задачи Коши для ОДУ 2 порядка")
    plt.xlabel("x")
    plt.ylabel("y")
    plt.grid(True)
    plt.legend()
    plt.savefig("4.1_solution.png")

    plt.figure()
    for (name, y1, y2, error1), color in zip(results, colors):
        plt.semilogy(x[1:], error1[1:], "o-", color=color, label=name)
    plt.title("4.1. Абсолютная погрешность, h = " + str(h))
    plt.xlabel("x")
    plt.ylabel("|y численное - y точное|")
    plt.grid(True)
    plt.legend()
    plt.savefig("4.1_error.png")


if __name__ == "__main__":
    main()
