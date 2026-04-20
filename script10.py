import random
from typing import List, Tuple

Matrix = List[List[float]]
Vector = List[float]


def write_matrix_to_file(filename: str, A: Matrix) -> None:
    with open(filename, "w", encoding="utf-8") as f:
        for row in A:
            f.write(" ".join(f"{value:.15g}" for value in row) + "\n")


def write_vector_to_file(filename: str, b: Vector) -> None:
    with open(filename, "w", encoding="utf-8") as f:
        for value in b:
            f.write(f"{value:.15g}\n")


def read_matrix_from_file(filename: str) -> Matrix:
    A: Matrix = []
    with open(filename, "r", encoding="utf-8") as f:
        for line in f:
            stripped = line.strip()
            if stripped:
                A.append([float(x) for x in stripped.split()])
    return A


def read_vector_from_file(filename: str) -> Vector:
    b: Vector = []
    with open(filename, "r", encoding="utf-8") as f:
        for line in f:
            stripped = line.strip()
            if stripped:
                b.append(float(stripped))
    return b


def generate_matrix(n: int, seed: int = 42) -> Matrix:
    """
    Генерує випадкову матрицю.
    Щоб LU-розклад стабільно існував без перестановок рядків,
    робимо матрицю з діагональним переважанням.
    """
    random.seed(seed)
    A: Matrix = []
    for i in range(n):
        row = [random.uniform(-5.0, 5.0) for _ in range(n)]
        row[i] += 20.0 + i * 0.01
        A.append(row)
    return A


def multiply_matrix_vector(A: Matrix, x: Vector) -> Vector:
    n = len(A)
    result = [0.0] * n
    for i in range(n):
        s = 0.0
        for j in range(len(x)):
            s += A[i][j] * x[j]
        result[i] = s
    return result


def vector_subtract(a: Vector, b: Vector) -> Vector:
    return [ai - bi for ai, bi in zip(a, b)]


def vector_add(a: Vector, b: Vector) -> Vector:
    return [ai + bi for ai, bi in zip(a, b)]


def vector_norm(v: Vector) -> float:
    """Норма максимуму."""
    return max(abs(x) for x in v)


def lu_decomposition(A: Matrix) -> Tuple[Matrix, Matrix]:
    """
    LU-розклад у формі A = L * U,
    де L — нижня трикутна,
    U — верхня трикутна з одиницями на головній діагоналі.
    """
    n = len(A)
    L = [[0.0] * n for _ in range(n)]
    U = [[0.0] * n for _ in range(n)]

    for i in range(n):
        U[i][i] = 1.0

    for k in range(n):
        # Елементи k-го стовпця L
        for i in range(k, n):
            s = 0.0
            for j in range(k):
                s += L[i][j] * U[j][k]
            L[i][k] = A[i][k] - s

        if abs(L[k][k]) < 1e-15:
            raise ZeroDivisionError(
                f"Неможливо виконати LU-розклад без перестановок: L[{k}][{k}] = 0."
            )

        # Елементи k-го рядка U
        for i in range(k + 1, n):
            s = 0.0
            for j in range(k):
                s += L[k][j] * U[j][i]
            U[k][i] = (A[k][i] - s) / L[k][k]

    return L, U


def write_lu_to_file(filename: str, L: Matrix, U: Matrix) -> None:
    with open(filename, "w", encoding="utf-8") as f:
        f.write("Матриця L:\n")
        for row in L:
            f.write(" ".join(f"{value:.15g}" for value in row) + "\n")

        f.write("\nМатриця U:\n")
        for row in U:
            f.write(" ".join(f"{value:.15g}" for value in row) + "\n")


def forward_substitution(L: Matrix, b: Vector) -> Vector:
    n = len(L)
    z = [0.0] * n
    for i in range(n):
        s = 0.0
        for j in range(i):
            s += L[i][j] * z[j]
        if abs(L[i][i]) < 1e-15:
            raise ZeroDivisionError(f"Нульовий діагональний елемент L[{i}][{i}]")
        z[i] = (b[i] - s) / L[i][i]
    return z


def backward_substitution_unit_upper(U: Matrix, z: Vector) -> Vector:
    """
    Розв'язок Ux = z для верхньої трикутної матриці U,
    у якої на діагоналі стоять одиниці.
    """
    n = len(U)
    x = [0.0] * n
    x[n - 1] = z[n - 1]
    for i in range(n - 2, -1, -1):
        s = 0.0
        for j in range(i + 1, n):
            s += U[i][j] * x[j]
        x[i] = z[i] - s
    return x


def solve_using_lu(L: Matrix, U: Matrix, b: Vector) -> Vector:
    z = forward_substitution(L, b)
    x = backward_substitution_unit_upper(U, z)
    return x


def residual_vector(A: Matrix, x: Vector, b: Vector) -> Vector:
    Ax = multiply_matrix_vector(A, x)
    return vector_subtract(b, Ax)


def solution_accuracy(A: Matrix, x: Vector, b: Vector) -> float:
    """
    eps = max_i |sum_j a_ij * x_j - b_i|
    """
    Ax = multiply_matrix_vector(A, x)
    return max(abs(Ax[i] - b[i]) for i in range(len(b)))


def iterative_refinement(
    A: Matrix,
    L: Matrix,
    U: Matrix,
    x0: Vector,
    b: Vector,
    eps0: float = 1e-14,
    max_iter: int = 100
) -> Tuple[Vector, int, float, float]:
    """
    Ітераційне уточнення:
    r = b - A*x
    A*dx = r
    x = x + dx
    Зупинка, коли ||dx|| <= eps0 і ||r|| <= eps0
    """
    x = x0[:]

    for iteration in range(1, max_iter + 1):
        r = residual_vector(A, x, b)
        dx = solve_using_lu(L, U, r)
        x = vector_add(x, dx)

        dx_norm = vector_norm(dx)
        r_new = residual_vector(A, x, b)
        r_norm = vector_norm(r_new)

        if dx_norm <= eps0 and r_norm <= eps0:
            return x, iteration, dx_norm, r_norm

    r_final = residual_vector(A, x, b)
    return x, max_iter, dx_norm, vector_norm(r_final)


def print_first_values(name: str, v: Vector, count: int = 10) -> None:
    print(f"{name} (перші {min(count, len(v))} елементів):")
    for i, value in enumerate(v[:count]):
        print(f"{name}[{i}] = {value:.16f}")
    print()


def main() -> None:
    n = 100
    eps0 = 1e-14
    x_true = [2.5] * n

    # 1. Генерація матриці A і вектора B
    A_generated = generate_matrix(n)
    b_generated = multiply_matrix_vector(A_generated, x_true)

    write_matrix_to_file("A.txt", A_generated)
    write_vector_to_file("B.txt", b_generated)

    print("Файли A.txt та B.txt успішно створено.")

    # 2. Зчитування з файлів
    A = read_matrix_from_file("A.txt")
    b = read_vector_from_file("B.txt")

    # 3. LU-розклад і запис у файл
    L, U = lu_decomposition(A)
    write_lu_to_file("LU.txt", L, U)
    print("Файл LU.txt успішно створено.")

    # 4. Розв'язок СЛАР за допомогою LU
    x_lu = solve_using_lu(L, U, b)

    # 5. Оцінка точності
    eps_lu = solution_accuracy(A, x_lu, b)

    # 6. Ітераційне уточнення
    x_refined, iterations, dx_norm, residual_norm = iterative_refinement(
        A, L, U, x_lu, b, eps0=eps0
    )
    eps_refined = solution_accuracy(A, x_refined, b)

    # 7. Виведення результатів
    print()
    print("=== РЕЗУЛЬТАТИ ===")
    print_first_values("x_LU", x_lu)
    print_first_values("x_refined", x_refined)

    max_error_lu = max(abs(x_lu[i] - x_true[i]) for i in range(n))
    max_error_refined = max(abs(x_refined[i] - x_true[i]) for i in range(n))

    print(f"Точність розв'язку після LU: eps = {eps_lu:.3e}")
    print(f"Максимальна похибка відносно точного розв'язку після LU: {max_error_lu:.3e}")
    print()
    print(f"Кількість ітерацій уточнення: {iterations}")
    print(f"Норма поправки ||Δx||∞: {dx_norm:.3e}")
    print(f"Норма нев'язки ||b - A*x||∞: {residual_norm:.3e}")
    print(f"Точність уточненого розв'язку: eps = {eps_refined:.3e}")
    print(f"Максимальна похибка відносно точного розв'язку після уточнення: {max_error_refined:.3e}")

    # Додатково збережемо знайдений розв'язок у файл
    write_vector_to_file("X_LU.txt", x_lu)
    write_vector_to_file("X_refined.txt", x_refined)
    print()
    print("Файли X_LU.txt та X_refined.txt успішно створено.")


if __name__ == "__main__":
    main()
