"""
qsim_n.py: n큐비트 상태 벡터 시뮬레이터 (NumPy만 사용)

Day 6에 만든 1큐비트 시뮬레이터(qubit_sim.py)를 n큐비트로 늘린 것이다.

핵심 아이디어
  - n큐비트 상태는 진폭 2^n개짜리 벡터다. 칸 번호 k를 n자리 2진수로 쓰면 그 칸의 이름이 된다.
    (Qiskit과 같은 순서: 오른쪽 글자가 0번 큐비트. 3큐비트에서 k=6 -> '110' -> 2번=1, 1번=1, 0번=0)
  - q번 큐비트에 1큐비트 게이트 U를 건다는 것은, 전체에 (I ⊗ ... ⊗ U ⊗ ... ⊗ I) 행렬을 곱하는 것이다.
    U는 왼쪽에서 (n-1-q)번째 자리에 온다. 오른쪽 끝이 0번 큐비트이기 때문이다. (Day 8)
  - CNOT(제어 c, 타깃 t)은 행렬을 만들지 않고 칸을 맞바꿔서 건다.
    c번 비트가 1인 칸에서 t번 비트를 뒤집은 칸과 진폭을 바꾸면 된다. (Day 9)

한계
  - 큐비트 하나가 늘 때마다 벡터 길이가 2배가 된다. 텐서곱으로 만드는 전체 행렬은 2^n x 2^n이라
    n이 조금만 커져도 메모리가 감당이 안 된다. 그래서 apply_1q는 행렬을 직접 만드는 방법(kron)과
    벡터만 다시 나눠서 곱하는 방법(reshape) 두 가지를 둔다.
"""

import numpy as np

# 자주 쓰는 1큐비트 게이트 (Day 6)
I = np.eye(2, dtype=complex)
X = np.array([[0, 1], [1, 0]], dtype=complex)
Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
Z = np.array([[1, 0], [0, -1]], dtype=complex)
H = np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2)
S = np.array([[1, 0], [0, 1j]], dtype=complex)
T = np.array([[1, 0], [0, np.exp(1j * np.pi / 4)]], dtype=complex)


def zero_state(n):
    """|00...0>: 0번 칸만 1이고 나머지는 0인 길이 2^n 벡터."""
    psi = np.zeros(2 ** n, dtype=complex)
    psi[0] = 1
    return psi


def full_matrix(U, q, n):
    """q번 큐비트에만 U를 거는 2^n x 2^n 행렬 = I ⊗ ... ⊗ U ⊗ ... ⊗ I.

    왼쪽부터 (n-1)번, (n-2)번, ..., 0번 큐비트 자리다. 그래서 U는 왼쪽에서 (n-1-q)번째에 둔다.
    """
    M = np.array([[1]], dtype=complex)
    for pos in range(n - 1, -1, -1):          # 왼쪽 자리(큰 번호)부터 차례로 텐서곱
        M = np.kron(M, U if pos == q else I)
    return M


def apply_1q(psi, U, q, n, method="reshape"):
    """q번 큐비트에 1큐비트 게이트 U를 건 새 상태를 돌려준다.

    method="kron"    : 전체 행렬을 만들어 곱한다. 이해하기 쉽지만 메모리가 (2^n)^2.
    method="reshape" : 벡터를 (앞쪽, q번 비트, 뒤쪽) 세 축으로 나눈 뒤, 가운데 축에만 U를 곱한다.
                       메모리는 벡터 크기(2^n)만 든다.
    """
    if method == "kron":
        return full_matrix(U, q, n) @ psi
    # 칸 번호 k = (위쪽 비트들) * 2^(q+1) + (q번 비트) * 2^q + (아래쪽 비트들)
    t = psi.reshape(2 ** (n - 1 - q), 2, 2 ** q)
    t = np.einsum("ab,xby->xay", U, t)      # 가운데 축(q번 비트)에만 U를 곱한다
    return t.reshape(-1)


def apply_cnot(psi, c, t, n):
    """CNOT(제어 c, 타깃 t): c번 비트가 1인 칸에서 t번 비트를 뒤집은 칸과 진폭을 맞바꾼다."""
    if c == t:
        raise ValueError("제어와 타깃은 다른 큐비트여야 한다")
    out = psi.copy()
    for k in range(2 ** n):
        if (k >> c) & 1 and not (k >> t) & 1:   # c=1, t=0인 칸만 골라서
            j = k | (1 << t)                    # t 비트를 1로 바꾼 짝
            out[k], out[j] = psi[j], psi[k]
    return out


def probabilities(psi):
    """각 결과의 확률(진폭 크기의 제곱). 합은 1."""
    return np.abs(psi) ** 2


def label(k, n):
    """칸 번호 k를 n자리 이름으로. 예: label(6, 3) -> '110'"""
    return format(k, f"0{n}b")


def ket(psi, n, digits=3):
    """상태를 0.707|00> + 0.707|11> 처럼 적는다."""
    parts = []
    for k, a in enumerate(psi):
        if abs(a) < 1e-9:
            continue
        a = complex(round(a.real, digits), round(a.imag, digits))
        coef = f"{a.real:g}" if a.imag == 0 else f"({a.real:g}{a.imag:+g}j)"
        parts.append(f"{coef}|{label(k, n)}>")
    return " + ".join(parts).replace("+ -", "- ")


def sample(psi, n, shots, rng=None):
    """확률대로 shots번 측정한 결과를 {'00': 개수, ...}로 돌려준다."""
    rng = rng or np.random.default_rng()
    p = probabilities(psi)
    p = p / p.sum()                              # 반올림 오차로 합이 1에서 살짝 벗어나는 것 보정
    picks = rng.choice(2 ** n, size=shots, p=p)
    keys, counts = np.unique(picks, return_counts=True)
    return {label(int(k), n): int(c) for k, c in zip(keys, counts)}


class Circuit:
    """게이트를 순서대로 모아 두었다가 run()으로 한꺼번에 거는 작은 회로 클래스."""

    GATES = {"x": X, "y": Y, "z": Z, "h": H, "s": S, "t": T}

    def __init__(self, n):
        self.n = n
        self.ops = []

    def __getattr__(self, name):
        # qc.h(0), qc.x(2) 처럼 쓰게 해 준다
        if name in Circuit.GATES:
            return lambda q: self._add(("1q", Circuit.GATES[name], q))
        raise AttributeError(name)

    def _add(self, op):
        self.ops.append(op)
        return self

    def cx(self, c, t):
        return self._add(("cx", c, t))

    def run(self, method="reshape"):
        psi = zero_state(self.n)
        for op in self.ops:
            if op[0] == "1q":
                psi = apply_1q(psi, op[1], op[2], self.n, method)
            else:
                psi = apply_cnot(psi, op[1], op[2], self.n)
        return psi
