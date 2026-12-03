"""
Day 11: 부분 측정. 얽힌 큐비트 중 하나만 측정하면 나머지는 어떻게 되나

목표
  두 큐비트 중 하나만 측정했을 때 남은 큐비트의 상태를 손으로 계산하고, 시뮬레이션과 비교한다.
  3큐비트 GHZ 상태로 늘려 본다.

흐름
  1. 손 계산 규칙: 0번 큐비트만 측정해서 0이 나올 확률은 0번 글자가 0인 칸(|00>, |10>)의 확률을 더한 값이다.
     측정 뒤에는 그 칸들만 남기고, 확률의 합이 1이 되게 다시 나눈다(정규화).
  2. 벨 상태 |Φ+>에서 0번만 측정하면, 0이 나오면 1번도 |0>, 1이 나오면 1번도 |1>이 된다.
  3. 회로로 확인: 0번을 먼저 측정하고 나중에 1번을 측정해도 두 결과는 항상 같다.
  4. 곱 상태에서는 한쪽을 측정해도 다른 쪽이 바뀌지 않는다.
  5. 진폭이 고르지 않은 얽힌 상태에서도 같은 규칙이 통한다.
  6. GHZ 상태 (|000> + |111>)/√2: 큐비트 하나만 측정해도 나머지 둘이 함께 정해진다.

예상 결과
  측정이 들어간 줄은 실행할 때마다 결과가 달라진다. 확률과 손 계산은 항상 같다.
"""

import numpy as np

from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector
from qiskit_aer import AerSimulator


def num(x):
    """숫자 하나를 0.707, -0.5처럼 짧게 적는다. 소수 셋째 자리까지만."""
    x = complex(x)
    re = round(x.real, 3) + 0.0
    im = round(x.imag, 3) + 0.0
    if im == 0:
        return f"{re:g}"
    if re == 0:
        return f"{im:g}j"
    return f"{re:g}{im:+g}j"


def ket(v):
    """상태를 0.707|00> + 0.707|11> 처럼 적는다. 큐비트 수는 벡터 길이로 정한다."""
    v = np.asarray(v)
    n = int(np.log2(len(v)))
    coef = lambda a: "" if abs(a - 1) < 1e-9 else ("-" if abs(a + 1) < 1e-9 else num(a))   # 진폭이 1이면 숫자를 생략
    parts = [f"{coef(a)}|{k:0{n}b}>" for k, a in enumerate(v) if abs(a) > 1e-9]
    return " + ".join(parts).replace("+ -", "- ")


def measure_q0_by_hand(v):
    """두 큐비트 상태에서 0번 큐비트(오른쪽 글자)만 측정하는 것을 손으로 계산한다.

    돌려주는 것: {결과: (확률, 측정 뒤 상태)}
    """
    v = np.asarray(v, dtype=complex)
    out = {}
    for bit in (0, 1):
        keep = np.array([1 if (k & 1) == bit else 0 for k in range(4)])   # 오른쪽 글자가 bit인 칸만 1
        part = v * keep                                                    # 나머지 칸은 0으로 지운다
        p = float(np.sum(np.abs(part) ** 2))                               # 남은 칸의 확률을 더한 것 = 그 결과가 나올 확률
        out[bit] = (p, part / np.sqrt(p) if p > 0 else part)               # 합이 1이 되게 다시 나눈다
    return out


sim = AerSimulator()

# ---------------------------------------------------------------
# 1~2. 벨 상태 |Φ+>에서 0번만 측정 (손 계산)
# ---------------------------------------------------------------
bell = QuantumCircuit(2)
bell.h(0)
bell.cx(0, 1)
phi = Statevector(bell).data
print("1. 시작 상태:", ket(phi))                                   # 0.707|00> + 0.707|11>
for bit, (p, after) in measure_q0_by_hand(phi).items():
    print(f"   0번이 {bit}일 확률 {p:.2f} -> 측정 뒤 {ket(after)}")
# 0번이 0일 확률 0.50 -> 측정 뒤 |00>
# 0번이 1일 확률 0.50 -> 측정 뒤 |11>
# 0번이 0으로 나오면 |10> 칸은 애초에 진폭이 0이라 |00>만 남는다. 그래서 1번도 0으로 정해진다.

# 같은 일을 Qiskit으로: Statevector.measure([0])은 0번만 측정하고 (결과, 측정 뒤 상태)를 돌려준다.
for _ in range(3):
    outcome, after = Statevector(phi).measure([0])
    print(f"2. Qiskit 부분 측정: 0번 = {outcome} -> 남은 상태 {ket(after.data)}")   # 결과는 랜덤, 1번은 늘 같은 값

# ---------------------------------------------------------------
# 3. 회로로 확인: 0번 먼저, 1번 나중에 측정
# ---------------------------------------------------------------
qc = QuantumCircuit(2, 2)
qc.h(0)
qc.cx(0, 1)
qc.measure(0, 0)          # 0번만 먼저 측정 -> 0번 칸
qc.measure(1, 1)          # 나중에 1번 측정 -> 1번 칸
counts = sim.run(qc, shots=1000).result().get_counts()
print("3. 0번 먼저, 1번 나중:", counts)                            # 예: {'00': 489, '11': 511}. 01, 10은 없다
# 두 번째 측정 전에 1번 큐비트는 이미 0번 결과와 같은 값으로 정해져 있다.

# ---------------------------------------------------------------
# 4. 곱 상태에서는 다른 쪽이 안 바뀐다
# ---------------------------------------------------------------
plus = np.array([1, 1]) / np.sqrt(2)
prod = np.kron(plus, plus)                                         # |+> ⊗ |+>
print("4. 곱 상태:", ket(prod))
for bit, (p, after) in measure_q0_by_hand(prod).items():
    print(f"   0번이 {bit}일 확률 {p:.2f} -> 측정 뒤 {ket(after)}")
# 0번이 0이면 0.707|00> + 0.707|10>, 1이면 0.707|01> + 0.707|11>.
# 어느 쪽이든 1번(왼쪽 글자)은 여전히 0과 1이 반반이다. 0번을 측정해도 1번에 대해 알게 된 것이 없다.

# ---------------------------------------------------------------
# 5. 진폭이 고르지 않은 얽힌 상태
# ---------------------------------------------------------------
v = np.array([1, 1, 1, 0]) / np.sqrt(3)                            # (|00> + |01> + |10>) / √3
print("5. 시작 상태:", ket(v), "/ 얽힘 검사 a*d - b*c =", num(v[0] * v[3] - v[1] * v[2]))   # -0.333. 얽힌 상태
for bit, (p, after) in measure_q0_by_hand(v).items():
    print(f"   0번이 {bit}일 확률 {p:.3f} -> 측정 뒤 {ket(after)}")
# 0번이 0일 확률 0.667 -> 0.707|00> + 0.707|10>   (1번은 반반)
# 0번이 1일 확률 0.333 -> |01>                     (1번은 반드시 0)
# 0번의 결과에 따라 1번의 상태가 달라진다. 얽혀 있다는 뜻이 이것이다.

# 시뮬레이션으로 같은지 확인: 0번이 1로 나온 경우만 골라 1번을 보면 항상 0이어야 한다.
qc = QuantumCircuit(2, 2)
qc.initialize(v, [0, 1])                                           # 원하는 상태에서 바로 시작한다
qc.measure([0, 1], [0, 1])
counts = sim.run(qc, shots=3000).result().get_counts()
q0_is_1 = {k: c for k, c in counts.items() if k[-1] == "1"}        # 오른쪽 글자(0번)가 1인 결과만
print("   3,000번 측정:", counts)
print("   0번이 1인 결과만:", q0_is_1, "-> 비율", round(sum(q0_is_1.values()) / 3000, 3))   # {'01': 약 1,000} -> 0.333 근처

# ---------------------------------------------------------------
# 6. 3큐비트 GHZ 상태
# ---------------------------------------------------------------
ghz = QuantumCircuit(3)
ghz.h(0)
ghz.cx(0, 1)
ghz.cx(0, 2)                                                       # 0번의 값을 1번, 2번에 복사하듯 묶는다
g = Statevector(ghz).data
print("6. GHZ:", ket(g))                                           # 0.707|000> + 0.707|111>

m = ghz.copy()
m.measure_all()
print("   1,000번 측정:", sim.run(m, shots=1000).result().get_counts())   # 예: {'000': 504, '111': 496}

for _ in range(3):
    outcome, after = Statevector(g).measure([0])                   # 0번 하나만 측정
    print(f"   0번 = {outcome} -> 남은 상태 {ket(after.data)}")       # |000> 또는 |111>
# 큐비트 하나만 측정했는데 나머지 두 개가 한꺼번에 정해진다. 벨 상태를 세 큐비트로 늘린 것이다.
