"""qsim_n.py 테스트. 실행: pytest test_qsim_n.py -q

Qiskit이 설치돼 있으면 Qiskit의 Statevector와도 비교한다.
"""

import numpy as np
import pytest

from qsim_n import Circuit, H, X, apply_1q, apply_cnot, full_matrix, ket, probabilities, sample, zero_state

SQ = 1 / np.sqrt(2)


def test_zero_state_length():
    for n in range(1, 6):
        psi = zero_state(n)
        assert len(psi) == 2 ** n and psi[0] == 1 and np.isclose(np.sum(np.abs(psi) ** 2), 1)


def test_x_on_each_qubit_flips_the_right_letter():
    # 3큐비트에서 q번에 X -> 칸 번호 2^q에 1. 오른쪽 글자가 0번 큐비트
    for q in range(3):
        psi = apply_1q(zero_state(3), X, q, 3)
        assert np.isclose(psi[1 << q], 1)


def test_kron_and_reshape_agree():
    rng = np.random.default_rng(1)
    psi = rng.normal(size=16) + 1j * rng.normal(size=16)
    psi /= np.linalg.norm(psi)
    for q in range(4):
        assert np.allclose(apply_1q(psi, H, q, 4, "kron"), apply_1q(psi, H, q, 4, "reshape"))


def test_full_matrix_is_unitary():
    M = full_matrix(H, 1, 3)
    assert M.shape == (8, 8) and np.allclose(M.conj().T @ M, np.eye(8))


def test_cnot_matches_day9_rule():
    # cx(0, 1)은 |01>과 |11>의 진폭을 맞바꾼다 (Day 9)
    psi = np.array([0.1, 0.2, 0.3, 0.4], dtype=complex)
    assert np.allclose(apply_cnot(psi, 0, 1, 2), [0.1, 0.4, 0.3, 0.2])
    with pytest.raises(ValueError):
        apply_cnot(psi, 1, 1, 2)


def test_bell_state():
    psi = Circuit(2).h(0).cx(0, 1).run()
    assert np.allclose(psi, [SQ, 0, 0, SQ])
    assert ket(psi, 2) == "0.707|00> + 0.707|11>"


def test_ghz_state_any_size():
    for n in range(2, 8):
        qc = Circuit(n).h(0)
        for t in range(1, n):
            qc.cx(0, t)
        psi = qc.run()
        expect = np.zeros(2 ** n)
        expect[0] = expect[-1] = SQ
        assert np.allclose(psi, expect)


def test_probabilities_sum_to_one():
    psi = Circuit(3).h(0).h(1).cx(1, 2).t(0).run()
    assert np.isclose(probabilities(psi).sum(), 1)


def test_sampling_bell_gives_only_00_and_11():
    psi = Circuit(2).h(0).cx(0, 1).run()
    counts = sample(psi, 2, 2000, np.random.default_rng(7))
    assert set(counts) == {"00", "11"} and sum(counts.values()) == 2000


def test_matches_qiskit():
    qiskit = pytest.importorskip("qiskit")
    from qiskit.quantum_info import Statevector
    ours = Circuit(3).h(0).cx(0, 1).t(1).h(2).cx(2, 0).s(0).run()
    qc = qiskit.QuantumCircuit(3)
    qc.h(0); qc.cx(0, 1); qc.t(1); qc.h(2); qc.cx(2, 0); qc.s(0)
    assert np.allclose(ours, Statevector(qc).data)
