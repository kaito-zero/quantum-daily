"""
Day 12: 실제 양자컴퓨터에서 실행한다는 것. 트랜스파일, 샘플링, 노이즈

목표
  지금까지 만든 회로는 전부 "완벽한" 시뮬레이터에서 돌렸다. 실제 장비는 세 가지가 다르다.
    1. 트랜스파일: 장비는 아무 게이트나 못 건다. H, CNOT을 장비가 아는 게이트(rz, sx, cz 등)로 바꾸고,
       실제로 연결된 큐비트끼리만 2큐비트 게이트를 걸 수 있게 회로를 다시 짠다.
    2. 샘플링: 결과는 확률이라 몇 번 측정하느냐(shots)에 따라 비율이 흔들린다. (Day 4)
    3. 노이즈: 게이트와 측정이 가끔 틀린다. 그래서 벨 상태인데도 01, 10이 조금 섞여 나온다.

흐름
  1. 이상적인 시뮬레이터: 벨 상태 1,000번 -> 00, 11만
  2. 트랜스파일: IBM 장비(Torino)에 맞게 바꾼 회로의 게이트 종류, 개수, 깊이, 쓰인 큐비트 번호
  3. 노이즈가 있는 가짜 장비(FakeTorino): 실제 장비의 오류율을 흉내 낸 시뮬레이터. 01, 10이 섞인다
     큐비트마다 품질이 달라서, 어느 큐비트에 놓이느냐에 따라 틀린 비율이 크게 달라진다
  4. 샘플링 흔들림: 같은 회로를 100번, 10,000번 측정했을 때 비율 비교
  5. 회로가 길어지면 노이즈가 쌓인다: 아무 일도 안 하는 CNOT 쌍을 늘려 가며 틀린 비율 보기
  6. (선택) 실제 IBM 장비: 환경변수 RUN_REAL=1이고 IBM 계정이 저장돼 있을 때만 실행

준비
  pip install qiskit qiskit-aer qiskit-ibm-runtime

예상 결과
  측정이 들어간 줄은 실행할 때마다 숫자가 조금씩 달라진다.
  노이즈가 있으면 01, 10이 몇 % 정도 섞이고, 회로가 길수록 그 비율이 커진다.
"""

import os

from qiskit import QuantumCircuit, transpile
from qiskit_aer import AerSimulator
from qiskit_ibm_runtime import SamplerV2
from qiskit_ibm_runtime.fake_provider import FakeTorino


def bell():
    """Day 10의 벨 상태 회로: H(0번), CNOT(0->1), 전부 측정."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    qc.measure_all()
    return qc


def wrong_rate(counts):
    """벨 상태에서 나오면 안 되는 결과(01, 10)의 비율."""
    total = sum(counts.values())
    return (counts.get("01", 0) + counts.get("10", 0)) / total


def run_counts(backend, qc, shots, layout=None):
    """회로를 그 장비에 맞게 트랜스파일한 뒤 SamplerV2로 shots번 측정해서 결과를 돌려준다.

    layout을 주면 그 실제 큐비트 번호에 강제로 놓는다. 안 주면 트랜스파일러가 오류가 적은 큐비트를 고른다.
    """
    tqc = transpile(qc, backend=backend, optimization_level=2, initial_layout=layout, seed_transpiler=7)
    job = SamplerV2(mode=backend).run([tqc], shots=shots)
    counts = job.result()[0].data.meas.get_counts()   # measure_all()이 만든 칸 이름이 meas
    return dict(sorted(counts.items()))


# ---------------------------------------------------------------
# 1. 이상적인 시뮬레이터
# ---------------------------------------------------------------
ideal = AerSimulator()
qc = bell()
counts = ideal.run(qc, shots=1000).result().get_counts()
print("1. 이상적인 시뮬레이터:", dict(sorted(counts.items())), "/ 01+10 비율", wrong_rate(counts))
# 예: {'00': 503, '11': 497} / 01+10 비율 0.0

# ---------------------------------------------------------------
# 2. 트랜스파일: 장비가 아는 말로 바꾸기
# ---------------------------------------------------------------
backend = FakeTorino()                                  # IBM Torino(133큐비트)의 구조와 오류율을 흉내 낸 가짜 장비
print("\n2. 장비:", backend.name, "/ 큐비트", backend.num_qubits, "개")
print("   장비가 아는 게이트:", sorted(g for g in backend.operation_names if g in {"cz", "rz", "sx", "x", "measure"}))
# ['cz', 'measure', 'rz', 'sx', 'x']  H도 CNOT도 없다

tqc = transpile(qc, backend=backend, optimization_level=2, seed_transpiler=7)   # 2: 오류가 적은 큐비트를 골라 준다
ops = {k: v for k, v in tqc.count_ops().items() if k != "barrier"}
print("   바꾼 회로의 게이트:", ops)                       # 예: {'rz': 5, 'sx': 3, 'measure': 2, 'cz': 1}
print("   원래 깊이", qc.depth(), "-> 바꾼 뒤 깊이", tqc.depth())
used = tqc.layout.final_index_layout()                  # 논리 큐비트 0번, 1번이 실제로 몇 번 큐비트에 놓였나
print("   실제로 쓴 큐비트 번호: 0번 ->", used[0], ", 1번 ->", used[1])   # 예: 66, 65
# H = rz·sx·rz 처럼 쪼개지고, CNOT = H·CZ·H 로 바뀐다 (Day 9의 "H로 감싼 CZ는 CNOT")

# ---------------------------------------------------------------
# 3. 노이즈가 있는 가짜 장비
# ---------------------------------------------------------------
counts = run_counts(backend, qc, 1000)
print("\n3. 노이즈 있는 장비:", counts, "/ 01+10 비율", round(wrong_rate(counts), 3))
# 예: {'00': 495, '01': 9, '10': 8, '11': 488} / 01+10 비율 0.017
# 게이트가 가끔 틀리고, 측정도 가끔 0을 1로(또는 반대로) 읽는다.

props = backend.properties()
print("   큐비트별 측정 오류율: 0번", round(props.readout_error(0), 3), "/", used[0], "번", round(props.readout_error(used[0]), 3))
counts = run_counts(backend, qc, 1000, layout=[0, 1])   # 일부러 실제 0번, 1번 큐비트에 놓기
print("   실제 0번, 1번 큐비트에 강제로 놓으면:", counts, "/ 01+10 비율", round(wrong_rate(counts), 3))
# 예: 0번 큐비트는 측정 오류가 약 17%라 01+10 비율도 0.17 근처로 커진다.
# 같은 회로라도 어느 큐비트에서 돌리느냐가 중요하다. 그래서 트랜스파일러가 좋은 큐비트를 고른다.

# ---------------------------------------------------------------
# 4. 샘플링 흔들림
# ---------------------------------------------------------------
print("\n4. 이상적인 시뮬레이터에서 00의 비율 (정답 0.5)")
for shots in (100, 10000):
    rates = []
    for _ in range(5):
        c = ideal.run(qc, shots=shots).result().get_counts()
        rates.append(round(c.get("00", 0) / shots, 3))
    print(f"   {shots:>6,}번씩 5회:", rates)
# 100번씩은 0.43~0.57처럼 크게 흔들리고, 10,000번씩은 0.49~0.51 근처에 모인다.
# 노이즈가 아니어도 생기는 차이다. 노이즈를 보려면 shots를 충분히 늘려야 한다.

# ---------------------------------------------------------------
# 5. 회로가 길수록 노이즈가 쌓인다
# ---------------------------------------------------------------
print("\n5. 아무 일도 안 하는 CNOT 쌍을 넣었을 때 01+10 비율")
for pairs in (0, 5, 10, 20):
    deep = QuantumCircuit(2)
    deep.h(0)
    deep.cx(0, 1)
    for _ in range(pairs):
        deep.barrier()                                  # 트랜스파일러가 두 CNOT을 지워 버리지 않게 막는다
        deep.cx(0, 1)
        deep.barrier()
        deep.cx(0, 1)                                   # CNOT 두 번 = 아무것도 안 함. 이상적으로는 결과가 그대로다
    deep.measure_all()
    c = run_counts(backend, deep, 4000)
    print(f"   CNOT 쌍 {pairs:>2}개: {round(wrong_rate(c), 3)}")
# 예: 0.02 -> 0.05 -> 0.08 -> 0.11. 수학적으로는 같은 회로인데 게이트가 많을수록 틀린 결과가 늘어난다.
# 그래서 실제 장비에서는 회로를 짧게 만드는 것이 중요하다.

# ---------------------------------------------------------------
# 6. (선택) 실제 IBM 장비
# ---------------------------------------------------------------
# 먼저 한 번만, 본인 컴퓨터에서 IBM Quantum 토큰을 저장해 둔다. 토큰은 코드나 GitHub에 올리지 않는다.
#   from qiskit_ibm_runtime import QiskitRuntimeService
#   QiskitRuntimeService.save_account(channel="ibm_quantum_platform", token="내 토큰", set_as_default=True)
# 그다음 PowerShell에서: $env:RUN_REAL="1"; python day12.py
if os.environ.get("RUN_REAL") == "1":
    from qiskit_ibm_runtime import QiskitRuntimeService

    service = QiskitRuntimeService()
    real = service.least_busy(operational=True, simulator=False)   # 지금 가장 한가한 실제 장비
    print("\n6. 실제 장비:", real.name, "에 1,000번 실행 요청. 대기열에 따라 몇 분 걸릴 수 있어요.")
    counts = run_counts(real, qc, 1000)
    print("   실제 장비 결과:", counts, "/ 01+10 비율", round(wrong_rate(counts), 3))
else:
    print("\n6. 실제 장비 실행은 건너뜀 (RUN_REAL=1일 때만 실행)")
