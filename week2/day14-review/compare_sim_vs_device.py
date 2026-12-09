"""
compare_sim_vs_device.py: 벨 상태를 시뮬레이터와 (실제 장비를 흉내 낸) 장비에서 돌려 한 그래프로 비교한다

실행
    python week2/day14-review/compare_sim_vs_device.py
    -> 같은 폴더에 compare_bell.png 와 compare_bell.json 이 생긴다

비교하는 것 (벨 상태 H(0번), CNOT(0->1), 각 4,000번 측정)
  1. 이상적인 시뮬레이터 (AerSimulator): 00과 11만
  2. FakeTorino, 좋은 큐비트: IBM Torino의 오류율을 흉내 낸 가짜 장비. 트랜스파일러가 고른 큐비트
  3. FakeTorino, 오류 큰 큐비트: 측정 오류가 약 17%인 실제 0번, 1번 큐비트에 강제로 놓은 경우
  4. (있으면) 실제 IBM 장비: RUN_REAL=1이고 IBM 계정이 저장돼 있으면 실제 장비에서 돌려 함께 그린다.
     한 번 돌린 결과는 real_counts.json에 저장해 두고, 다음부터는 그 파일을 읽어 그린다.

준비
  pip install qiskit qiskit-aer qiskit-ibm-runtime matplotlib
"""

import json
import os
from pathlib import Path

from qiskit import QuantumCircuit, transpile
from qiskit_aer import AerSimulator
from qiskit_ibm_runtime import SamplerV2
from qiskit_ibm_runtime.fake_provider import FakeTorino

HERE = Path(__file__).resolve().parent
SHOTS = 4000
KEYS = ["00", "01", "10", "11"]


def bell():
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    qc.measure_all()
    return qc


def on_backend(backend, layout=None):
    """트랜스파일 -> SamplerV2로 SHOTS번 측정 -> {'00': 개수, ...}"""
    tqc = transpile(bell(), backend=backend, optimization_level=2, initial_layout=layout, seed_transpiler=7)
    counts = SamplerV2(mode=backend).run([tqc], shots=SHOTS).result()[0].data.meas.get_counts()
    return {k: int(counts.get(k, 0)) for k in KEYS}


def wrong(counts):
    """벨 상태에서 나오면 안 되는 01, 10의 비율"""
    return (counts["01"] + counts["10"]) / sum(counts.values())


results = {}

# 1. 이상적인 시뮬레이터
c = AerSimulator().run(bell(), shots=SHOTS).result().get_counts()
results["Ideal simulator"] = {k: int(c.get(k, 0)) for k in KEYS}

# 2~3. 실제 장비를 흉내 낸 가짜 장비
fake = FakeTorino()
results["FakeTorino (good qubits)"] = on_backend(fake)
results["FakeTorino (qubits 0,1)"] = on_backend(fake, layout=[0, 1])

# 4. 실제 장비 (선택)
real_file = HERE / "real_counts.json"
if os.environ.get("RUN_REAL") == "1":
    from qiskit_ibm_runtime import QiskitRuntimeService

    real = QiskitRuntimeService().least_busy(operational=True, simulator=False)
    print("실제 장비", real.name, "에 실행 요청. 대기열에 따라 몇 분 걸릴 수 있어요.")
    rc = on_backend(real)
    real_file.write_text(json.dumps({"backend": real.name, "counts": rc}, indent=2), encoding="utf-8")
if real_file.exists():
    saved = json.loads(real_file.read_text(encoding="utf-8"))
    results[f"Real device ({saved['backend']})"] = saved["counts"]

# 표로 찍기
print(f"{'':<28}" + "".join(f"{k:>7}" for k in KEYS) + "   01+10")
for name, c in results.items():
    print(f"{name:<28}" + "".join(f"{c[k]:>7}" for k in KEYS) + f"   {wrong(c):6.1%}")
# 예:
#                                  00     01     10     11   01+10
# Ideal simulator                1998      0      0   2002    0.0%
# FakeTorino (good qubits)       1965     38     41   1956    2.0%
# FakeTorino (qubits 0,1)        1677    352    365   1606   17.9%

(HERE / "compare_bell.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

# 그래프: 결과마다 막대 4개(00, 01, 10, 11), 비율로. 한글 글꼴이 없어도 깨지지 않게 라벨은 영어로 쓴다.
try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    names = list(results)
    x = np.arange(len(KEYS))
    width = 0.8 / len(names)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for i, name in enumerate(names):
        c = results[name]
        ax.bar(x + (i - (len(names) - 1) / 2) * width, [c[k] / SHOTS for k in KEYS], width,
               label=f"{name}  (01+10: {wrong(c):.1%})")
    ax.set_xticks(x, KEYS)
    ax.set_ylabel("ratio")
    ax.set_ylim(0, 0.6)
    ax.axhline(0.5, color="gray", lw=0.8, ls="--")
    ax.set_title(f"Bell state, {SHOTS:,} shots each: simulator vs noisy device")
    ax.legend(fontsize=8, loc="upper center")
    fig.tight_layout()
    fig.savefig(HERE / "compare_bell.png", dpi=150)
    print("\n그래프 저장:", HERE / "compare_bell.png")
except ImportError:
    print("\nmatplotlib이 없어서 그래프는 건너뜀 (pip install matplotlib)")
