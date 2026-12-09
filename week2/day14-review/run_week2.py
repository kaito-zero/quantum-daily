"""
run_week2.py: 2주 차 코드를 한 번에 실행해서 모두 잘 돌아가는지 확인한다 (Day 14 복습)

실행
    python week2/day14-review/run_week2.py

하는 일
  Day 8~13 코드와 Day 13 테스트를 차례로 실행한다.
  각 파일은 자기 폴더 안에서 실행한다. Day 13의 day13.py가 같은 폴더의 qsim_n.py를 import하기 때문이다.
  test_로 시작하는 파일은 pytest로 실행한다.
  Day 12는 qiskit-ibm-runtime이 필요하고, 노이즈 시뮬레이션이라 몇십 초 걸릴 수 있다.
  끝나면 통과/실패 표를 찍는다. 하나라도 실패하면 종료 코드 1로 끝난다.
"""

import subprocess
import sys
import time
from pathlib import Path

WEEK2 = Path(__file__).resolve().parent.parent      # .../week2

# (폴더, 실행할 파일) 목록. 순서대로 실행한다.
SCRIPTS = [
    ("day08-tensor-product", "day08.py"),
    ("day09-two-qubit-gates", "day09.py"),
    ("day10-bell-states", "day10.py"),
    ("day11-partial-measurement", "day11.py"),
    ("day12-real-hardware", "day12.py"),
    ("day13-n-qubit-simulator", "day13.py"),
    ("day13-n-qubit-simulator", "test_qsim_n.py"),
]


def run(folder, name):
    """파일 하나를 실행하고 (성공 여부, 걸린 초, 마지막 출력 한 줄)을 돌려준다."""
    path = WEEK2 / folder / name
    if not path.exists():
        return False, 0.0, "파일이 없다"
    start = time.time()
    result = subprocess.run(
        # 지금 이 파이썬(가상환경)으로 실행한다. 테스트 파일은 pytest로
        [sys.executable, "-m", "pytest", "-q", name] if name.startswith("test_") else [sys.executable, name],
        cwd=path.parent,                 # 그 파일이 있는 폴더에서 실행한다
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    seconds = time.time() - start
    lines = (result.stdout or result.stderr).strip().splitlines()
    last = lines[-1].strip() if lines else ""
    if result.returncode != 0:            # 에러가 났으면 에러의 마지막 줄을 보여 준다
        err = result.stderr.strip().splitlines()
        last = err[-1].strip() if err else last
    return result.returncode == 0, seconds, last


if __name__ == "__main__":
    failed = 0
    print(f"{'파일':<45} {'결과':<6} {'시간':>6}  마지막 출력")
    for folder, name in SCRIPTS:
        ok, seconds, last = run(folder, name)
        failed += not ok
        print(f"{folder + '/' + name:<45} {'통과' if ok else '실패':<6} {seconds:5.1f}s  {last[:60]}")
    print(f"\n{len(SCRIPTS) - failed}/{len(SCRIPTS)} 통과")
    sys.exit(1 if failed else 0)
