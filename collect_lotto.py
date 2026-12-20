#!/usr/bin/env python3
"""동행복권 로또 6/45 전체 회차(1~최신) 당첨번호 수집기.

사용 API: https://www.dhlottery.co.kr/lt645/selectPstLt645InfoNew.do?srchLtEpsd=N
  - 회차 N을 포함해 과거 10회차를 내려준다.
  - 아직 추첨되지 않은 미래 회차는 빈 목록을 준다 → 1254회부터 위로 탐지해 최신 회차를 자동으로 찾는다.
  - 최신 회차까지 10회 단위로 페이지네이션 수집 후 1회~최신까지 무결성 검증.
"""
import json
import os
import sys
import time
import urllib.request
import urllib.error

BASE = "https://www.dhlottery.co.kr/lt645/selectPstLt645InfoNew.do?srchLtEpsd={}"
UA = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "lotto_history.csv")


def fetch(epsd):
    req = urllib.request.Request(
        BASE.format(epsd),
        headers={"User-Agent": UA, "Accept": "application/json, text/javascript, */*; q=0.01",
                 "Referer": "https://www.dhlottery.co.kr/lt645/result"},
    )
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=20) as r:
                data = json.loads(r.read().decode("utf-8"))
            return (data.get("data") or {}).get("list") or []
        except Exception as e:  # noqa: BLE001
            wait = 1.5 * (attempt + 1)
            print(f"  !! epsd={epsd} attempt {attempt+1} failed: {e} (retry in {wait}s)", flush=True)
            time.sleep(wait)
    raise RuntimeError(f"Failed to fetch epsd up to {epsd}")


def discover_latest(floor=1254, max_steps=50):
    """floor 회차부터 위로 탐지해 API가 내려주는 최신 회차를 찾는다.

    - 아직 추첨되지 않은 회차를 조회하면 API가 빈 목록을 준다 → 직전에 확인한 최신 회차 반환.
    - 응답의 최신 회차(top)가 cursor보다 작으면(오래된 목록 반복 등) 커서가 전진하지 않으므로
      무한 루프를 막기 위해 중단한다.
    - 안전 상한(max_steps)을 두어 비정상 응답에서도 유한 횟수 안에 종료한다.
      상한을 소진할 때까지 전진하면 비정상 응답으로 보고 RuntimeError를 발생시킨다.
    """
    cursor = floor
    last = None
    for _ in range(max_steps):
        lst = fetch(cursor)
        if not lst:
            break
        top = max(int(x["ltEpsd"]) for x in lst)
        if top < cursor:
            print(f"  !! discover_latest: no progression (cursor={cursor}, top={top}), stopping", flush=True)
            break
        last = top
        cursor = top + 1
    else:
        raise RuntimeError(f"최신 회차 탐지 상한 초과 (max_steps={max_steps}, last={last})")
    if last is None:
        raise RuntimeError(f"API 응답 없음 (from {floor})")
    return last


def main():
    rounds = {}
    try:
        cursor = discover_latest()
    except Exception as e:  # noqa: BLE001
        print(f"!! 최신 회차 확인 실패: {e}", file=sys.stderr)
        sys.exit(1)
    print(f"Latest round detected: {cursor}", flush=True)
    while cursor >= 1:
        lst = fetch(cursor)
        if not lst:
            print(f"No data for cursor={cursor}, stopping", flush=True)
            break
        for x in lst:
            ep = int(x["ltEpsd"])
            nums = sorted(int(x[f"tm{i}WnNo"]) for i in range(1, 7))
            bonus = int(x["bnsWnNo"])
            rounds[ep] = {
                "drw_no": ep,
                "date": f"{x['ltRflYmd'][:4]}-{x['ltRflYmd'][4:6]}-{x['ltRflYmd'][6:8]}",
                "n1": nums[0], "n2": nums[1], "n3": nums[2],
                "n4": nums[3], "n5": nums[4], "n6": nums[5],
                "bonus": bonus,
            }
        lowest = min(int(x["ltEpsd"]) for x in lst)
        print(f"cursor={cursor}: got {len(lst)} rounds ({lowest}~{max(int(x['ltEpsd']) for x in lst)}), total {len(rounds)}", flush=True)
        if lowest <= 1:
            break
        cursor = lowest - 1
        time.sleep(0.15)

    if not rounds:
        sys.exit("No rounds collected")

    latest = max(rounds)
    missing = [n for n in range(1, latest + 1) if n not in rounds]
    print(f"Latest collected: {latest}, total {len(rounds)}, missing {len(missing)} {missing[:10]}")

    # 무결성 검증
    errors = []
    for ep in range(1, latest + 1):
        r = rounds.get(ep)
        if not r:
            continue
        ns = [r[f"n{i}"] for i in range(1, 7)]
        if nums_ok := (len(set(ns)) == 6 and all(1 <= n <= 45 for n in ns) and 1 <= r["bonus"] <= 45 and r["bonus"] not in ns):
            pass
        else:
            errors.append((ep, "invalid numbers", ns, r["bonus"]))
    print(f"Validation errors: {len(errors)} {errors[:5]}")

    with open(OUT, "w", encoding="utf-8") as f:
        f.write("drw_no,date,n1,n2,n3,n4,n5,n6,bonus\n")
        for ep in range(1, latest + 1):
            r = rounds[ep]
            f.write(f"{r['drw_no']},{r['date']},{r['n1']},{r['n2']},{r['n3']},{r['n4']},{r['n5']},{r['n6']},{r['bonus']}\n")
    print(f"Saved {OUT} ({len(rounds)} rounds)")

    # 최신/최초 회차 미리보기
    for ep in (1, 2, latest - 1, latest):
        if ep in rounds:
            r = rounds[ep]
            print(f"  #{ep} {r['date']}: {[r[f'n{i}'] for i in range(1,7)]} + {r['bonus']}")


if __name__ == "__main__":
    main()
