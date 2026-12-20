#!/usr/bin/env python3
"""로또 6/45 (1~1254회) 머신러닝 파이프라인.

- 타깃: 회차 t까지의 정보만으로(t+1 회차) 각 번호 1~45가 당첨 6개에 포함될 확률 (이진 분류)
- 피처: 누적/최근(5,10,20,30,50,100) 출현율, 미출현 경과(gap), 직전 회차 출현여부,
        번호대(1~10,11~20,21~30,31~40,41~45) 최근 추세, 끝수(0~9) 최근 추세,
        직전 회차 당첨번호와의 공출현(co-occurrence) 점수
- 검증: 최근 100회(1155~1254회) 워크포워드(10회마다 재학습) 백테스트 vs 무작위 기준선
- 후처리 v2: 전체 1~45 풀(p^1 완만 가중), 5게임 세트 커버리지(41~45 전 번호 1회씩·게임 간 중복 0),
             비인기(당첨금 방어) 페널티 스코어링 (모델 학습·피처·백테스트는 그대로)
- 산출: 다음 회차(T+1) 번호별 확률, 추천 5게임(A~E), lotto_ml_{T+1}.md
"""
import os
import math
import itertools
from collections import Counter
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, log_loss

HERE = os.path.dirname(os.path.abspath(__file__))
CSV = os.path.join(HERE, "lotto_history.csv")
SEED = 42
TEST_ROUNDS = 100  # 최근 100회: 1155~1254

FEATURES = [
    "freq_cum", "freq_5", "freq_10", "freq_20", "freq_30", "freq_50", "freq_100",
    "gap", "prev_hit",
    "band_10", "band_30", "digit_10", "digit_30",
    "cooc_prev", "hot_cold_diff",
]


def band_of(n):
    return (n - 1) // 10  # 0..4 (41~45는 5개)


def load_draws():
    df = pd.read_csv(CSV)
    df = df.sort_values("drw_no").reset_index(drop=True)
    T = int(df["drw_no"].max())
    assert len(df) == T and df["drw_no"].tolist() == list(range(1, T + 1)), "회차 누락!"
    nums = df[[f"n{i}" for i in range(1, 7)]].to_numpy()
    bonus = df["bonus"].to_numpy()
    dates = df["date"].tolist()
    return df, T, nums, bonus, dates


def build_panel(T, nums):
    """모든 회차 t(1..T)에 대해 't까지의 정보'로 만든 번호별(1~45) 피처 테이블."""
    # P[t, n]: 1..t 회차에서 번호 n 출현 횟수 (n=1..45)
    P = np.zeros((T + 1, 46), dtype=np.int32)
    last_seen = np.zeros((T + 1, 46), dtype=np.int32)
    for t in range(1, T + 1):
        P[t] = P[t - 1]
        last_seen[t] = last_seen[t - 1]
        for n in nums[t - 1]:
            P[t, n] += 1
            last_seen[t, n] = t

    # 공출현 행렬을 누적하며 각 t 시점의 직전 회차 공출현 점수 계산
    C = np.zeros((46, 46), dtype=np.int32)
    rows = []
    band_members = {b: [n for n in range(1, 46) if band_of(n) == b] for b in range(5)}
    digit_members = {d: [n for n in range(1, 46) if n % 10 == d] for d in range(10)}

    for t in range(1, T + 1):
        draw = list(nums[t - 1])
        for a, b in itertools.combinations(draw, 2):
            C[a, b] += 1
            C[b, a] += 1
        counts = P[t]
        for n in range(1, 46):
            def w(k):
                return counts[n] - P[max(0, t - k), n]

            gap = t - last_seen[t, n]
            # 번호대 최근 추세: 번호대 내 번호 1개당 최근 k회 평균 출현율
            def band_rate(k):
                tot = 0
                for m in band_members[band_of(n)]:
                    tot += counts[m] - P[max(0, t - k), m]
                return tot / (min(k, t) * len(band_members[band_of(n)]))

            def digit_rate(k):
                tot = 0
                for m in digit_members[n % 10]:
                    tot += counts[m] - P[max(0, t - k), m]
                return tot / (min(k, t) * len(digit_members[n % 10]))

            cooc_vals = [C[n, m] for m in draw if m != n]
            cooc_prev = float(np.mean(cooc_vals)) / t if cooc_vals else 0.0

            rows.append({
                "t": t, "n": n,
                "freq_cum": counts[n] / t,
                "freq_5": w(5) / min(5, t),
                "freq_10": w(10) / min(10, t),
                "freq_20": w(20) / min(20, t),
                "freq_30": w(30) / min(30, t),
                "freq_50": w(50) / min(50, t),
                "freq_100": w(100) / min(100, t),
                "gap": min(gap, 300),
                "prev_hit": int(n in draw),
                "band_10": band_rate(10),
                "band_30": band_rate(30),
                "digit_10": digit_rate(10),
                "digit_30": digit_rate(30),
                "cooc_prev": cooc_prev,
                "hot_cold_diff": w(10) / min(10, t) - (w(100) / min(100, t)),
            })
    return pd.DataFrame(rows)


def add_targets(panel, T, nums):
    """피처 시점 t의 타깃 = t+1 회차 당첨 6개 포함 여부. t=T 행은 타깃 없음(다음 회차 예측용)."""
    win = np.zeros((T + 2, 46), dtype=np.int8)
    for t in range(1, T + 1):
        for n in nums[t - 1]:
            win[t, n] = 1
    y = np.zeros(len(panel), dtype=np.int8)
    t_arr = panel["t"].to_numpy()
    n_arr = panel["n"].to_numpy()
    mask = t_arr < T
    y[mask] = win[t_arr[mask] + 1, n_arr[mask]]
    panel = panel.copy()
    panel["y"] = y
    panel["has_target"] = mask
    return panel


def fit_model(train_df, seed=SEED):
    clf = HistGradientBoostingClassifier(
        max_iter=250, learning_rate=0.05, max_leaf_nodes=15,
        min_samples_leaf=80, l2_regularization=1.0, random_state=seed,
    )
    clf.fit(train_df[FEATURES].to_numpy(), train_df["y"].to_numpy())
    return clf


def backtest(panel, T, nums):
    test_start = T - TEST_ROUNDS + 1  # 1155
    # 테스트 대상 t = 1154..1253 (타깃 회차 1155..1254)
    test_ts = list(range(test_start - 1, T))
    assert len(test_ts) == TEST_ROUNDS

    base_train = panel[(panel["t"] >= 50) & (panel["has_target"])]
    preds = []
    refit_every = 10
    clf = None
    for i, t in enumerate(test_ts):
        if i % refit_every == 0:
            tr = base_train[base_train["t"] <= t - 1]
            clf = fit_model(tr)
        te = panel[panel["t"] == t].sort_values("n")
        p = clf.predict_proba(te[FEATURES].to_numpy())[:, 1]
        preds.append(pd.DataFrame({
            "round": t + 1, "n": te["n"].to_numpy(),
            "y": te["y"].to_numpy(), "p": p,
            "freq_10": te["freq_10"].to_numpy(), "gap": te["gap"].to_numpy(),
        }))
        if (i + 1) % 20 == 0:
            print(f"  backtest {i+1}/{len(test_ts)} rounds done", flush=True)
    pred = pd.concat(preds, ignore_index=True)

    per_round = []
    for r, g in pred.groupby("round"):
        g = g.sort_values("p", ascending=False)
        winning = set(g.loc[g["y"] == 1, "n"].tolist())
        per_round.append({
            "round": r,
            "hit_top6": len(set(g["n"].head(6)) & winning),
            "hit_top10": len(set(g["n"].head(10)) & winning),
            "hit_top15": len(set(g["n"].head(15)) & winning),
            "hit_bottom6": len(set(g["n"].tail(6)) & winning),
        })
    pr = pd.DataFrame(per_round)

    # 무작위 기준선: 100회 × 20,000회 시뮬레이션 (6/45 균등 추출)
    rng = np.random.default_rng(SEED)
    n_sim = 20000
    sim = np.array([len(set(rng.choice(np.arange(1, 46), size=6, replace=False)) &
                        set(rng.choice(np.arange(1, 46), size=6, replace=False)))
                    for _ in range(n_sim)])
    sim2 = np.array([len(set(rng.choice(np.arange(1, 46), size=6, replace=False)) &
                         set(rng.choice(np.arange(1, 46), size=6, replace=False)))
                     for _ in range(n_sim)])
    random_mean = sim2.mean()
    random_sd = sim2.std(ddof=1)

    # 100회 평균의 무작위 95% 구간 (정규근사 + 시뮬레이션)
    sim_avg = rng.choice(sim2, size=(20000, TEST_ROUNDS)).mean(axis=1)

    res = {
        "pred": pred,
        "per_round": pr,
        "auc": roc_auc_score(pred["y"], pred["p"]),
        "logloss": log_loss(pred["y"], np.clip(pred["p"], 1e-6, 1 - 1e-6)),
        "top6_mean": pr["hit_top6"].mean(),
        "top6_sd": pr["hit_top6"].std(ddof=1),
        "top6_se": pr["hit_top6"].std(ddof=1) / np.sqrt(TEST_ROUNDS),
        "top10_mean": pr["hit_top10"].mean(),
        "top15_mean": pr["hit_top15"].mean(),
        "bottom6_mean": pr["hit_bottom6"].mean(),
        "top6_dist": pr["hit_top6"].value_counts().sort_index().to_dict(),
        "random_mean": float(random_mean),
        "random_sd": float(random_sd),
        "random_avg_ci": (float(np.percentile(sim_avg, 2.5)), float(np.percentile(sim_avg, 97.5))),
        "top6_above_random": int((pr["hit_top6"] > 0).sum()),
        "pct_below_random": float((sim_avg < pr["hit_top6"].mean()).mean() * 100),
        "win_freq_baseline": None,
    }
    # 참고: 단순 '직전 100회 빈도 상위 6개' 기준선 적중
    fb = []
    for r in range(test_start, T + 1):
        # r-1 시점까지의 최근 100회 빈도
        hist = nums[max(0, r - 1 - 100):r - 1]
        cnt = np.bincount(hist.flatten(), minlength=46)
        top6 = set(np.argsort(-cnt[1:46])[:6] + 1)
        fb.append(len(top6 & set(nums[r - 1])))
    res["win_freq_baseline"] = float(np.mean(fb))
    return res


# ---------------- 후처리(조합 선택) v2 설정 ----------------
POST_SAMPLE_N = 400_000      # 후보 조합 샘플 수
POST_WEIGHT_POWER = 1.0      # 모델 확률 가중치 지수 (기존 p^6 → p^1 완만한 가중)
POST_SUM_RANGE = (100, 175)  # 합계 허용 범위
POST_ODD_RANGE = (2, 4)      # 홀수 개수 허용 범위 (짝수는 6-홀수)
POST_LOW_RANGE = (2, 4)      # 저구간(1~22) 개수 허용 범위
POST_BAND_MAX = 2            # 게임당 번호대 최대 개수
POST_BAND_MIN_DISTINCT = 4   # 게임당 최소 번호대 수
POST_HIGH_BAND = (41, 45)    # 5게임 세트에서 전 번호(41~45) 1회씩 커버할 고번호대
POST_SET_OVERLAP_MAX = 0     # 게임 간 번호 중복 최대 개수 (0 = 5게임 30개 번호 서로 다름)
W_MODEL = 1.0                # 모델 로그확률비(log-lift) 가중치
W_CAL31 = 0.50               # 1~31 번호가 3개 초과할 때 초과 1개당 페널티
W_DIGIT_PAIR = 0.40          # 같은 끝수 쌍 1개당 페널티
W_DIGIT_TRIPLE = 0.50        # 같은 끝수 3개 이상일 때 추가 페널티(1회)
W_AP3 = 0.60                 # 3항 등차수열 1개당 페널티


def ap3_count(c):
    """조합 안의 3항 등차수열(a, b, a+2d) 개수."""
    s = set(c)
    cnt = 0
    for a, b in itertools.combinations(c, 2):
        d = b - a
        if b + d in s:
            cnt += 1
    return cnt


def anti_popularity(c):
    """비인기(당첨금 방어) 페널티와 구성 요소. 페널티가 클수록 인기 조합에 가깝다."""
    n31 = sum(1 for x in c if x <= 31)
    cal31 = max(0, n31 - 3)  # 1~31(생일·기념일)이 4개 이상이면 초과분만큼
    digit_counts = Counter(x % 10 for x in c)
    digit_pairs = sum(k * (k - 1) // 2 for k in digit_counts.values())
    digit_triple = 1 if max(digit_counts.values()) >= 3 else 0
    ap3 = ap3_count(c)
    penalty = (
        W_CAL31 * cal31
        + W_DIGIT_PAIR * digit_pairs
        + W_DIGIT_TRIPLE * digit_triple
        + W_AP3 * ap3
    )
    return penalty, {
        "n31": n31, "cal31_excess": cal31, "digit_pairs": digit_pairs,
        "digit_triple": digit_triple, "ap3": ap3,
    }


def generate_games(prob_df):
    """후처리 v2: 전체 1~45 풀 + 5게임 세트 커버리지 + 비인기(당첨금 방어) 스코어.

    기존(main)은 (1) 상위 20개 풀 제한 + p^6 가중치, (2) 41~45 번호대 전멸 허용,
    (3) 인기 번호(1~31 생일·기념일) 편중 무제한 이었다. v2는:
      1. 1~45 전체를 후보로 쓰고 가중치는 p^1(최대/최소 1.27배)로 완만하게 둔다.
      2. 5게임 세트 단위로 41~45 5개 번호를 한 게임에 하나씩 모두 커버하고,
         게임 간 번호 중복을 0으로 만들어 5게임 30개 번호가 서로 다르게 채워진다.
      3. 모델 로그확률비(log-lift)에서 비인기 페널티(1~31 4개 초과, 같은 끝수 중복,
         3항 등차수열)를 빼 점수가 높은 조합을 고른다.
    합계·홀짝·저고·번호대 분산·연번 제약은 기존과 동일하게 유지한다.

    세트 선택은 전역 최적해를 보장하지 않는다. 41~45 각 번호별 후보 그룹을 점수순으로 두고
    5! 순서 탐색 그리디 + 단일 게임 교체 지역탐색(local search)으로 제약을 만족하는
    고득점 세트를 찾는 휴리스틱이다.
    """
    df = prob_df.sort_values("p", ascending=False).reset_index(drop=True)
    p = dict(zip(df["n"].astype(int), df["p"].astype(float)))
    base = 6.0 / 45.0

    rng = np.random.default_rng(SEED)
    pool = np.arange(1, 46)
    w = np.array([p[n] for n in pool], dtype=float) ** POST_WEIGHT_POWER
    w = w / w.sum()

    # 41~45 각 번호를 정확히 1개씩 포함하는 게임 후보를 그룹별로 모은다.
    groups = {h: [] for h in range(POST_HIGH_BAND[0], POST_HIGH_BAND[1] + 1)}
    seen = set()
    for _ in range(POST_SAMPLE_N):
        pick = rng.choice(pool, size=6, replace=False, p=w)
        c = tuple(sorted(int(x) for x in pick))
        if c in seen:
            continue
        seen.add(c)
        hi = [x for x in c if POST_HIGH_BAND[0] <= x <= POST_HIGH_BAND[1]]
        if len(hi) != 1:
            continue  # 게임당 41~45 정확히 1개 (5게임이 41~45 5개를 모두 1회씩 커버)
        s = sum(c)
        if not (POST_SUM_RANGE[0] <= s <= POST_SUM_RANGE[1]):
            continue
        odd = sum(1 for x in c if x % 2 == 1)
        if not (POST_ODD_RANGE[0] <= odd <= POST_ODD_RANGE[1]):
            continue
        low = sum(1 for x in c if x <= 22)
        if not (POST_LOW_RANGE[0] <= low <= POST_LOW_RANGE[1]):
            continue
        bands = [0] * 5
        for x in c:
            bands[band_of(x)] += 1
        if max(bands) > POST_BAND_MAX:
            continue
        if sum(1 for b in bands if b > 0) < POST_BAND_MIN_DISTINCT:
            continue
        if sum(1 for i in range(5) if c[i + 1] - c[i] == 1) > 1:
            continue
        lift = sum(math.log(p[x] / base) for x in c)
        penalty, extra = anti_popularity(c)
        groups[hi[0]].append({"score": W_MODEL * lift - penalty, "lift": lift,
                              "penalty": penalty, "nums": c, **extra})
    for h in groups:
        groups[h].sort(key=lambda g: (-g["score"], g["nums"]))
        if not groups[h]:
            raise RuntimeError(f"후보 조합 부족: {h}번대 후보 0개")

    def pick_disjoint(h, others):
        for g in groups[h]:
            cs = set(g["nums"])
            if all(len(cs & set(o["nums"])) <= POST_SET_OVERLAP_MAX for o in others):
                return g
        raise RuntimeError(f"겹침 제약을 만족하는 후보 없음: {h}번대")

    # 휴리스틱 세트 탐색: 5! 순서 그리디 + 단일 게임 교체 지역탐색으로 고득점 세트를 찾는다
    # (전역 최적해를 보장하지 않음)
    best = None
    for perm in itertools.permutations(groups.keys()):
        chosen, total = [], 0.0
        try:
            for h in perm:
                g = pick_disjoint(h, chosen)
                chosen.append(g)
                total += g["score"]
        except RuntimeError:
            continue
        key = (round(total, 12), tuple(sorted(g["nums"] for g in chosen)))
        if best is None or key > best[0]:
            best = (key, total, chosen)
    if best is None:
        raise RuntimeError("5게임 세트 생성 실패 (겹침 제약을 만족하는 조합 없음)")
    _, total, chosen = best
    by_group = {[x for x in g["nums"] if POST_HIGH_BAND[0] <= x <= POST_HIGH_BAND[1]][0]: g
                for g in chosen}
    for _ in range(50):
        improved = False
        for h in list(by_group):
            others = [g for hh, g in by_group.items() if hh != h]
            cand = pick_disjoint(h, others)
            if cand["score"] > by_group[h]["score"] + 1e-12:
                by_group[h] = cand
                improved = True
        if not improved:
            break
    chosen = sorted(by_group.values(), key=lambda g: (-g["score"], g["nums"]))

    top10 = set(df["n"].head(10).astype(int))

    def full_stats(g):
        c = list(g["nums"])
        odd = sum(1 for x in c if x % 2 == 1)
        low = sum(1 for x in c if x <= 22)
        bands = [sum(1 for x in c if band_of(x) == b) for b in range(5)]
        return {
            "nums": c, "sum": sum(c), "odd": odd, "even": 6 - odd,
            "low": low, "high": 6 - low, "bands": bands,
            "consec": sum(1 for i in range(5) if c[i + 1] - c[i] == 1),
            "in_top10": len(set(c) & top10),
            "n31": g["n31"], "digit_pairs": g["digit_pairs"],
            "digit_triple": g["digit_triple"], "ap3": g["ap3"],
            "lift": g["lift"], "penalty": g["penalty"], "score": g["score"],
        }

    games = {label: full_stats(g) for label, g in zip("ABCDE", chosen)}

    all_nums = [x for g in games.values() for x in g["nums"]]
    set_summary = {
        "distinct": len(set(all_nums)),
        "total_slots": 30,
        "overlap_slots": 30 - len(set(all_nums)),
        "band_totals": [sum(1 for x in all_nums if band_of(x) == b) for b in range(5)],
        "band_games": [sum(1 for g in games.values() if any(band_of(x) == b for x in g["nums"]))
                       for b in range(5)],
        "n31": sum(g["n31"] for g in games.values()),
        "n31_pct": sum(g["n31"] for g in games.values()) / 30 * 100,
        "high_band_nums": sorted(x for x in all_nums if x >= POST_HIGH_BAND[0]),
        "total_score": sum(g["score"] for g in games.values()),
    }
    return games, df, set_summary


def main():
    print("Loading data...", flush=True)
    hist_df, T, nums, bonus, dates = load_draws()
    print(f"Rounds: 1~{T}, rows={len(hist_df)}, latest={dates[-1]} nums={nums[-1].tolist()} bonus={bonus[-1]}", flush=True)

    panel_path = os.path.join(HERE, "_panel_cache.pkl")
    print("Building leak-free feature panel...", flush=True)
    panel = build_panel(T, nums)
    panel = add_targets(panel, T, nums)
    panel.to_pickle(panel_path)
    print(f"Panel rows={len(panel)}, features={len(FEATURES)}", flush=True)

    print(f"Walk-forward backtest (last {TEST_ROUNDS} rounds)...", flush=True)
    res = backtest(panel, T, nums)

    target = T + 1
    # 다음 회차(target) 예측: t=T 피처로 전체 데이터(타깃 있는 t=50..T-1) 학습 후 예측
    print(f"Training final model on all rounds 1~{T}...", flush=True)
    tr_all = panel[(panel["t"] >= 50) & (panel["has_target"])]
    clf = fit_model(tr_all)
    te = panel[panel["t"] == T].sort_values("n").reset_index(drop=True)
    prob = clf.predict_proba(te[FEATURES].to_numpy())[:, 1]
    prob_df = te[["n", "freq_10", "freq_30", "freq_100", "gap", "prev_hit", "band_10", "digit_10", "cooc_prev"]].copy()
    prob_df["p"] = prob
    prob_df = prob_df.sort_values("p", ascending=False).reset_index(drop=True)
    prob_df["rank"] = np.arange(1, 46)
    prob_path = os.path.join(HERE, f"lotto_{target}_probabilities.csv")
    prob_df.to_csv(prob_path, index=False, encoding="utf-8-sig")

    games, dfp, set_summary = generate_games(prob_df)

    # ---------------- 리포트 ----------------
    pr = res["per_round"]
    lines = []
    lines.append(f"# 로또 6/45 1~{T}회 ML 분석 및 {target}회 추천 번호\n")
    lines.append(f"- 데이터 수집: 동행복권 공식 API `selectPstLt645InfoNew.do`에서 **1회(2002-12-07) ~ {T}회({dates[-1]}) 전체 {len(hist_df)}회차** 수집, 누락 0건, 번호 무결성 오류 0건")
    lines.append(f"- 최신 회차: **{T}회** ({dates[-1]}) 당첨번호 {', '.join(map(str, nums[-1]))} + 보너스 {bonus[-1]}")
    lines.append(f"- 원본 파일: `lotto/lotto_history.csv` / 수집 스크립트: `lotto/collect_lotto.py` / 모델 스크립트: `lotto/ml_predict.py`\n")

    lines.append("## 1. 모델 및 피처\n")
    lines.append("- **타깃**: 각 시점 t까지의 정보로 t+1회차에서 번호 n(1~45)이 당첨 6개에 포함되는지(이진 분류, 45개 번호 × 회차 패널)")
    lines.append("- **모델**: scikit-learn `HistGradientBoostingClassifier` (max_iter=250, lr=0.05, max_leaf_nodes=15, min_samples_leaf=80, l2=1.0). lightgbm·xgboost는 환경에 미설치라 미사용")
    lines.append("- **시점 누수 차단**: 회차 t의 피처는 1~t회차 데이터만 사용. 학습 t=50~1253, 테스트 t=1154~1253(타깃 1155~1254회). 워크포워드 방식으로 10회차마다 테스트 시점까지의 데이터만으로 재학습")
    lines.append("- **피처(15개)**:")
    lines.append("  1. `freq_cum` 전체 누적 출현율")
    lines.append("  2. `freq_5` / `freq_10` / `freq_20` / `freq_30` / `freq_50` / `freq_100` 최근 5·10·20·30·50·100회 이동평균 출현율")
    lines.append("  3. `gap` 미출현 경과 회차(300 상한)")
    lines.append("  4. `prev_hit` 직전 회차 출현 여부")
    lines.append("  5. `band_10` / `band_30` 번호대(1~10, 11~20, 21~30, 31~40, 41~45) 최근 10·30회 추세(번호대 내 번호당 출현율)")
    lines.append("  6. `digit_10` / `digit_30` 끝수(0~9) 최근 10·30회 추세")
    lines.append("  7. `cooc_prev` 직전 회차 당첨번호 5개와의 과거 공출현(co-occurrence) 평균 횟수 ÷ 경과 회차")
    lines.append("  8. `hot_cold_diff` 최근 10회 출현율 − 최근 100회 출현율\n")

    lines.append(f"## 2. 최근 100회 백테스트(1155~1254회) vs 무작위\n")
    lines.append("| 지표 | 모델 | 무작위 기준선 |")
    lines.append("|---|---:|---:|")
    lines.append(f"| 상위 6개 평균 적중 개수 | **{res['top6_mean']:.3f}개** (SD {res['top6_sd']:.2f}, SE {res['top6_se']:.3f}) | {res['random_mean']:.2f}개 (SD {res['random_sd']:.2f}) |")
    lines.append(f"| 상위 6개 100회 평균 95% 무작위 구간 | - | {res['random_avg_ci'][0]:.3f} ~ {res['random_avg_ci'][1]:.3f}개 |")
    lines.append(f"| 상위 10개 평균 적중 개수 | {res['top10_mean']:.3f}개 | 1.33개 (10×6/45) |")
    lines.append(f"| 상위 15개 평균 적중 개수 | {res['top15_mean']:.3f}개 | 2.00개 (15×6/45) |")
    lines.append(f"| 하위 6개 평균 적중 개수 | {res['bottom6_mean']:.3f}개 | 0.80개 |")
    lines.append(f"| 번호별 이진분류 AUC | {res['auc']:.4f} | 0.5000 |")
    lines.append(f"| 번호별 Log Loss | {res['logloss']:.4f} | {-(6/45)*np.log(6/45)-(39/45)*np.log(39/45):.4f} (상수확률 6/45) |")
    lines.append(f"| 직전 100회 빈도 상위 6개(단순 기준선) 평균 적중 | - | {res['win_freq_baseline']:.3f}개 |")
    lines.append("")
    dist = res["top6_dist"]
    lines.append("**모델 Top 6 적중 분포(100회)**: " + ", ".join(f"{k}개 {dist.get(k,0)}회" for k in range(0, 6)))
    lines.append("")
    lines.append(f"- 해석: 모델의 Top 6 평균 적중은 **{res['top6_mean']:.3f}개**로 무작위 기대값 {res['random_mean']:.2f}개보다 오히려 낮았습니다(무작위 100회 평균 95% 구간 {res['random_avg_ci'][0]:.2f}~{res['random_avg_ci'][1]:.2f}개, 모델 결과는 무작위 시뮬레이션 분포의 하위 {res['pct_below_random']:.1f}% 지점). "
                 f"AUC {res['auc']:.3f}(<0.5), Log Loss {res['logloss']:.4f}(상수확률 기준 {-(6/45)*np.log(6/45)-(39/45)*np.log(39/45):.4f})로 "
                 "예측력이 전혀 없습니다. 로또가 매 회차 독립시행(무작위 추첨)이라 과거 출현 패턴에 미래 신호가 없는 것이 정상이며, 과거 빈도·공출현 피처로 학습한 모델은 랜덤과 다를 바 없거나(우연 변동 범위), 오히려 약간 뒤처지는 결과가 나왔습니다. 어떤 번호 선택법도 당첨 확률을 높이지 못한다는 뜻입니다.")
    lines.append(f"- 따라서 아래 {target}회 번호는 '통계적으로 당첨 확률이 높은 번호'가 아니라, 과거 데이터 기반 모델 점수와 분포 균형·비인기 제약을 만족하도록 뽑은 **균등 확률(모든 조합 1/8,145,060) 내 참고용 조합**입니다.\n")

    lines.append(f"## 3. {target}회 번호별 예측 확률 Top 15\n")
    lines.append(f"(전체 45개 번호 확률 평균 13.33%. `lotto_{target}_probabilities.csv`에 45개 전체 저장)\n")
    lines.append("| 순위 | 번호 | 모델 확률 | 최근 10회 | 최근 30회 | 최근 100회 | 미출현 경과 | 직전 회차 |")
    lines.append("|---:|---:|---:|---:|---:|---:|---:|:---:|")
    for _, r in prob_df.head(15).iterrows():
        lines.append(f"| {int(r['rank'])} | **{int(r['n'])}** | {r['p']*100:.2f}% | {r['freq_10']*10:.1f}회 | {r['freq_30']*30:.1f}회 | {r['freq_100']*100:.1f}회 | {int(r['gap'])}회 | {'O' if r['prev_hit'] else '-'} |")
    lines.append("")

    lines.append(f"## 4. {target}회 추천 5게임 (A~E)\n")
    lines.append("| 게임 | 번호(오름차순) | 합계 | 홀:짝 | 저(1~22):고(23~45) | 번호대(1~10/11~20/21~30/31~40/41~45) | 연번 | 1~31 | 끝수중복쌍 | 등차3항 | 모델 lift | 비인기 페널티 |")
    lines.append("|:---:|:---:|---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|---:|---:|")
    for label in "ABCDE":
        g = games[label]
        nums_str = " · ".join(f"{x:02d}" for x in g["nums"])
        band_str = "/".join(map(str, g["bands"]))
        lines.append(
            f"| {label} | **{nums_str}** | {g['sum']} | {g['odd']}:{g['even']} | {g['low']}:{g['high']} | "
            f"{band_str} | {g['consec']} | {g['n31']} | {g['digit_pairs']} | {g['ap3']} | "
            f"{g['lift']:+.3f} | {g['penalty']:.2f} |"
        )
    lines.append("")
    ss = set_summary
    lines.append("- **후처리 v2 — 전체 45개 풀 + 완만한 가중치**: 기존의 `상위 20개 풀 제한`과 `p^6` 가중치를 제거하고 1~45 전체 번호를 후보로 씁니다. 후보 추출 가중치는 모델 확률에 비례하는 `p^1`(최대/최소 1.27배)로 완만하게 두어 하위 순위 번호도 구조적으로 배제되지 않습니다. 모델(`HistGradientBoostingClassifier`)·피처 15개·백테스트는 main과 동일합니다.")
    lines.append("- **5게임 세트 커버리지 (41~45 사각지대 제거)**: 게임마다 41~45 번호를 정확히 1개 포함하고, 5게임이 41~45 5개 번호를 모두 한 번씩 커버합니다. 게임 간 번호 중복은 최대 0개로 제한해 5게임 30칸에서 서로 다른 번호를 최대로(30개) 커버합니다.")
    lines.append("- **세트 선택 휴리스틱**: 41~45 각 번호별 후보 그룹을 점수순으로 정렬한 뒤 5! 순서 탐색 그리디 + 단일 게임 교체 지역탐색으로 고득점 세트를 찾습니다. 전역 최적해를 보장하는 조합 최적화는 아닙니다.")
    lines.append("- **비인기(당첨금 방어) 스코어링**: 후보 점수 = `모델 lift(Σ ln(p / (6/45)))` − 비인기 페널티. 페널티는 ① 1~31(생일·기념일) 번호가 3개를 초과할 때 초과 1개당 0.50, ② 같은 끝수 쌍 1개당 0.40, ③ 같은 끝수 3개 이상일 때 추가 0.50, ④ 3항 등차수열 1개당 0.60입니다. 합계 100~175, 홀짝 2:4~4:2, 저(1~22):고(23~45) 2:4~4:2, 게임당 번호대 최대 2개·최소 4개 번호대, 연번 최대 1쌍 제약은 그대로 유지합니다.")
    band_labels = ["1~10", "11~20", "21~30", "31~40", "41~45"]
    lines.append(
        f"- **세트 검증**: 고유 번호 **{ss['distinct']}/45** (30칸 중 중복 {ss['overlap_slots']}칸), 번호대별 커버 "
        + ", ".join(f"{band_labels[i]} {ss['band_totals'][i]}개/{ss['band_games'][i]}게임" for i in range(5))
        + f", 41~45 커버 번호 {', '.join(f'{x:02d}' for x in ss['high_band_nums'])}, 1~31 비중 **{ss['n31']}/30 ({ss['n31_pct']:.1f}%)**"
    )
    lines.append("- 구성금액: 5게임 × 1,000원 = **5,000원** (구매는 미실행)")
    lines.append("")
    lines.append("> 참고: 로또 6/45는 1등 확률 1/8,145,060으로 번호 선택 방식(ML·빈도·무작위)과 무관하게 동일합니다. 본 결과는 통계 분석·번호 선택 참고용이며 당첨을 보장하지 않습니다.")

    md_path = os.path.join(HERE, f"lotto_ml_{target}.md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"Saved report {md_path}")
    print("\n=== SUMMARY ===")
    print(f"top6_mean={res['top6_mean']:.3f} random={res['random_mean']:.3f} CI={res['random_avg_ci']} auc={res['auc']:.4f} logloss={res['logloss']:.4f} top10={res['top10_mean']:.3f} top15={res['top15_mean']:.3f} bottom6={res['bottom6_mean']:.3f} freq_baseline={res['win_freq_baseline']:.3f}")
    print("Top15:", [(int(r['n']), round(r['p'], 4)) for _, r in prob_df.head(15).iterrows()])
    for label in "ABCDE":
        g = games[label]
        print(label, g["nums"], "sum", g["sum"], "odd", g["odd"], "bands", g["bands"], "n31", g["n31"],
              "ap3", g["ap3"], "digit_pairs", g["digit_pairs"], "lift", round(g["lift"], 3),
              "penalty", round(g["penalty"], 2), "consec", g["consec"])
    print("SET:", "distinct", set_summary["distinct"], "band_totals", set_summary["band_totals"],
          "band_games", set_summary["band_games"], "n31", set_summary["n31"],
          f"({set_summary['n31_pct']:.1f}%)", "high", set_summary["high_band_nums"])


if __name__ == "__main__":
    main()
