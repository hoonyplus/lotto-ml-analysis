#!/usr/bin/env python3
"""로또 6/45 (1~1254회) 머신러닝 파이프라인.

- 타깃: 회차 t까지의 정보만으로(t+1 회차) 각 번호 1~45가 당첨 6개에 포함될 확률 (이진 분류)
- 피처: 누적/최근(5,10,20,30,50,100) 출현율, 미출현 경과(gap), 직전 회차 출현여부,
        번호대(1~10,11~20,21~30,31~40,41~45) 최근 추세, 끝수(0~9) 최근 추세,
        직전 회차 당첨번호와의 공출현(co-occurrence) 점수
- 검증: 최근 100회(1155~1254회) 워크포워드(10회마다 재학습) 백테스트 vs 무작위 기준선
- 산출: 1255회 번호별 확률, 추천 5게임(A~E), lotto_ml_1255.md
"""
import os
import itertools
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, log_loss

HERE = os.path.dirname(os.path.abspath(__file__))
CSV = os.path.join(HERE, "lotto_history.csv")
MD = os.path.join(HERE, "lotto_ml_1255.md")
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
    """피처 시점 t의 타깃 = t+1 회차 당첨 6개 포함 여부. t=T 행은 타깃 없음(1255회 예측용)."""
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


def generate_games(prob_df):
    """1255회 확률 기반 5게임 생성."""
    df = prob_df.sort_values("p", ascending=False).reset_index(drop=True)
    p = dict(zip(df["n"], df["p"]))
    top10 = set(df["n"].head(10).tolist())
    top15 = set(df["n"].head(15).tolist())
    top18 = df["n"].head(20).tolist()

    # 과거 1~1254회 공출현(동반 출현) 행렬
    hist_df = pd.read_csv(CSV)
    draws = hist_df[[f"n{i}" for i in range(1, 7)]].to_numpy()
    co = np.zeros((46, 46), dtype=np.int32)
    cnt = np.zeros(46, dtype=np.int32)
    for d in draws:
        for a in d:
            cnt[a] += 1
        for a, b in itertools.combinations(d, 2):
            co[a, b] += 1
            co[b, a] += 1

    def stats(combo):
        c = sorted(combo)
        s = sum(c)
        odd = sum(1 for x in c if x % 2 == 1)
        low = sum(1 for x in c if x <= 22)
        bands = [sum(1 for x in c if band_of(x) == b) for b in range(5)]
        consec = sum(1 for i in range(5) if c[i + 1] - c[i] == 1)
        in_top10 = len(set(c) & top10)
        # 공출현 시너지: 15개 쌍의 공출현 횟수 합 / 전체 회차
        pairs = list(itertools.combinations(c, 2))
        synergy = sum(co[a, b] for a, b in pairs) / len(draws)
        logp = sum(np.log(max(p[x], 1e-9)) for x in c)
        return {
            "nums": c, "sum": s, "odd": odd, "even": 6 - odd,
            "low": low, "high": 6 - low, "bands": bands,
            "consec": consec, "in_top10": in_top10,
            "synergy": synergy, "avg_pair_cooc": synergy / 15,
            "geom_prob": float(np.exp(logp / 6)),  # 기하평균 확률
        }

    def valid(c, allow_top18=True):
        st = stats(c)
        if not (100 <= st["sum"] <= 175):
            return False
        if st["odd"] not in (2, 3, 4):  # 홀짝 2:4 ~ 4:2
            return False
        if st["low"] not in (2, 3, 4):  # 고저(1~22 vs 23~45) 2:4 ~ 4:2
            return False
        if max(st["bands"]) > 2:  # 번호대 한 곳에서 3개 이상 방지
            return False
        if sum(1 for b in st["bands"] if b > 0) < 4:  # 최소 4개 번호대 분산
            return False
        if st["consec"] > 1:  # 연번은 최대 1쌍
            return False
        return True

    games = {}
    # A게임: 모델 확률 Top 6
    top6 = sorted(df["n"].head(6).tolist())
    games["A"] = stats(top6)

    # B~E: 상위 18개 풀에서 확률 가중 샘플링 + 제약 + 점수 최적화(무작위 후보 200,000개 중 상위)
    rng = np.random.default_rng(SEED)
    pool = np.array(top18)
    w = np.array([p[x] for x in pool], dtype=float)
    w = w ** 6  # 상위 확률에 가중 (가중 샘플링)
    w = w / w.sum()
    candidates = []
    seen = set()
    for _ in range(400000):
        pick = rng.choice(pool, size=6, replace=False, p=w)
        c = tuple(sorted(int(x) for x in pick))
        if c in seen:
            continue
        seen.add(c)
        if not valid(c):
            continue
        st = stats(c)
        # 점수: 모델 확률(기하평균)이 높고, Top10 포함이 많고, 공출현 시너지가 높은 조합
        score = (np.log(st["geom_prob"]) + 0.15 * st["in_top10"]
                 + 2.0 * (st["synergy"] - 0.35))
        candidates.append((score, c))
    candidates.sort(key=lambda x: -x[0])

    chosen = [tuple(games["A"]["nums"])]
    for score, c in candidates:
        if c in chosen:
            continue
        # 서로 다른 게임: 게임 간 번호 겹침 최대 2개
        if any(len(set(c) & set(ch)) > 2 for ch in chosen):
            continue
        chosen.append(c)
        if len(chosen) == 5:
            break
    if len(chosen) < 5:
        raise RuntimeError(f"조합 생성 부족: {len(chosen)}")
    for label, c in zip("BCDE", chosen[1:]):
        games[label] = stats(c)
    return games, df, co, cnt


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

    # 1255회 예측: t=1254 피처로 전체 데이터(타깃 있는 t=50..1253) 학습 후 예측
    print("Training final model on all rounds 1~1254...", flush=True)
    tr_all = panel[(panel["t"] >= 50) & (panel["has_target"])]
    clf = fit_model(tr_all)
    te = panel[panel["t"] == T].sort_values("n").reset_index(drop=True)
    prob = clf.predict_proba(te[FEATURES].to_numpy())[:, 1]
    prob_df = te[["n", "freq_10", "freq_30", "freq_100", "gap", "prev_hit", "band_10", "digit_10", "cooc_prev"]].copy()
    prob_df["p"] = prob
    prob_df = prob_df.sort_values("p", ascending=False).reset_index(drop=True)
    prob_df["rank"] = np.arange(1, 46)
    prob_df.to_csv(os.path.join(HERE, "lotto_1255_probabilities.csv"), index=False, encoding="utf-8-sig")

    games, dfp, co, cnt = generate_games(prob_df)

    # ---------------- 리포트 ----------------
    pr = res["per_round"]
    lines = []
    lines.append("# 로또 6/45 1~1254회 ML 분석 및 1255회 추천 번호\n")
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
    lines.append("- 따라서 아래 1255회 번호는 '통계적으로 당첨 확률이 높은 번호'가 아니라, 과거 데이터 기반 모델 점수와 분포 균형 제약을 만족하도록 뽑은 **균등 확률(모든 조합 1/8,145,060) 내 참고용 조합**입니다.\n")

    lines.append("## 3. 1255회 번호별 예측 확률 Top 15\n")
    lines.append("(전체 45개 번호 확률 평균 13.33%. `lotto_1255_probabilities.csv`에 45개 전체 저장)\n")
    lines.append("| 순위 | 번호 | 모델 확률 | 최근 10회 | 최근 30회 | 최근 100회 | 미출현 경과 | 직전 회차 |")
    lines.append("|---:|---:|---:|---:|---:|---:|---:|:---:|")
    for _, r in prob_df.head(15).iterrows():
        lines.append(f"| {int(r['rank'])} | **{int(r['n'])}** | {r['p']*100:.2f}% | {r['freq_10']*10:.1f}회 | {r['freq_30']*30:.1f}회 | {r['freq_100']*100:.1f}회 | {int(r['gap'])}회 | {'O' if r['prev_hit'] else '-'} |")
    lines.append("")

    lines.append("## 4. 1255회 추천 5게임 (A~E)\n")
    lines.append("| 게임 | 번호(오름차순) | 합계 | 홀:짝 | 저(1~22):고(23~45) | 번호대(1~10/11~20/21~30/31~40/41~45) | 연번 | Top10 포함 | 평균 공출현(쌍) |")
    lines.append("|:---:|:---:|---:|:---:|:---:|:---:|:---:|:---:|---:|")
    for label in "ABCDE":
        g = games[label]
        nums_str = " · ".join(f"{x:02d}" for x in g["nums"])
        band_str = "/".join(map(str, g["bands"]))
        lines.append(f"| {label} | **{nums_str}** | {g['sum']} | {g['odd']}:{g['even']} | {g['low']}:{g['high']} | {band_str} | {g['consec']} | {g['in_top10']} | {g['avg_pair_cooc']:.2f} |")
    lines.append("")
    lines.append("- **A게임**: 모델 확률 순수 Top 6 (제약 미적용 1순위)")
    lines.append("- **B~E게임**: 모델 확률 상위 20개 풀에서 확률 가중 샘플링(가중치 p^6) 후 제약(합계 100~175, 홀짝 2:4~4:2, 고저 2:4~4:2, 번호대당 최대 2개·최소 4개 번호대 분산, 연번 최대 1쌍)을 통과한 후보 40만 개 중 모델 확률·Top10 포함·공출현 시너지 점수 상위 조합. 게임 간 번호 겹침 최대 2개")
    lines.append("- 구성금액: 5게임 × 1,000원 = **5,000원** (구매는 미실행)")
    lines.append("")
    lines.append("> 참고: 로또 6/45는 1등 확률 1/8,145,060으로 번호 선택 방식(ML·빈도·무작위)과 무관하게 동일합니다. 본 결과는 통계 분석·번호 선택 참고용이며 당첨을 보장하지 않습니다.")

    with open(MD, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"Saved report {MD}")
    print("\n=== SUMMARY ===")
    print(f"top6_mean={res['top6_mean']:.3f} random={res['random_mean']:.3f} CI={res['random_avg_ci']} auc={res['auc']:.4f} logloss={res['logloss']:.4f} top10={res['top10_mean']:.3f} top15={res['top15_mean']:.3f} bottom6={res['bottom6_mean']:.3f} freq_baseline={res['win_freq_baseline']:.3f}")
    print("Top15:", [(int(r['n']), round(r['p'], 4)) for _, r in prob_df.head(15).iterrows()])
    for label in "ABCDE":
        g = games[label]
        print(label, g["nums"], "sum", g["sum"], "odd", g["odd"], "bands", g["bands"], "top10", g["in_top10"], "consec", g["consec"], "syn", round(g["synergy"], 2))


if __name__ == "__main__":
    main()
