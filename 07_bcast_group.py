# bcast.py - 방송과엔터테인먼트(방송·플랫폼) 그룹으로 공통질문 4개 + 재무제표질문 5개를 다시 돌린다.
# 입력: all.csv, fin_changes.csv (서버 홈).  실행: python3 07_bcast_group.py  -> bcast_memo.md, bcast_q2/q3/q6 그림(png)
# 그룹 정의: 핵심 4(CJ ENM, SBS, YTN, 스카이라이프) + 동종 5(티비씨, KNN, 한국경제TV, LG헬로비전, 씨씨에스) = 9종목
#   SBS콘텐츠허브는 63개 업종 목록에 없어 제외. 비교 기준: (1) 업종 전체(방송과엔터테인먼트) (2) 전체 시장(그룹 밖 모든 종목)
# 표본이 작아(종목 9개) 모든 숫자에 n을 같이 적는다. 5개 미만 표본의 평균은 참고용.
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

ALL, FIN = "all.csv", "fin_changes.csv"
START = pd.Timestamp("2024-03-27")
START_FIN = START + pd.Timedelta(days=19)   # 시작 시점에 알려진 재무값 기준일(2024-04-15)
MIN_SEC = 5                                  # 업종당 최소 종목 수
FINANCIAL = ["은행", "증권", "보험", "카드", "금융", "자산운용", "창업투자"]   # Q8에서 제외하는 업종 이름 조각
LABEL = {"rev": "매출액", "op": "영업이익", "roe": "ROE", "debt": "부채비율", "bps": "BPS"}  # fin_extract.py --test 로 확인
out = []
def P(*a):
    s = " ".join(str(x) for x in a); print(s); out.append(s)
def rk(s): return s.rank()
def sp(a, b):
    d = pd.concat([a, b], axis=1).dropna()
    return (d.iloc[:, 0].rank().corr(d.iloc[:, 1].rank()) if len(d) > 3 else np.nan), len(d)

# ---------------- 데이터 ----------------
df = pd.read_csv(ALL, dtype={"code": str}, usecols=["date", "code", "upjong", "price", "mktcap_eok", "shares", "volume"])
df["code"] = df.code.str.split("_").str[-1]
df["date"] = pd.to_datetime(df.date)
df = df.dropna(subset=["upjong", "price"]); df = df[df.price > 0]
df = df.drop_duplicates(["date", "code"], keep="last").sort_values(["code", "date"])
sector = df.groupby("code").upjong.last()          # 업종이 바뀐 종목은 가장 최근 업종으로 고정
g = df.groupby("code")
ret = g.price.pct_change()
gap = (df.date - g.date.shift()).dt.days
shr = g.shares.pct_change().abs()
excl = (gap > 10) | (shr >= 0.2) | (ret.abs() > 0.31)
P(f"[수익률 제외] 날짜공백>10일 {int((gap>10).sum())}, 주식수 20%+변동 {int((shr>=0.2).sum())}, |r|>31% {int((ret.abs()>0.31).sum())}")
ret[excl] = np.nan; df["ret"] = ret
PR = df.pivot(index="date", columns="code", values="price")
R = df.pivot(index="date", columns="code", values="ret")
MC = df.pivot(index="date", columns="code", values="mktcap_eok")
V = df.pivot(index="date", columns="code", values="volume")
dates = R.index; END = dates[-1]
mkt = R.mean(axis=1)                               # 시장 = 전 종목 동일가중 평균(공통질문 4와 같은 정의)
EX = R.sub(mkt, axis=0)
obs = R.notna().sum()
cum = np.expm1(np.log1p(R).sum()); cum[obs < 100] = np.nan   # 종목 누적수익률(제외된 날은 0으로 취급)
secs = sector.reindex(R.columns)
S_eq = R.T.groupby(secs).mean().T
S_cum_eq = np.expm1(np.log1p(S_eq).sum())
W = MC.shift(1).where(R.notna())
S_mc = (R * W).T.groupby(secs).sum().T / W.T.groupby(secs).sum().T
S_cum_mc = np.expm1(np.log1p(S_mc).sum())
S_cum_med = cum.groupby(secs).median()
P(f"기간 {dates[0].date()} ~ {END.date()}, 거래일 {len(dates)}, 종목 {R.shape[1]}")

fc = pd.read_csv(FIN, dtype={"code": str, "old": str, "new": str})
fc["date"] = pd.to_datetime(fc.date)
num = lambda s: pd.to_numeric(s.astype(str).str.replace(",", "").str.replace("%", ""), errors="coerce")
fc["oldn"], fc["newn"] = num(fc.old), num(fc.new)
fc["init"] = fc.init.astype(bool)

def mask(key):
    lab = LABEL[key]
    return (fc.item == lab) if key in ("rev", "op") else fc.item.str.startswith(lab)
def snap(key, period, asof):
    d = fc[mask(key) & (fc.period == period) & fc.newn.notna() & (fc.date <= asof)]
    return d.sort_values("date").groupby("code").newn.last()
def rho(a, b, tag):
    r, n = sp(a, b); P(f"  {tag}: 스피어만 상관 {r:+.2f} (n={n})"); return r

# ================= 이벤트(실적 발표일) 만들기 =================
op = fc[mask("op")]
isQ = op.period.str.startswith("Q"); isE = op.period.str.endswith("(E)")
ev = op[isQ & ~isE & op.old.isna() & ~op.init & op.newn.notna()][["code", "date", "period", "newn"]].rename(columns={"newn": "act"})
pend = pd.to_datetime(ev.period.str[1:] + ".01", format="%Y.%m.%d") + pd.offsets.MonthEnd(0)
lag = (ev.date - pend).dt.days
P(f"\n[발표일 이벤트] 분기 영업이익이 '추정→확정'으로 처음 나타난 (종목,날짜): {len(ev)}건; 분기말~표 변경 0~100일 밖 {int(((lag<0)|(lag>100)).sum())}건 제외")
ev = ev[(lag >= 0) & (lag <= 100)].copy()
E = op[isQ & isE & op.newn.notna()].sort_values("date")
hist = {k: (x.date.values, x.newn.values) for k, x in E.groupby(["code", "period"])}
def est_at(code, per, d, h):
    z_ = hist.get((code, per + "(E)"))
    if z_ is None: return np.nan
    i = np.searchsorted(z_[0], np.datetime64(d - pd.Timedelta(days=h)), side="right") - 1
    return z_[1][i] if i >= 0 else np.nan
for h in (0, 30, 60, 90):
    ev[f"e{h}"] = [est_at(c, p, d, h) for c, p, d in zip(ev.code, ev.period, ev.date)]
rv = fc[mask("rev") & fc.period.str.startswith("Q") & ~fc.period.str.endswith("(E)") & fc.old.isna() & ~fc.init & fc.newn.notna()]
ev = ev.merge(rv[["code", "period", "date", "newn"]].rename(columns={"newn": "rev"}), on=["code", "period", "date"], how="left")
ev = ev[ev.e0.notna() & (ev.e0 != 0)].copy()
ev["sec"] = ev.code.map(sector)
ev["s_a"] = (ev.act - ev.e0) / ev.e0.abs()                         # 정의(a): 추정치 대비 %
ev["s_b"] = np.where(ev.rev > 0, (ev.act - ev.e0) / ev.rev, np.nan)  # 정의(b): 매출액 대비 (이익률 %p 오차에 해당)
P(f"추정치가 있는 이벤트 {len(ev)}건 (확정 직전 마지막 추정치를 e0 로 사용)")


# ================= 그룹 정의 =================
UP = "방송과엔터테인먼트"
NAME = {"035760": "CJ ENM", "034120": "SBS", "040300": "YTN", "053210": "스카이라이프",
        "033830": "티비씨", "058400": "KNN", "039340": "한국경제TV", "037560": "LG헬로비전", "066790": "씨씨에스"}
CORE = ["035760", "034120", "040300", "053210"]
G = [c for c in NAME if c in R.columns]
P(f"\n[그룹] 9종목 중 데이터에 있는 종목 {len(G)}개: " + ", ".join(NAME[c] for c in G) + "  (없는 종목: " + (", ".join(NAME[c] for c in NAME if c not in R.columns) or "없음") + ")")
SECT = [c for c in R.columns if sector.get(c) == UP]
REST = [c for c in R.columns if c not in G]
P(f"업종 전체(분석 대상) {len(SECT)}종목, 그룹 밖 전체 시장 {len(REST)}종목")
D0 = dates[dates.searchsorted(START_FIN)]; ix2 = dates >= D0
R2 = R.loc[ix2]; cum2 = np.expm1(np.log1p(R2).sum()); cum2[R2.notna().sum() < 100] = np.nan
P(f"분석 시작일 {D0.date()} (대부분의 업종 정보가 4월 15일부터 있어서), 끝 {END.date()}")
gn = lambda c: NAME.get(c, c)
cumline = lambda s: np.expm1(np.log1p(s.fillna(0)).cumsum())

# ================= 공통질문 1: 시총 순위 =================
P("\n## 공통질문 1. 시가총액 순위는 2년 반 동안 얼마나 바뀌었는가 (그룹)")
rk0 = MC.loc[D0].rank(ascending=False); rk1 = MC.iloc[-1].rank(ascending=False)
P(f"전체 종목 중 시총 순위 ({D0.date()} → {END.date()}), 대상 종목 수 {int(MC.loc[D0].notna().sum())} → {int(MC.iloc[-1].notna().sum())}")
for c in G: P(f"  {gn(c)}: {rk0.get(c, np.nan):.0f}위 → {rk1.get(c, np.nan):.0f}위")
sh0 = MC.loc[D0, G].sum() / MC.loc[D0].sum(); sh1 = MC.iloc[-1][G].sum() / MC.iloc[-1].sum()
P(f"그룹 시총이 전체 시장 시총에서 차지하는 비중: {sh0:.3%} → {sh1:.3%}")
ms = MC.groupby(secs, axis=1).sum() if False else MC.T.groupby(secs).sum().T
r0s, r1s = ms.loc[D0].rank(ascending=False), ms.iloc[-1].rank(ascending=False)
P(f"'{UP}' 업종 합계 시총 순위(업종 {int(ms.loc[D0].notna().sum())}개 중): {r0s.get(UP, np.nan):.0f}위 → {r1s.get(UP, np.nan):.0f}위")

# ================= 공통질문 2: 수익률 =================
P("\n## 공통질문 2. 수익률 (그룹 vs 업종 전체 vs 시장)")
def eqc(cols): return cumline(R2[cols].mean(axis=1))
def mcc(cols):
    w = MC.shift(1).loc[ix2, cols].where(R2[cols].notna()); return cumline((R2[cols] * w).sum(axis=1) / w.sum(axis=1))
curves = {"group eq": eqc(G), "group mcap-w": mcc(G), f"sector({UP}) eq": eqc(SECT), "market(rest) eq": eqc(REST)}
for k, v in curves.items(): P(f"  {k}: 누적수익률 {v.iloc[-1]:+.1%}")
P(f"  그룹 종목 누적수익률 중앙값 {cum2[G].median():+.1%} (n={int(cum2[G].notna().sum())}), 시장 종목 중앙값 {cum2[REST].median():+.1%}")
for c in G: P(f"    {gn(c)}: {cum2.get(c, np.nan):+.1%}")
sc = R2.T.groupby(secs).agg(lambda x: np.nan).T if False else None
ssz = secs.value_counts()
okS = ssz[ssz >= MIN_SEC].index
sec_cum = {s: np.expm1(np.log1p(R2[[c for c in R.columns if secs[c] == s]].mean(axis=1).fillna(0)).sum()) for s in okS}
sec_cum = pd.Series(sec_cum).sort_values(ascending=False)
P(f"  업종(5종목 이상 {len(sec_cum)}개) 동일가중 누적수익률 순위에서 '{UP}': {list(sec_cum.index).index(UP) + 1}위 ({sec_cum[UP]:+.1%})" if UP in sec_cum.index else "  업종 순위 계산 불가")
fig, ax = plt.subplots(figsize=(8, 4.5))
for k, v in curves.items(): ax.plot(v.index, v.values * 100, label=k)
ax.set_ylabel("cumulative return (%)"); ax.set_title("Q2: broadcast/platform group vs sector vs market"); ax.legend(); plt.tight_layout(); plt.savefig("bcast_q2.png", dpi=130); plt.close()

# ================= 공통질문 3: 업종 내 동조 =================
P("\n## 공통질문 3. 종목들이 같이 움직이는가 (평균 쌍별 상관)")
def avgcorr(cols, rows=None):
    x = R2[cols] if rows is None else R2.loc[rows, cols]
    c = x.corr(min_periods=30).values; m = c[np.triu_indices_from(c, 1)]; return np.nanmean(m)
shock = (mkt.loc[ix2].abs() >= mkt.loc[ix2].abs().quantile(0.9))
shock_idx = shock.index[shock.values]; norm_idx = shock.index[~shock.values]
P(f"  그룹({len(G)}종목): 전체 {avgcorr(G):.2f}, 충격일 {avgcorr(G, shock_idx):.2f}, 보통일 {avgcorr(G, norm_idx):.2f}  (충격일 = 시장평균 수익률 절댓값 상위 10%, {len(shock_idx)}일)")
others = [s for s in okS if s != UP and ssz[s] >= 10]
oc = pd.Series({s: avgcorr([c for c in R.columns if secs[c] == s]) for s in others})
P(f"  다른 업종({len(oc)}개, 10종목 이상) 평균 상관: 중앙값 {oc.median():.2f}, 범위 {oc.min():.2f}~{oc.max():.2f}; 그룹 값은 이 중 {int((oc < avgcorr(G)).sum())}개보다 높음")
P(f"  핵심 4개끼리: 전체 {avgcorr([c for c in CORE if c in R.columns]):.2f}")
rolling = []
for i in range(60, len(R2), 5): rolling.append((R2.index[i], avgcorr(G, R2.index[i - 60:i])))
rl = pd.Series(dict(rolling)); P(f"  60일 이동 평균상관 범위 {rl.min():.2f}~{rl.max():.2f}")
fig, ax = plt.subplots(figsize=(8, 4)); ax.plot(rl.index, rl.values); ax.set_ylabel("mean pairwise correlation (60d)"); ax.set_title("Q3: broadcast/platform group correlation"); plt.tight_layout(); plt.savefig("bcast_q3.png", dpi=130); plt.close()

# ================= 공통질문 4: 거래량 급증 후 =================
P("\n## 공통질문 4. 거래량 급증 뒤 주가 (시장 대비 초과 로그수익률)")
PRv = PR.loc[ix2]; Vv = V.loc[ix2]; lp = np.log(PRv)
avg20 = Vv.shift(1).rolling(20, min_periods=15).mean(); tov = (PRv * Vv).shift(1).rolling(20, min_periods=15).mean()
fwd = {h: lp.shift(-h) - lp for h in (5, 10, 20)}; exc = {h: fwd[h].sub(fwd[h].mean(axis=1), axis=0) for h in fwd}
base_ok = (tov >= 1e8)
P("  조건: 직전 20일 평균 거래대금 1억원 이상 종목만, 급증 = 당일 거래량 ≥ 직전 20일 평균의 k배")
for k in (3, 5, 10):
    s = (Vv >= k * avg20) & base_ok
    for lab, cols in (("그룹", G), ("시장(그룹 밖)", REST)):
        sm = s[cols].values; line = []
        for h in (5, 10, 20):
            x = exc[h][cols].values[sm]; line.append(f"{h}일 {np.nanmean(x):+.2%}")
        P(f"  {k}배 {lab}: 사건 {int(sm.sum())}건 | " + " / ".join(line))
P("  (기준선) 모든 날 평균 초과수익률은 정의상 시장 평균이 0이므로 0에 가깝다. 그룹 기준선: " + " / ".join(f"{h}일 {np.nanmean(exc[h][G].values[base_ok[G].values]):+.2%}" for h in (5, 10, 20)))

# ================= 재무제표 질문 5: 이익률 vs 수익률 =================
P("\n## 질문 5. 영업이익률과 수익률")
rev0, op0 = snap("rev", "Y2023.12", START_FIN), snap("op", "Y2023.12", START_FIN)
rev1, op1 = snap("rev", "Y2025.12", END), snap("op", "Y2025.12", END)
t5 = pd.DataFrame({"rev0": rev0, "op0": op0, "rev1": rev1, "op1": op1, "cum": cum2}).dropna()
t5 = t5[(t5.rev0 > 0) & (t5.rev1 > 0)]; t5["m0"], t5["m1"] = t5.op0 / t5.rev0, t5.op1 / t5.rev1; t5["dm"] = t5.m1 - t5.m0
tg = t5.loc[[c for c in G if c in t5.index]]
P(f"그룹 중 시작·끝 연간 실적이 모두 있는 종목 {len(tg)}개 / {len(G)}개")
for c, r in tg.iterrows(): P(f"  {gn(c)}: 이익률 {r.m0:+.1%} → {r.m1:+.1%} ({r.dm * 100:+.1f}%p), 수익률 {r.cum:+.1%}")
trest = t5.loc[[c for c in t5.index if c not in G]]
P(f"그룹 합계 이익률(영업이익 합/매출 합) {tg.op0.sum() / tg.rev0.sum():+.1%} → {tg.op1.sum() / tg.rev1.sum():+.1%}; 시장 {trest.op0.sum() / trest.rev0.sum():+.1%} → {trest.op1.sum() / trest.rev1.sum():+.1%}")
P(f"그룹 종목 이익률 중앙값 {tg.m0.median():+.1%} → {tg.m1.median():+.1%}; 시장 종목 {trest.m0.median():+.1%} → {trest.m1.median():+.1%}")
r_, n_ = sp(tg.m0, tg.cum); P(f"그룹 안: 시작 이익률 vs 수익률 스피어만 {r_:+.2f} (n={n_}, 표본이 작아 |상관| 0.7 미만은 우연과 구분 어려움)")
r_, n_ = sp(tg.dm, tg.cum); P(f"그룹 안: 이익률 변화 vs 수익률 스피어만 {r_:+.2f} (n={n_})")
P(f"그룹 안 '원래 높았던(중앙값 이상)' 종목 평균 수익률 {tg[tg.m0 >= tg.m0.median()].cum.mean():+.1%} vs '이익률이 올라간' 종목 {tg[tg.dm > 0].cum.mean():+.1%} (n={int((tg.dm > 0).sum())}), 하락 종목 {tg[tg.dm <= 0].cum.mean():+.1%} (n={int((tg.dm <= 0).sum())})")

# ================= 질문 6~7: 실적 이벤트 =================
ev["g"] = ev.code.isin(G)
evg = ev[ev.g]
P(f"\n그룹 실적 이벤트(추정치 있음) {len(evg)}건 / 시장 전체 {len(ev)}건; 종목별: " + ", ".join(f"{gn(c)} {n}" for c, n in evg.code.value_counts().items()))
P("\n## 질문 6. 실적 발표 뒤 반응")
ci = {c: j for j, c in enumerate(R.columns)}; X = EX.values
def carof(df_):
    cs, kp = [], []
    for r_ in df_.itertuples():
        i = dates.searchsorted(r_.date); j = ci.get(r_.code)
        if j is None or i - 10 < 0 or i + 10 >= len(dates): continue
        w = X[i - 10:i + 11, j]
        if np.isnan(w).sum() > 5: continue
        cs.append(np.nancumsum(w)); kp.append(r_.Index)
    return np.array(cs), df_.loc[kp]
ks = np.arange(-10, 11)
cg, eg = carof(evg); cr_, er = carof(ev[~ev.g])
P(f"사용 이벤트: 그룹 {len(eg)}건, 시장 {len(er)}건")
if len(cg):
    P(f"  그룹 전체: CAR(-1)={cg.mean(0)[9]:+.2%}, CAR(0)={cg.mean(0)[10]:+.2%}, CAR(10)={cg.mean(0)[-1]:+.2%}")
    P(f"  시장 전체: CAR(-1)={cr_.mean(0)[9]:+.2%}, CAR(0)={cr_.mean(0)[10]:+.2%}, CAR(10)={cr_.mean(0)[-1]:+.2%}")
    gg = np.where(eg.s_a > 0.05, "beat", np.where(eg.s_a < -0.05, "miss", "inline"))
    for nm in ("beat", "inline", "miss"):
        m_ = gg == nm
        P(f"  그룹 {nm}: n={int(m_.sum())}" + (f", CAR(-1)={cg[m_].mean(0)[9]:+.2%}, CAR(0)={cg[m_].mean(0)[10]:+.2%}, CAR(10)={cg[m_].mean(0)[-1]:+.2%}" if m_.sum() >= 5 else " (5건 미만이라 평균을 내지 않음)"))
    if (gg == "beat").sum() >= 5 and (gg == "miss").sum() >= 5:
        sp_ = (cg[gg == "beat"].mean(0) - cg[gg == "beat"].mean(0)[9]) - (cg[gg == "miss"].mean(0) - cg[gg == "miss"].mean(0)[9])
        P(f"  beat-miss 차이(k=-1 기준) k=0 {sp_[10]:+.2%}, k=3 {sp_[13]:+.2%}, k=10 {sp_[-1]:+.2%}")
    fig, ax = plt.subplots(figsize=(8, 4.5)); ax.plot(ks, cg.mean(0) * 100, label=f"group (n={len(cg)})"); ax.plot(ks, cr_.mean(0) * 100, label="market")
    ax.axvline(0, color="gray", ls=":"); ax.set_xlabel("trading days from table-change date"); ax.set_ylabel("cumulative excess return (%)"); ax.set_title("Q6: group reaction"); ax.legend(); plt.tight_layout(); plt.savefig("bcast_q6.png", dpi=130); plt.close()
P("\n## 질문 7. 추정 오차")
def errsum(d, tag):
    if len(d) == 0: P(f"  {tag}: 이벤트 없음"); return
    P(f"  {tag}: n={len(d)}, 절대오차(a) 중앙값 {d.s_a.abs().median():.1%}, 방향(a) 중앙값 {d.s_a.median():+.1%}, 실제<추정 비율 {(d.act < d.e0).mean():.0%}, 절대오차(b) 중앙값 {d.s_b.abs().median():.1%}p, 방향(b) {d.s_b.median():+.1%}p")
errsum(evg, "그룹"); errsum(ev[ev.code.isin(SECT) & ~ev.g], f"업종 중 그룹 밖"); errsum(ev[~ev.g], "시장(그룹 밖)")
for c in G: errsum(ev[ev.code == c], "  " + gn(c))
fu = evg.dropna(subset=["e30", "e60", "e90"])
for h in (90, 60, 30, 0):
    x = ((fu.act - fu[f"e{h}"]) / fu[f"e{h}"].abs()).replace([np.inf, -np.inf], np.nan)
    P(f"  발표 {h}일 전 추정 오차(그룹): 중앙값 {x.median():+.1%}, 절대 중앙값 {x.abs().median():.1%} (n={len(fu)})")

# ================= 질문 8: 부채비율 =================
P("\n## 질문 8. 부채비율과 변동성")
d0 = snap("debt", "Y2023.12", START_FIN); sdv = (R2.std() * np.sqrt(252))
crash = mkt.loc[ix2] <= mkt.loc[ix2].quantile(0.10)
gdf = pd.DataFrame({"debt": d0.reindex(G), "vol": sdv.reindex(G), "crash": R2.loc[crash.values, G].mean(), "normal": R2.loc[~crash.values, G].mean()})
for c, r in gdf.iterrows(): P(f"  {gn(c)}: 부채비율 {r.debt:.0f}%, 연환산 변동성 {r.vol:.0%}, 급락일 평균 {r.crash:+.2%}, 보통일 평균 {r.normal:+.3%}")
rr = pd.DataFrame({"debt": d0, "vol": sdv}).dropna(); rr = rr[rr.debt >= 0]; rg = rr.loc[[c for c in rr.index if c in G]]; rrest = rr.loc[[c for c in rr.index if c not in G]]
P(f"그룹 부채비율 중앙값 {rg.debt.median():.0f}% (n={len(rg)}) vs 시장 종목 {rrest.debt.median():.0f}% (n={len(rrest)}); 변동성 중앙값 그룹 {rg.vol.median():.0%} vs 시장 {rrest.vol.median():.0%}")
r_, n_ = sp(rg.debt, rg.vol); P(f"그룹 안 부채비율 vs 변동성 스피어만 {r_:+.2f} (n={n_}, 표본이 작아 해석 주의)")
gs = R2[G].mean(axis=1); ms_ = R2[REST].mean(axis=1)
P(f"그룹(동일가중 일수익률) 급락일 평균 {gs[crash.values].mean():+.2%} vs 시장 {ms_[crash.values].mean():+.2%}; 보통일 {gs[~crash.values].mean():+.3%} vs {ms_[~crash.values].mean():+.3%}; 연환산 변동성 {gs.std() * np.sqrt(252):.0%} vs {ms_.std() * np.sqrt(252):.0%}")

# ================= 질문 9: PBR<1 =================
P("\n## 질문 9. PBR<1 종목의 2년 반 뒤")
bps0, roe0 = snap("bps", "Y2023.12", START_FIN), snap("roe", "Y2023.12", START_FIN); bps1 = snap("bps", "Y2025.12", END)
p0 = PR.loc[D0]; lastp = PR.apply(lambda c: c.dropna().iloc[-1] if c.notna().any() else np.nan); lastd = PR.apply(lambda c: c.last_valid_index())
u = pd.DataFrame({"p0": p0, "bps0": bps0, "roe0": roe0, "bps1": bps1, "p1": lastp, "cum": cum2, "last": lastd}).dropna(subset=["p0", "cum"])
u["pbr0"] = u.p0 / u.bps0.where(u.bps0 > 0); u["pbr1"] = u.p1 / u.bps1.where(u.bps1 > 0)
ug = u.loc[[c for c in G if c in u.index]]
for c, r in ug.iterrows(): P(f"  {gn(c)}: 시작 PBR {r.pbr0:.2f}, ROE {r.roe0:.1f}%, 끝 PBR {r.pbr1:.2f}, 수익률 {r.cum:+.1%}")
lo = ug[ug.pbr0 < 1]; hi = ug[ug.pbr0 >= 1]
P(f"그룹 PBR<1: {len(lo)}종목 (평균 {lo.cum.mean():+.1%}, 중앙값 {lo.cum.median():+.1%}), PBR≥1: {len(hi)}종목 (평균 {hi.cum.mean():+.1%}, 중앙값 {hi.cum.median():+.1%}); PBR 계산 불가 {len(G) - len(ug.dropna(subset=['pbr0']))}종목")
um = u.loc[[c for c in u.index if c not in G]].dropna(subset=["pbr0"])
P(f"시장 PBR<1 비율 {(um.pbr0 < 1).mean():.0%}, 그룹 {(ug.pbr0 < 1).mean():.0%}; 시장 저PBR 중앙값 {um[um.pbr0 < 1].cum.median():+.1%} vs 그 외 {um[um.pbr0 >= 1].cum.median():+.1%}")
P(f"그룹 저PBR 중 ROE>0: {int((lo.roe0 > 0).sum())}종목 (평균 {lo[lo.roe0 > 0].cum.mean():+.1%}), ROE≤0: {int((lo.roe0 <= 0).sum())}종목 (평균 {lo[lo.roe0 <= 0].cum.mean():+.1%})")
P(f"그룹 저PBR 해소(끝 PBR≥1) {int((lo.pbr1 >= 1).sum())}종목 / 그대로 {int((lo.pbr1 < 1).sum())}종목; 중간에 사라진 그룹 종목 {int((ug['last'] < END - pd.Timedelta(days=20)).sum())}개")

open("bcast_memo.md", "w", encoding="utf-8").write("\n".join(out))
P("\n끝: bcast_memo.md, bcast_q2.png, bcast_q3.png, bcast_q6.png")
