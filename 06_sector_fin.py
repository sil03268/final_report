# sector_fin.py - 방송과엔터테인먼트 업종 전체(약 58종목)로 공통질문 4개 + 재무제표질문 5개를 다시 돌린다.
# 입력: all.csv, fin_changes.csv (서버 홈).  실행: python3 06_sector_fin.py  -> sector_memo.md, sector_q5~q9 그림(png)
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
df = pd.read_csv(ALL, dtype={"code": str}, usecols=["date", "code", "name", "upjong", "price", "mktcap_eok", "shares", "volume"])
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



# ================= 업종 정의 =================
UP = "방송과엔터테인먼트"
SECT = [c for c in R.columns if sector.get(c) == UP]
REST = [c for c in R.columns if c not in SECT]
nm = df.dropna(subset=["name"]).groupby("code").name.last() if "name" in df else pd.Series(dtype=str)
D0 = dates[dates.searchsorted(START_FIN)]; ix2 = dates >= D0
R2 = R.loc[ix2]; cum2 = np.expm1(np.log1p(R2).sum()); cum2[R2.notna().sum() < 100] = np.nan
P(f"\n[업종] {UP}: 분석 대상 {len(SECT)}종목, 업종 밖 시장 {len(REST)}종목. 분석 시작 {D0.date()}, 끝 {END.date()}")
P("종목코드 → 이름: " + ", ".join(f"{c}={nm.get(c, '?')}" for c in SECT))
def lab(c): return c
def scat(ax, x, y, idx, xl, yl):
    ax.scatter(x, y, s=18)
    for c in idx: ax.annotate(c, (x[c], y[c]), fontsize=6)
    ax.set_xlabel(xl); ax.set_ylabel(yl)

# ===== 질문 5 =====
P("\n## 질문 5. 업종 안에서 영업이익률이 높은 종목이 수익률도 높았는가")
rev0, op0 = snap("rev", "Y2023.12", START_FIN), snap("op", "Y2023.12", START_FIN)
rev1, op1 = snap("rev", "Y2025.12", END), snap("op", "Y2025.12", END)
t5 = pd.DataFrame({"rev0": rev0, "op0": op0, "rev1": rev1, "op1": op1, "cum": cum2}).dropna()
t5 = t5[(t5.rev0 > 0) & (t5.rev1 > 0)]; t5["m0"], t5["m1"] = t5.op0 / t5.rev0, t5.op1 / t5.rev1; t5["dm"] = t5.m1 - t5.m0
t = t5.loc[[c for c in SECT if c in t5.index]]
P(f"업종 {len(SECT)}종목 중 시작·끝 연간 확정 매출·영업이익이 모두 있는 종목 {len(t)}개 (제외 {len(SECT) - len(t)}개: 실적표 없음/매출 0 이하)")
a, n_ = sp(t.m0, t.cum); P(f"  시작 이익률 vs 누적수익률 스피어만 {a:+.2f} (n={n_})")
b, n_ = sp(t.dm, t.cum); P(f"  이익률 변화 vs 누적수익률 스피어만 {b:+.2f} (n={n_})")
hi = t[t.m0 >= t.m0.median()]; up = t[t.dm > 0]; dn = t[t.dm <= 0]
P(f"  원래 높았던(중앙값 이상) {len(hi)}종목 평균 {hi.cum.mean():+.1%} 중앙값 {hi.cum.median():+.1%} | 이익률 올라간 {len(up)}종목 평균 {up.cum.mean():+.1%} | 내려간 {len(dn)}종목 평균 {dn.cum.mean():+.1%}")
tr = t5.loc[[c for c in t5.index if c in REST]]
P(f"  (비교) 시장 종목 {len(tr)}개: 시작 이익률 상관 {sp(tr.m0, tr.cum)[0]:+.2f}, 변화 상관 {sp(tr.dm, tr.cum)[0]:+.2f}")
fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
scat(ax[0], t.m0 * 100, t.cum * 100, t.index, "operating margin at start (%)", "cumulative return (%)"); ax[0].set_title(f"Q5 level (rho={a:+.2f}, n={len(t)})")
scat(ax[1], t.dm * 100, t.cum * 100, t.index, "margin change (%p)", "cumulative return (%)"); ax[1].set_title(f"Q5 change (rho={b:+.2f})")
for x_ in ax: x_.axhline(0, color="gray", lw=.5)
plt.tight_layout(); plt.savefig("sector_q5.png", dpi=130); plt.close()

# ===== 질문 6, 7 이벤트 =====
ev["s"] = ev.code.isin(SECT); es = ev[ev.s]
P(f"\n업종 실적 이벤트(추정치 있음) {len(es)}건 / 시장 {int((~ev.s).sum())}건; 이벤트가 있는 종목 {es.code.nunique()}개/{len(SECT)}개")
P("\n## 질문 6. 실적 발표(표 변경일) 뒤 반응")
ci = {c: j for j, c in enumerate(R.columns)}; X = EX.values
def carof(d_):
    cs, kp = [], []
    for r_ in d_.itertuples():
        i = dates.searchsorted(r_.date); j = ci.get(r_.code)
        if j is None or i - 10 < 0 or i + 10 >= len(dates): continue
        w = X[i - 10:i + 11, j]
        if np.isnan(w).sum() > 5: continue
        cs.append(np.nancumsum(w)); kp.append(r_.Index)
    return np.array(cs), d_.loc[kp]
ks = np.arange(-10, 11)
cg, eg = carof(es); cr_, er = carof(ev[~ev.s])
P(f"사용 이벤트: 업종 {len(eg)}건, 시장 {len(er)}건 (표 변경이 0~100일 밖이거나 창에 결측 5일 초과면 제외)")
fig, ax = plt.subplots(figsize=(8, 4.5))
if len(cg):
    P(f"  업종 전체 CAR(-1)={cg.mean(0)[9]:+.2%}, CAR(0)={cg.mean(0)[10]:+.2%}, CAR(10)={cg.mean(0)[-1]:+.2%}")
    P(f"  시장 전체 CAR(-1)={cr_.mean(0)[9]:+.2%}, CAR(0)={cr_.mean(0)[10]:+.2%}, CAR(10)={cr_.mean(0)[-1]:+.2%}")
    P("  반응 속도: 업종 CAR 변화량 중 k=0~2에서 일어난 비율 = " + f"{(cg.mean(0)[12] - cg.mean(0)[9]) / (cg.mean(0)[-1] - cg.mean(0)[9]) if cg.mean(0)[-1] != cg.mean(0)[9] else float('nan'):.0%}  (CAR(-1)→CAR(10) 기준)")
    gg = np.where(eg.s_a > 0.05, "beat", np.where(eg.s_a < -0.05, "miss", "inline"))
    ax.plot(ks, cg.mean(0) * 100, "k", lw=2, label=f"all (n={len(cg)})")
    for nm_, col in (("beat", "tab:green"), ("inline", "tab:gray"), ("miss", "tab:red")):
        m_ = gg == nm_
        if m_.sum() >= 5:
            P(f"  업종 {nm_}: n={int(m_.sum())}, CAR(-1)={cg[m_].mean(0)[9]:+.2%}, CAR(0)={cg[m_].mean(0)[10]:+.2%}, CAR(10)={cg[m_].mean(0)[-1]:+.2%}")
            ax.plot(ks, cg[m_].mean(0) * 100, color=col, label=f"{nm_} (n={int(m_.sum())})")
        else: P(f"  업종 {nm_}: n={int(m_.sum())} (5건 미만이라 평균 안 냄)")
    if (gg == "beat").sum() >= 5 and (gg == "miss").sum() >= 5:
        d_ = (cg[gg == "beat"].mean(0) - cg[gg == "beat"].mean(0)[9]) - (cg[gg == "miss"].mean(0) - cg[gg == "miss"].mean(0)[9])
        P(f"  beat-miss 차이(k=-1 기준) k=0 {d_[10]:+.2%}, k=3 {d_[13]:+.2%}, k=10 {d_[-1]:+.2%}")
        P(f"  beat-miss 차이(절대, k=-1 이전 포함) k=-1 {(cg[gg=='beat'].mean(0)[9]-cg[gg=='miss'].mean(0)[9]):+.2%}, k=10 {(cg[gg=='beat'].mean(0)[-1]-cg[gg=='miss'].mean(0)[-1]):+.2%}")
    ax.plot(ks, cr_.mean(0) * 100, "--", color="tab:blue", label="market")
ax.axvline(0, color="gray", ls=":"); ax.set_xlabel("trading days from table-change date"); ax.set_ylabel("cumulative excess return (%)"); ax.set_title("Q6: sector reaction around earnings table change"); ax.legend(fontsize=7); plt.tight_layout(); plt.savefig("sector_q6.png", dpi=130); plt.close()

P("\n## 질문 7. 추정 오차")
def errsum(d, tag):
    if len(d) == 0: P(f"  {tag}: 이벤트 없음"); return
    P(f"  {tag}: n={len(d)}, 절대오차(a) 중앙값 {d.s_a.abs().median():.1%}, 방향(a) 중앙값 {d.s_a.median():+.1%}, 실제<추정 {(d.act < d.e0).mean():.0%}, 절대오차(b) {d.s_b.abs().median():.1%}p, 방향(b) {d.s_b.median():+.1%}p")
errsum(es, "업종 전체"); errsum(ev[~ev.s], "시장(업종 밖)")
es = es.assign(bl=(es.act < es.e0).astype(float))
per = es.groupby("code").agg(n=("s_a", "size"), mae=("s_a", lambda x: x.abs().median()), med=("s_a", "median"), below=("bl", "mean"))
per["mae_b"] = es.groupby("code").s_b.apply(lambda x: x.abs().median())
per5 = per[per.n >= 3].sort_values("mae", ascending=False)
P(f"  종목별(이벤트 3건 이상 {len(per5)}종목, 절대오차(a) 큰 순; 이름=코드는 위 표 참조):")
for c, r in per5.iterrows(): P(f"    {c} {nm.get(c, '?')}: n={int(r.n)}, 절대오차(a) {r.mae:.1%}, 방향 {r.med:+.1%}, 실제<추정 {r.below:.0%}, 절대오차(b) {r.mae_b:.1%}p")
if len(per5) > 1: P(f"  종목 순위 상관 (a) vs (b): {sp(per5.mae, per5.mae_b)[0]:+.2f} (n={len(per5)})")
fu = es.dropna(subset=["e30", "e60", "e90"]); path = {}
for h in (90, 60, 30, 0):
    x = ((fu.act - fu[f"e{h}"]) / fu[f"e{h}"].abs()).replace([np.inf, -np.inf], np.nan); path[h] = x
    P(f"  발표 {h}일 전 추정 오차(업종): 중앙값 {x.median():+.1%}, 절대 중앙값 {x.abs().median():.1%} (n={len(fu)})")
rev_ = ((fu.e0 - fu.e90) / fu.e90.abs()).replace([np.inf, -np.inf], np.nan); P(f"  90일 전→직전 추정치 수정폭 중앙값 {rev_.median():+.1%}")
lo = (es.act < es.e0).mean(); from math import comb
nn = len(es); kk = int((es.act < es.e0).sum()); pv = sum(comb(nn, i) for i in range(kk, nn + 1)) / 2 ** nn if nn else np.nan
P(f"  쏠림: 실제<추정 {kk}/{nn} = {lo:.0%}, 동전 던지기(50%)라면 이 이상 나올 확률 {pv:.3f} (이벤트가 서로 독립이라는 가정)")
fig, ax = plt.subplots(1, 3, figsize=(14, 4.2))
if len(per5): ax[0].barh(per5.index[::-1], per5.mae[::-1] * 100); ax[0].set_xlabel("median |error| (% of estimate)"); ax[0].set_title("Q7 by stock"); ax[0].tick_params(labelsize=6)
ax[1].boxplot([path[h].dropna().clip(-3, 3) * 100 for h in (90, 60, 30, 0)], labels=["90d", "60d", "30d", "0d"], showfliers=False); ax[1].axhline(0, color="gray", lw=.5)
ax[1].set_xlabel("days before release"); ax[1].set_ylabel("(actual-estimate)/|estimate| (%)"); ax[1].set_title(f"Q7 revision path (n={len(fu)})")
ax[2].hist(es.s_a.clip(-2, 2) * 100, bins=40); ax[2].axvline(0, color="r"); ax[2].set_xlabel("error (%), clipped ±200"); ax[2].set_title(f"Q7 direction: below {lo:.0%}")
plt.tight_layout(); plt.savefig("sector_q7.png", dpi=130); plt.close()

# ===== 질문 8 =====
P("\n## 질문 8. 부채비율과 변동성")
d0 = snap("debt", "Y2023.12", START_FIN); sdv = R2.std() * np.sqrt(252)
mk2 = R2[REST].mean(axis=1); crash = mk2 <= mk2.quantile(0.10)
P(f"  급락일 = 업종 밖 시장 평균수익률 하위 10% ({int(crash.sum())}일, 임계 {mk2.quantile(.10):+.2%})")
q = pd.DataFrame({"debt": d0.reindex(SECT), "vol": sdv.reindex(SECT), "crash": R2.loc[crash.values, SECT].mean(), "normal": R2.loc[~crash.values, SECT].mean()}).dropna(subset=["debt", "vol"])
q = q[q.debt >= 0]
P(f"  부채비율·변동성이 모두 있는 업종 종목 {len(q)}개 / {len(SECT)}개")
rs, n_ = sp(q.debt, q.vol); P(f"  부채비율 vs 연환산 변동성 스피어만 {rs:+.2f} (n={n_})")
rd = q.drop(q.debt.idxmax()); P(f"  (대안) 부채비율 최댓값 1종목 제외 {sp(rd.debt, rd.vol)[0]:+.2f}")
q["tier"] = pd.qcut(q.debt.rank(method="first"), 3, labels=["low", "mid", "high"])
tt = q.groupby("tier", observed=True).agg(n=("debt", "size"), debt=("debt", "median"), vol=("vol", "median"), crash=("crash", "mean"), normal=("normal", "mean"))
for k_, r in tt.iterrows(): P(f"  부채비율 {k_} 3분위(n={int(r.n)}, 중앙값 {r.debt:.0f}%): 변동성 중앙값 {r.vol:.0%}, 급락일 평균 {r.crash:+.2%}, 보통일 평균 {r.normal:+.3%}")
P(f"  업종 전체 동일가중 변동성 {R2[SECT].mean(axis=1).std() * np.sqrt(252):.0%} vs 시장 {mk2.std() * np.sqrt(252):.0%}")
fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
scat(ax[0], q.debt, q.vol * 100, q.index, "debt ratio at start (%)", "annualized volatility (%)"); ax[0].set_title(f"Q8 debt vs volatility (rho={rs:+.2f}, n={len(q)})")
w_ = np.arange(3); ax[1].bar(w_ - .2, tt.crash * 100, .4, label="crash days"); ax[1].bar(w_ + .2, tt.normal * 100, .4, label="normal days")
ax[1].set_xticks(w_); ax[1].set_xticklabels([f"{k_} debt (n={int(n)})" for k_, n in zip(tt.index, tt.n)]); ax[1].set_ylabel("mean daily return (%)"); ax[1].legend(); ax[1].set_title("Q8 crash vs normal days by debt tercile")
plt.tight_layout(); plt.savefig("sector_q8.png", dpi=130); plt.close()

# ===== 질문 9 =====
P("\n## 질문 9. PBR<1 종목의 2년 반 뒤")
bps0, roe0 = snap("bps", "Y2023.12", START_FIN), snap("roe", "Y2023.12", START_FIN); bps1 = snap("bps", "Y2025.12", END)
p0 = PR.loc[D0]; lastp = PR.apply(lambda c: c.dropna().iloc[-1] if c.notna().any() else np.nan)
u = pd.DataFrame({"p0": p0, "bps0": bps0, "roe0": roe0, "bps1": bps1, "p1": lastp, "cum": cum2}).reindex(SECT)
P(f"  업종 {len(SECT)}종목 중 시작일 가격·수익률 있음 {int(u.p0.notna().sum() & u.cum.notna().sum()) if False else int((u.p0.notna() & u.cum.notna()).sum())}; BPS 없음 {int(u.bps0.isna().sum())}, BPS≤0 {int((u.bps0 <= 0).sum())} → 제외")
u = u.dropna(subset=["p0", "cum", "bps0"]); u = u[u.bps0 > 0]; u["pbr0"] = u.p0 / u.bps0; u["pbr1"] = u.p1 / u.bps1.where(u.bps1 > 0)
lowm = u.pbr0 < 1
P(f"  분석 {len(u)}종목, PBR<1: {int(lowm.sum())}종목 ({lowm.mean():.0%})")
a_, b_ = u[lowm], u[~lowm]
P(f"  PBR<1 평균 {a_.cum.mean():+.1%} 중앙값 {a_.cum.median():+.1%} (n={len(a_)}) | PBR≥1 평균 {b_.cum.mean():+.1%} 중앙값 {b_.cum.median():+.1%} (n={len(b_)})")
pos, neg = a_[a_.roe0 > 0], a_[a_.roe0 <= 0]
P(f"  저PBR 중 ROE>0: n={len(pos)} 평균 {pos.cum.mean():+.1%} 중앙값 {pos.cum.median():+.1%} | ROE≤0: n={len(neg)} 평균 {neg.cum.mean():+.1%} 중앙값 {neg.cum.median():+.1%} | ROE 없음 {int(a_.roe0.isna().sum())}")
res = a_[a_.pbr1 >= 1]; stay = a_[a_.pbr1 < 1]
P(f"  저PBR 해소(끝 PBR≥1): n={len(res)} 평균 {res.cum.mean():+.1%} | 그대로: n={len(stay)} 평균 {stay.cum.mean():+.1%} | 끝 PBR 없음 {int(a_.pbr1.isna().sum())}")
P("  주의: 해소는 주가가 올라서 생긴 결과일 수 있다(인과 아님). 끝 PBR = 마지막 가격 / 2025.12 BPS.")
P("  표(종목: PBR시작 → PBR끝, ROE, 수익률): " + "; ".join(f"{c} {r.pbr0:.2f}→{r.pbr1:.2f}, {r.roe0:.1f}%, {r.cum:+.0%}" for c, r in u.iterrows()))
fig, ax = plt.subplots(1, 3, figsize=(14, 4.2))
ax[0].bar(["PBR<1", "PBR>=1"], [lowm.sum(), (~lowm).sum()]); ax[0].set_title(f"Q9 count (low={lowm.mean():.0%})")
grp = [("lowPBR\nROE>0", pos.cum), ("lowPBR\nROE<=0", neg.cum), ("resolved", res.cum), ("stayed", stay.cum)]
ax[1].boxplot([g_.dropna() * 100 for _, g_ in grp], labels=[f"{k_}\nn={g_.notna().sum()}" for k_, g_ in grp], showfliers=False); ax[1].axhline(0, color="gray", lw=.5); ax[1].set_ylabel("cumulative return (%)"); ax[1].set_title("Q9 later return"); ax[1].tick_params(labelsize=7)
ax[2].scatter(u.pbr0.clip(0, 5), u.cum * 100, s=18); ax[2].axvline(1, color="r", ls=":"); ax[2].set_xlabel("PBR at start (clipped 5)"); ax[2].set_ylabel("cumulative return (%)"); ax[2].set_title("Q9 PBR vs return")
plt.tight_layout(); plt.savefig("sector_q9.png", dpi=130); plt.close()
open("sector_memo.md", "w", encoding="utf-8").write("```\n" + "\n".join(out) + "\n```\n"); print("\ndone: sector_memo.md, sector_q5~q9 png")
