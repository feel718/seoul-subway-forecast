"""분석 노트북(subway_forecast.ipynb)을 만든다.
실행(프로젝트 폴더에서): python scripts/build_notebook.py && jupyter nbconvert --execute --inplace --ExecutePreprocessor.timeout=-1 subway_forecast.ipynb
사전 준비: scripts/collect_subway.py, scripts/collect_weather.py → scripts/load_raw.py → scripts/build_dataset.py
"""
import nbformat as nbf
nb = nbf.v4.new_notebook(); C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: C.append(nbf.v4.new_code_cell(s.strip()))

md("""
# 서울 지하철, 역마다 내일 몇 명이 탈까
역별 하루 승차 인원을 7일 앞까지 맞히는 모델을 만들고, 같은 방법으로 "코로나 전 그대로였다면 지금 몇 명이 탔을까"도 계산해 봤습니다.

시작은 기사 한 줄이었습니다. 서울 지하철 승객이 코로나 전의 90% 언저리에서 몇 년째 안 올라온다는 얘기, 그리고 강남역 승차가 6년 새 크게 줄었다는 얘기.
그 사이 기본요금은 두 번 올랐고(2023년 10월 1,250→1,400원, 2025년 6월 1,400→1,550원) 기후동행카드도 나왔습니다.
"전체가 덜 돌아왔다"는 말은 많은데, 어느 역이 덜 돌아왔고 어느 역은 오히려 늘었는지는 잘 안 보여서 역 단위로 내려가 보기로 했습니다.

예측 모델은 두 군데에 씁니다.
1. 운영용: 역별 하루 승차를 7일 앞까지 예측. 흔히 쓰는 '지난주 같은 요일' 방식보다 얼마나 나은지.
2. 비교 기준용: 2017~2019년 자료로만 학습한 모델에 요즘 날짜(요일·공휴일·날씨)를 넣어 "코로나 전 그대로였다면"의 숫자를 만들고 실제와 비교.

순서: 데이터 → 10년 흐름 → 시간대 → 역 유형 → 예측 모델 → 어디서 틀리나·무엇을 보나 → 비 오는 날 → 회복률 → 요금 인상 → 정리
""")
code("""
import os, sys, json, warnings, numpy as np, pandas as pd, matplotlib.pyplot as plt, matplotlib as mpl
import lightgbm as lgb, shap
from sklearn.cluster import KMeans
warnings.filterwarnings('ignore')
ROOT = '../' if os.path.exists('../figures') else ''
sys.path.insert(0, ROOT + 'scripts')
from features import make_features, CAL_FEATS, WX_FEATS
from common import norm_name
mpl.rcParams.update({'font.family': 'NanumBarunGothic', 'axes.unicode_minus': False, 'figure.dpi': 110,
    'axes.spines.top': False, 'axes.spines.right': False, 'axes.edgecolor': '#c2c2c2', 'axes.labelcolor': '#666666',
    'xtick.color': '#666666', 'ytick.color': '#666666', 'axes.grid': True, 'grid.color': '#e7e7e7', 'grid.linewidth': .8,
    'axes.axisbelow': True, 'axes.titlesize': 13, 'axes.titleweight': 'bold', 'axes.titlelocation': 'left', 'legend.frameon': False})
INK, INK2, GRAY, LGRAY = '#191919', '#666666', '#9c9c9c', '#d4d4d4'
BLUE, ORANGE = '#257de0', '#f47230'
# 역 유형 색은 끝까지 고정
TYPE_ORDER = ['업무지구형', '주거형', '생활권 중심형', '번화가·여가형']
TYPE_COL = dict(zip(TYPE_ORDER, ['#257de0', '#00b894', '#f2a600', '#ee7fac']))
FIG, DATA, OUT = ROOT + 'figures/', ROOT + 'data/', ROOT + 'portfolio_data/'
os.makedirs(FIG, exist_ok=True); os.makedirs(OUT, exist_ok=True)
def save(fig, name): fig.savefig(FIG + name, dpi=160, bbox_inches='tight', facecolor='white')
ST = {}
panel = pd.read_parquet(DATA + 'panel.parquet'); cal = pd.read_parquet(DATA + 'calendar.parquet')
hourly = pd.read_parquet(DATA + 'hourly.parquet'); stations = pd.read_parquet(DATA + 'stations.parquet').set_index('st')
def complete(a, b, minmean=300):
    s = panel[panel.date.between(a, b)]; n = (pd.Timestamp(b) - pd.Timestamp(a)).days + 1
    c = s.groupby('st').agg(n=('date', 'nunique'), m=('board', 'mean'))
    return c[(c.n == n) & (c.m >= minmean)].index
""")

md("""
## 1. 데이터
| 자료 | 출처 | 쓴 것 |
|---|---|---|
| 지하철 호선별 역별 승하차 인원 (OA-12914) | 서울 열린데이터광장 | 일 단위, 2015-01 ~ 2026-11, 교통카드 기준 (약 257만 행) |
| 지하철 호선별 역별 시간대별 승하차 (OA-12252) | 서울 열린데이터광장 | 월 단위 × 시간대, 역 유형 나누기와 시간대 비교 |
| 역사마스터 (OA-21232) | 서울 열린데이터광장 | 역 좌표 |
| 지상(ASOS) 시간자료 (15057210) | 기상청, 공공데이터포털 | 서울(108) 기온·강수·적설 등 → 하루 단위로 묶음 |
| 공휴일 | python `holidays` (KR) | 대체·임시공휴일, 선거일, 2026년 노동절·제헌절까지 들어 있는 것 확인 |

정리하면서 걸렸던 것들:
- 파일마다 형식이 다릅니다. 2015~2022년은 연도 파일, 2023년부터는 월 파일인데 cp949와 UTF-8(BOM)이 섞여 있고, 어떤 달은 줄 끝에 빈 열이 하나 더 붙어 있어 판다스가 바로 못 읽었습니다. 헤더를 버리고 앞 5열만 읽는 식으로 정리했습니다(`load_raw.py`).
- 역 이름이 바뀝니다. '뚝섬유원지'→'자양', '당고개'→'불암산', '숙대입구(갈월)'→'숙대입구(서울시교육청)' 같은 식이라 괄호를 떼고, 바뀐 이름은 표로 이어 붙였습니다. 환승역은 호선별로 따로 나와서 역 이름 기준으로 합쳤습니다.
- 7호선 부천 구간 몇 역은 2023년 이후 날짜가 듬성듬성 빠져 있습니다. 그래서 분석마다 "그 기간에 하루도 안 빠지고, 하루 평균 300명 이상"인 역만 썼습니다.
""")
code("""
print(panel.shape, panel.st.nunique(), '개 역', panel.date.min().date(), '~', panel.date.max().date())
yr = panel.groupby(panel.date.dt.year).agg(board=('board', 'sum'), days=('date', 'nunique'))
yr['일평균(만명)'] = (yr.board / yr.days / 1e4).round(1)
print(yr)
ST['n_rows'] = int(panel.shape[0]); ST['n_stations'] = int(panel.st.nunique())
ST['daily_avg'] = yr['일평균(만명)'].to_dict()
""")

md("""
## 2. 10년 흐름: 어디까지 돌아왔나
평일과 쉬는 날을 나눠서 월별 하루 평균 승차를 그렸습니다. 같은 역 집합으로 비교해야 신규 노선 효과가 덜 섞이니까, 2017~2026년에 하루도 안 빠진 역만 더했습니다.
""")
code("""
S_long = complete('2017-01-01', '2026-11-30')
d = panel[panel.st.isin(S_long) & (panel.date >= '2017-01-01')].groupby('date').board.sum().rename('board').reset_index().merge(cal[['date', 'offday']], on='date')
m = d.groupby([d.date.dt.to_period('M'), 'offday']).board.mean().unstack() / 1e4
m.index = m.index.to_timestamp()
base19 = d[d.date.dt.year == 2019].groupby('offday').board.mean() / 1e4
fig, ax = plt.subplots(figsize=(11, 4.6))
ax.plot(m.index, m[0], color=BLUE, lw=2); ax.plot(m.index, m[1], color=ORANGE, lw=2)
for v, col in ((base19[0], BLUE), (base19[1], ORANGE)): ax.axhline(v, color=col, lw=1, ls=':', alpha=.8)
ax.text(m.index[-1], m[0].iloc[-1], '  평일', color=INK, va='center', fontsize=10)
ax.text(m.index[-1], m[1].iloc[-1], '  주말·공휴일', color=INK, va='center', fontsize=10)
ev = [('2020-02-23', '코로나 심각 단계'), ('2023-10-07', '요금 1,400원'), ('2024-01-27', '기후동행카드'), ('2025-06-28', '요금 1,550원')]
for x, lab in ev:
    ax.axvline(pd.Timestamp(x), color=GRAY, lw=1, ls='--'); ax.text(pd.Timestamp(x) + pd.Timedelta(days=12), 615, lab, fontsize=8.5, color=INK2, va='bottom', rotation=90)
ax.set_ylabel('하루 평균 승차 (만 명)'); ax.set_xlim(m.index[0], m.index[-1] + pd.Timedelta(days=200))
ax.set_title(f'같은 {len(S_long)}개 역 기준 월별 하루 평균 승차 (점선 = 2019년 평균)')
save(fig, 'fig1_trend.png'); plt.show()
y = d.groupby([d.date.dt.year, 'offday']).board.mean().unstack()
rec = (y / y.loc[2019] * 100).round(1)
print(rec)
ST['raw_recovery'] = {'weekday': rec[0].to_dict(), 'offday': rec[1].to_dict()}; ST['n_long'] = len(S_long)
""")

md("""
표의 0열이 평일, 1열이 주말·공휴일이고 2019년을 100으로 둔 값입니다. 다만 이건 날짜 구성(공휴일이 며칠인지, 비가 얼마나 왔는지)을 맞추지 않은 단순 비교라서, 8장에서 모델로 다시 계산합니다.
""")

md("""
## 3. 시간대: 무엇이 안 돌아왔나 (H5)
월 단위 시간대 자료로 2019년과 2025년 시간대별 승차를 비교했습니다.
""")
code("""
h = hourly[hourly.ym.dt.year.isin([2019, 2025])].groupby([hourly.ym.dt.year, 'hour']).board.sum().unstack(0)
h = h.loc[[5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,0]]
h['ratio'] = h[2025] / h[2019] * 100
fig, ax = plt.subplots(1, 2, figsize=(12, 4.3), gridspec_kw={'width_ratios': [1.4, 1]})
lab = [f'{x}시' for x in h.index]
x = np.arange(len(h))
ax[0].plot(x, h[2019] / 1e6, color=GRAY, lw=2, marker='o', ms=4); ax[0].plot(x, h[2025] / 1e6, color=BLUE, lw=2, marker='o', ms=4)
ax[0].text(x[13], h[2019].iloc[13] / 1e6, ' 2019', color=INK2, fontsize=10, va='bottom'); ax[0].text(x[12], h[2025].iloc[12] / 1e6, '2025 ', color=INK, fontsize=10, ha='right', va='bottom')
ax[0].set_xticks(x[::2]); ax[0].set_xticklabels(lab[::2]); ax[0].set_ylabel('연간 승차 (백만 명)'); ax[0].set_title('시간대별 연간 승차')
cols = [ORANGE if r < 85 else (BLUE if r >= 100 else LGRAY) for r in h.ratio]
ax[1].bar(x, h.ratio - 100, color=cols, width=.75, bottom=100)
ax[1].axhline(100, color=INK2, lw=1); ax[1].set_xticks(x[::2]); ax[1].set_xticklabels(lab[::2]); ax[1].set_ylim(60, 112)
ax[1].set_title('2025 / 2019 (%)')
for xi, r in zip(x, h.ratio):
    if r < 85 or r >= 100: ax[1].text(xi, r + (1 if r >= 100 else -1), f'{r:.0f}', ha='center', va='bottom' if r >= 100 else 'top', fontsize=8.5, color=INK2)
save(fig, 'fig2_hourly.png'); plt.show()
print(h.round(1))
night = h.loc[[22, 23, 0], [2019, 2025]].sum(); day = h.loc[list(range(7, 22)), [2019, 2025]].sum()
ST['hour_ratio'] = h.ratio.round(1).to_dict(); ST['night_ratio'] = round(night[2025] / night[2019] * 100, 1); ST['day_ratio'] = round(day[2025] / day[2019] * 100, 1)
print('22시~1시', ST['night_ratio'], '7~22시', ST['day_ratio'])
""")
md("""
제일 덜 돌아온 건 밤입니다. 22시 이후 승차는 2019년의 70%대에 머물러 있습니다. 재밌는 건 17시대는 오히려 2019년보다 많고 18~19시대가 줄었다는 점입니다. 퇴근이 한 시간쯤 당겨진 걸로 읽힙니다.
H5(심야가 가장 덜 회복)는 채택.
""")

md("""
## 4. 역 유형 나누기
역마다 사정이 너무 달라서 먼저 묶었습니다. 2025년 시간대별 승차·하차 비중(24+24개)과 '쉬는 날 승차 / 평일 승차' 비율을 넣고 K-평균으로 4개 그룹을 만들었습니다.
경마공원처럼 쉬는 날이 평일의 몇 배인 극단적인 역(쉬는 날 비율 2.5배 이상)은 미리 뺐습니다. k는 4~6을 돌려 봤는데 5부터는 거의 같은 역을 둘로 쪼개기만 해서 4로 정했습니다.

이름은 그룹 평균을 보고 붙였습니다.
- 아침 8시 하차 비중이 큰 그룹 → 업무지구형
- 아침 8시 승차 비중이 큰 그룹 → 주거형
- 쉬는 날이 평일보다 많은 그룹 → 번화가·여가형
- 나머지(아침에 타는 사람과 내리는 사람이 비슷) → 생활권 중심형
""")
code("""
h5 = hourly[hourly.ym.dt.year == 2025].groupby(['st', 'hour'])[['board', 'alight']].sum().unstack('hour')
h5 = h5[h5.sum(axis=1) > 300 * 365 * 2]
b, a = h5['board'], h5['alight']
X = pd.concat([b.div(b.sum(1), axis=0).add_prefix('b'), a.div(a.sum(1), axis=0).add_prefix('a')], axis=1).fillna(0)
dd = panel[panel.date.dt.year == 2025].merge(cal[['date', 'offday']], on='date')
wr = dd.groupby(['st', 'offday']).board.mean().unstack()
X = X.join((wr[1] / wr[0]).rename('offratio'), how='inner')
X = X[X.offratio < 2.5]
Xs = X.copy(); Xs['offratio'] *= 0.3   # 비율 하나가 48개 비중을 압도하지 않게
km = KMeans(4, n_init=20, random_state=0).fit(Xs)
X['k'] = km.labels_
g = X.groupby('k').agg(n=('offratio', 'size'), off=('offratio', 'mean'), b8=('b8', 'mean'), a8=('a8', 'mean'))
name = {}
name[g.a8.idxmax()] = '업무지구형'; name[g.b8.idxmax()] = '주거형'; name[g.off.idxmax()] = '번화가·여가형'
for k in g.index:
    if k not in name: name[k] = '생활권 중심형'
X['type'] = X.k.map(name)
print(X.groupby('type').agg(역수=('offratio', 'size'), 쉬는날비율=('offratio', 'mean'), 아침8시승차=('b8', 'mean'), 아침8시하차=('a8', 'mean')).round(3))
for t in TYPE_ORDER:
    top = wr.loc[X[X.type == t].index, 0].sort_values(ascending=False).index[:8].tolist()
    print(t, top)
types = X['type']
types.to_frame().to_parquet(DATA + 'station_types.parquet')
ST['type_n'] = types.value_counts().to_dict()
ST['type_examples'] = {t: wr.loc[X[X.type == t].index, 0].sort_values(ascending=False).index[:6].tolist() for t in TYPE_ORDER}
""")
code("""
fig, ax = plt.subplots(1, 2, figsize=(12.5, 5), gridspec_kw={'width_ratios': [1, 1.15]})
hrs = [5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23]
for t in TYPE_ORDER:
    sub = X[X.type == t]
    ax[0].plot(hrs, [sub[f'b{x}'].mean() * 100 for x in hrs], color=TYPE_COL[t], lw=2, label=f'{t} ({len(sub)})')
ax[0].set_xticks(hrs[::2]); ax[0].set_xticklabels([f'{x}시' for x in hrs[::2]]); ax[0].set_ylabel('하루 승차 중 비중 (%)')
ax[0].set_title('유형별 시간대 승차 비중 (2025)'); ax[0].legend(fontsize=9)
s = stations.join(types, how='inner').dropna(subset=['lat'])
s = s[(s.lat.between(37.42, 37.71)) & (s.lon.between(126.76, 127.19))]
for t in TYPE_ORDER:
    q = s[s.type == t]; ax[1].scatter(q.lon, q.lat, s=26, color=TYPE_COL[t], edgecolor='white', lw=.6, label=t)
for nm in ['강남', '여의도', '광화문', '홍대입구', '성수', '잠실', '가산디지털단지', '노원', '명동']:
    if nm in s.index: ax[1].annotate(nm, (s.loc[nm, 'lon'], s.loc[nm, 'lat']), xytext=(4, 3), textcoords='offset points', fontsize=8.5, color=INK)
ax[1].set_aspect(1.26); ax[1].set_xticks([]); ax[1].set_yticks([]); ax[1].grid(False)
for sp in ax[1].spines.values(): sp.set_visible(False)
ax[1].set_title('서울 안 역의 유형 (색은 왼쪽과 같음)')
save(fig, 'fig3_types.png'); plt.show()
""")

md("""
## 5. 운영 예측 모델: 7일 앞 역별 승차 (H1)
**문제 설정.** 날짜 d의 역별 승차를 맞히는데, 쓸 수 있는 과거 승차는 d-7일까지입니다. 그래서 오늘 기준으로 다음 7일 중 어느 날이든 같은 모델로 예측할 수 있습니다.

**기간.** 학습 2023-01 ~ 2024-12 / 검증 2025-01 ~ 12 / 시험 2026-01 ~ 11. 2022년 이전은 코로나 회복기라 뺐습니다.

**기준선.**
- 지난주 같은 요일: 실무에서 제일 흔한 방식
- 최근 4주 같은 요일 평균
- 보정 기준값: 오늘이 쉬는 날이면 최근 8주 쉬는 날 평균, 평일이면 최근 4주 같은 요일 중 평일이었던 날의 평균. 공휴일만 따로 처리한 '사람이 짤 법한' 규칙입니다.

**LightGBM.** 처음엔 승차 인원을 그대로 맞히게 했더니 큰 역(하루 10만 명)과 작은 역(수백 명)이 섞여 학습이 큰 역에 끌려갔습니다. 그래서 목표를 `log(실제 / 보정 기준값)`으로 바꿨습니다. 모델은 "기준값에서 몇 % 벗어날지"만 배우면 됩니다. 과거 값도 기준값 대비 로그 비율로 넣었습니다.
입력: 역(범주), 요일·공휴일·연휴 길이·연휴 앞뒤·끼인 날·명절·연말, 7·14·21·28·364일 전 승차, 지난주 같은 날이 쉬는 날이었는지, 최근 추세, 쉬는 날/평일 비율, 그리고 날씨.

날씨는 그날 실제 관측값을 넣었습니다. 즉 "예보가 정확했다면"을 가정한 것이라, 날씨를 아예 뺀 모델도 같이 돌려 날씨가 얼마나 보태는지 따로 봤습니다.
""")
code("""
f = make_features(panel, cal, '2023-01-01', '2026-11-30')
REL = ['lag7', 'lag14', 'lag21', 'lag28', 'lag364', 'dow4', 'dow4_clean', 'wd56', 'od56', 'roll28']
for c in REL: f['r_' + c] = np.log(f[c].clip(lower=1) / f.base)
f['y'] = np.log(f.board.clip(lower=1) / f.base)
f = f.merge(types.rename('type'), left_on='st', right_index=True, how='left')
f['type'] = f['type'].fillna('기타')
tr = f[f.date < '2025-01-01']; va = f[(f.date >= '2025-01-01') & (f.date < '2026-01-01')]; te = f[f.date >= '2026-01-01'].copy()
FEATS = ['st_cat'] + CAL_FEATS + ['lag7_off', 'lag364_off', 'trend', 'off_ratio', 'yoy'] + ['r_' + c for c in REL] + ['base']
print(f.st.nunique(), '개 역', len(tr), len(va), len(te))
def fit(feats):
    m = lgb.LGBMRegressor(n_estimators=4000, learning_rate=0.03, num_leaves=127, min_child_samples=50, subsample=0.8,
                          subsample_freq=1, colsample_bytree=0.8, objective='l1', verbose=-1, random_state=0)
    m.fit(tr[feats], tr.y, eval_set=[(va[feats], va.y)], callbacks=[lgb.early_stopping(100, verbose=False)])
    return m
m_nowx = fit(FEATS); m_wx = fit(FEATS + WX_FEATS)
for d in (va, te):
    d['p_lag7'] = d.lag7.fillna(d.base); d['p_dow4'] = d.dow4.fillna(d.base); d['p_base'] = d.base
    d['p_nowx'] = d.base * np.exp(m_nowx.predict(d[FEATS])); d['p_wx'] = d.base * np.exp(m_wx.predict(d[FEATS + WX_FEATS]))
P = {'p_lag7': '지난주 같은 요일', 'p_dow4': '4주 같은 요일 평균', 'p_base': '보정 기준값(규칙)', 'p_nowx': 'LightGBM (날씨 없이)', 'p_wx': 'LightGBM (날씨 포함)'}
def scores(d):
    return pd.DataFrame({v: {'MAE': (d[k] - d.board).abs().mean(), 'WAPE(%)': (d[k] - d.board).abs().sum() / d.board.sum() * 100} for k, v in P.items()}).T
res = pd.concat({'검증 2025': scores(va), '시험 2026': scores(te)}, axis=1).round(2)
print(res)
ST['metrics'] = {k: res[k].to_dict('index') for k in ['검증 2025', '시험 2026']}
ST['n_model_stations'] = int(f.st.nunique())
mt = res['시험 2026']['MAE']
ST['h1_gain_vs_lag7'] = round((1 - mt['LightGBM (날씨 포함)'] / mt['지난주 같은 요일']) * 100, 1)
ST['h1_gain_vs_rule'] = round((1 - mt['LightGBM (날씨 포함)'] / mt['보정 기준값(규칙)']) * 100, 1)
ST['wx_gain'] = round((1 - mt['LightGBM (날씨 포함)'] / mt['LightGBM (날씨 없이)']) * 100, 1)
print(ST['h1_gain_vs_lag7'], ST['h1_gain_vs_rule'], ST['wx_gain'])
""")
code("""
fig, ax = plt.subplots(figsize=(9, 3.8))
r = res['시험 2026'].iloc[::-1]
cols = [BLUE if 'LightGBM' in i else LGRAY for i in r.index]
ax.barh(r.index, r['MAE'], color=cols, height=.6)
for i, (v, w) in enumerate(zip(r['MAE'], r['WAPE(%)'])): ax.text(v + 15, i, f'{v:,.0f}명  (WAPE {w:.1f}%)', va='center', fontsize=9.5, color=INK2)
ax.set_xlim(0, r['MAE'].max() * 1.35); ax.set_xlabel('역·일 평균 절대오차 (명)')
ax.set_title(f"시험 기간(2026-01~11) {ST['n_model_stations']}개 역 예측 오차"); ax.grid(axis='y', visible=False)
save(fig, 'fig4_metrics.png'); plt.show()
""")

md("""
### 어떤 날에서 차이가 나나
평균은 평범한 평일이 대부분이라, 날짜를 쪼개서 봤습니다.
""")
code("""
def daykind(r):
    if r.seollal or r.chuseok: return '설·추석'
    if r.is_holiday: return '그 밖의 공휴일'
    if r.long_before or r.long_after or r.bridge: return '연휴 앞뒤·끼인 날'
    if r.after_off and r.lag7_off == 1: return '지난주 같은 날이 공휴일'
    if r.offday: return '주말'
    return '평범한 평일'
kinds = te[['seollal', 'chuseok', 'is_holiday', 'long_before', 'long_after', 'bridge', 'after_off', 'lag7_off', 'offday']].drop_duplicates()
kinds['kind'] = kinds.apply(daykind, axis=1)
te = te.merge(kinds, on=list(kinds.columns[:-1]), how='left')
te.loc[(te.kind == '평범한 평일') & (te.lag7_off == 1), 'kind'] = '지난주 같은 날이 공휴일'
KORD = ['평범한 평일', '주말', '지난주 같은 날이 공휴일', '연휴 앞뒤·끼인 날', '그 밖의 공휴일', '설·추석']
wk = te.groupby('kind').apply(lambda d: pd.Series({'일수': d.date.nunique(), **{P[k]: (d[k] - d.board).abs().sum() / d.board.sum() * 100 for k in ['p_lag7', 'p_base', 'p_wx']}})).reindex(KORD)
print(wk.round(1))
fig, ax = plt.subplots(figsize=(11, 4))
xx = np.arange(len(KORD)); w = .27
for j, (k, col) in enumerate([('지난주 같은 요일', LGRAY), ('보정 기준값(규칙)', GRAY), ('LightGBM (날씨 포함)', BLUE)]):
    ax.bar(xx + (j - 1) * w, wk[k], w * .9, color=col, label=k)
    if j == 2:
        for xi, v in zip(xx + (j - 1) * w, wk[k]): ax.text(xi, v + .4, f'{v:.1f}', ha='center', fontsize=8.5, color=INK2)
ax.set_xticks(xx); ax.set_xticklabels([f'{k}\\n({int(n)}일)' for k, n in zip(KORD, wk['일수'])], fontsize=9.5)
ax.set_ylabel('WAPE (%)'); ax.legend(fontsize=9); ax.set_title('날 종류별 오차 (시험 2026)')
save(fig, 'fig5_daykind.png'); plt.show()
ST['daykind'] = wk.round(2).to_dict('index')
""")
md("""
주말은 '보정 기준값' 규칙이 오히려 '지난주 같은 요일'보다 못합니다. 토요일·일요일·공휴일을 한데 섞어 평균을 낸 탓인데, 규칙을 짜다 보면 이런 구멍이 계속 생깁니다. 모델은 이걸 알아서 나눕니다.

평범한 평일에도 LightGBM이 낫지만, 차이가 정말 벌어지는 건 지난주 같은 날이 공휴일이었던 날과 연휴 앞뒤입니다. '지난주 같은 요일'은 지난주가 공휴일이면 이번 주를 그대로 반토막으로 예측해 버립니다.
규칙으로 공휴일을 따로 처리해도 연휴 앞뒤나 명절에서는 크게 틀립니다. H1(LightGBM이 지난주 같은 요일보다 20% 이상 오차 감소)은 채택.
""")
code("""
# 예시: 2026 추석 연휴 전후 세 역
win = te[(te.date >= '2026-09-07') & (te.date <= '2026-10-18')]
ex = ['강남', '잠실', '노원']
ex = [s for s in ex if s in win.st.unique()]
fig, ax = plt.subplots(1, len(ex), figsize=(13, 3.8), sharex=True)
for k, s in enumerate(ex):
    q = win[win.st == s].set_index('date')
    ax[k].plot(q.index, q.board / 1e3, color=INK, lw=1.8, label='실제')
    ax[k].plot(q.index, q.p_lag7 / 1e3, color=GRAY, lw=1.4, ls='--', label='지난주 같은 요일')
    ax[k].plot(q.index, q.p_wx / 1e3, color=BLUE, lw=1.8, label='LightGBM')
    ax[k].set_title(s, fontsize=12); ax[k].tick_params(axis='x', labelrotation=45, labelsize=8)
    ax[k].xaxis.set_major_formatter(mpl.dates.DateFormatter('%m/%d'))
ax[0].set_ylabel('하루 승차 (천 명)'); ax[0].legend(fontsize=8.5, loc='lower left')
fig.suptitle('2026년 추석 연휴(9/24~26) 앞뒤 예측', x=.01, ha='left', fontweight='bold', fontsize=13)
fig.tight_layout(); save(fig, 'fig6_example.png'); plt.show()
""")

md("""
## 6. 모델은 무엇을 보나 (SHAP)
날씨 포함 모델에서 시험 기간 8천 개를 뽑아 SHAP 값을 계산했습니다. 목표가 로그 비율이라 SHAP도 "기준값에서 몇 % 움직이게 했나"로 읽으면 됩니다.
""")
code("""
smp = te.sample(8000, random_state=0)
F2 = FEATS + WX_FEATS
sv = shap.TreeExplainer(m_wx).shap_values(smp[F2])
imp = pd.Series(np.abs(sv).mean(0), index=F2).sort_values(ascending=False)
NAME = {'off_run': '연휴 길이', 'offday': '쉬는 날 여부', 'r_lag7': '지난주 같은 날(비율)', 'lag7_off': '지난주 같은 날 쉬는 날?', 'dow': '요일',
        'st_cat': '역', 'doy': '연중 날짜', 'r_lag364': '1년 전 같은 날', 'rain_day': '낮 시간 강수량', 'rain_hours': '비 온 시간 수',
        'r_dow4': '4주 같은 요일', 'r_od56': '최근 쉬는 날 평균', 'r_wd56': '최근 평일 평균', 'off_ratio': '쉬는 날/평일 비율', 'is_holiday': '공휴일',
        'before_off': '쉬는 날 전날', 'after_off': '쉬는 날 다음날', 'long_before': '연휴 전날', 'long_after': '연휴 다음날', 'temp_max': '최고기온',
        'temp': '평균기온', 'temp_min': '최저기온', 'snow_depth': '적설', 'humid': '습도', 'wind': '풍속', 'rain': '하루 강수량', 'chuseok': '추석',
        'seollal': '설', 'r_roll28': '최근 28일 평균', 'trend': '최근 추세', 'yoy': '1년 전 대비', 'base': '기준값 크기', 'month': '월',
        'r_lag14': '2주 전', 'r_lag21': '3주 전', 'r_lag28': '4주 전', 'r_dow4_clean': '4주 같은 요일(평일만)', 'bridge': '끼인 날', 'year_end': '연말', 'lag364_off': '1년 전 쉬는 날?'}
top = imp.head(15)[::-1] * 100
wxset = set(WX_FEATS)
fig, ax = plt.subplots(figsize=(8.5, 5.2))
ax.barh([NAME.get(i, i) for i in top.index], top.values, color=[ORANGE if i in wxset else BLUE for i in top.index], height=.65)
ax.set_xlabel('평균 |SHAP| (기준값 대비 %p, 근사)'); ax.set_title('예측에 많이 쓰인 입력 상위 15 (주황 = 날씨)'); ax.grid(axis='y', visible=False)
save(fig, 'fig7_shap.png'); plt.show()
ST['shap_top'] = [[NAME.get(i, i), round(v * 100, 2)] for i, v in imp.head(12).items()]
print(ST['shap_top'])
""")

md("""
## 7. 비 오는 날, 누가 지하철을 덜 타나 (H2)
날씨를 뺀 모델의 예측을 "날씨가 평범했다면"의 값으로 두고, 실제가 그보다 몇 % 낮은지를 강수량 구간·역 유형별로 봤습니다(검증+시험 2025-01 ~ 2026-11). 강수량은 사람이 많이 움직이는 6~21시만 더한 값입니다.
""")
code("""
both = pd.concat([va, te])
both['rain_bin'] = pd.cut(both.rain_day, [-0.01, 0, 5, 20, 500], labels=['안 옴', '0~5mm', '5~20mm', '20mm 이상'])
both = both[both.snow_depth == 0]
def eff(d):
    return (d.board.sum() / d.p_nowx.sum() - 1) * 100
rt = both[both.type.isin(TYPE_ORDER)].groupby(['type', 'offday', 'rain_bin']).apply(eff).unstack('rain_bin')
dry = rt['안 옴']
rel = rt.sub(dry, axis=0).drop(columns='안 옴')     # 비 안 온 날의 오차를 0으로 맞춤
print(rel.round(1))
ndays = both.groupby(['offday', 'rain_bin']).date.nunique().unstack(); print(ndays)
fig, ax = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
bins = ['0~5mm', '5~20mm', '20mm 이상']; xx = np.arange(3); w = .2
for k, (off, title) in enumerate([(0, '평일'), (1, '주말·공휴일')]):
    for j, t in enumerate(TYPE_ORDER):
        v = rel.loc[(t, off), bins].values
        ax[k].bar(xx + (j - 1.5) * w, v, w * .9, color=TYPE_COL[t], label=t)
    ax[k].axhline(0, color=INK2, lw=1); ax[k].set_xticks(xx)
    ax[k].set_xticklabels([f'{b}\\n({int(ndays.loc[off, b])}일)' for b in bins]); ax[k].set_title(title)
ax[0].set_ylabel('날씨 뺀 예측 대비 실제 (%p)'); ax[1].legend(fontsize=9, loc='lower left')
fig.suptitle('비 온 양에 따른 승차 변화 (비 안 온 날 = 0)', x=.01, ha='left', fontweight='bold', fontsize=13)
fig.tight_layout(); save(fig, 'fig8_rain.png'); plt.show()
ST['rain_effect'] = {f'{t}|{"평일" if o == 0 else "쉬는날"}': rel.loc[(t, o)].round(1).to_dict() for t, o in rel.index}
""")
md("""
예상과 달랐습니다. 하루 20mm 넘게 오는 날, 평일엔 유형 상관없이 7~8% 줄고 쉬는 날엔 12~15% 줄어듭니다. 유형 사이 차이는 1~2%p라 크지 않습니다. 번화가·여가형이 조금 더 빠지긴 하지만, 표본(쉬는 날 20mm+ 8일)을 생각하면 의미를 두기 어렵습니다.
차이를 만드는 건 '어느 역이냐'보다 '평일이냐 쉬는 날이냐'였습니다. 5~20mm 구간에서 평일은 1~3% 빠지는데 쉬는 날은 8~10% 빠집니다. 쉬는 날 외출은 비 소식 하나로 취소되지만, 출근은 그렇지 않다는 얘기입니다.
업무지구형도 평일 큰비엔 7% 줄었는데, 그날 재택이나 휴가를 잡는 사람이 있다는 정도로 해석했습니다.
H2(유형마다 비 효과가 다르다)는 기각. 대신 평일과 쉬는 날의 차이가 2배 가까이 난다는 걸 얻었습니다.
""")

md("""
## 8. 코로나 전 그대로였다면: 역별 회복률 (H3)
2017~2019년 자료만으로 모델을 하나 더 만들었습니다. 입력은 역·요일·공휴일·연중 날짜·날씨뿐이고 과거 승차는 넣지 않습니다. 이 모델에 2025년 날짜를 넣으면 "2019년의 역별 수요가 그대로이고 달력과 날씨만 2025년"인 값이 나옵니다. 실제 / 이 값 = 회복률.

주의할 점: 그사이 새 노선이 생긴 역(예: 신림선, GTX-A 환승역)은 비교가 안 되니 뺐습니다. 노선이 안 바뀌었어도 옆에 새 노선이 생기거나 대단지가 들어온 역은 회복률이 과장될 수 있습니다.
""")
code("""
from load_raw import load_all
raw = pd.read_parquet(DATA + 'daily_raw.parquet'); raw['st'] = raw.station.map(norm_name)
L = raw[raw.date.dt.year.isin([2019, 2025])].groupby(['st', raw.date.dt.year]).line.agg(frozenset).unstack()
changed = set(L[L[2019] != L[2025]].index)
S3 = [s for s in complete('2017-01-01', '2019-12-31').intersection(complete('2025-01-01', '2026-11-30')) if s not in changed]
def prep(a, b):
    d = panel[panel.date.between(a, b) & panel.st.isin(S3)].merge(cal, on='date')
    d['st_cat'] = pd.Categorical(d.st, categories=sorted(S3)); return d
F3 = ['st_cat'] + CAL_FEATS + WX_FEATS
pre = prep('2017-01-01', '2019-12-31')
# 2019년을 떼어 놓고 한 번 검증
chk = lgb.LGBMRegressor(n_estimators=1500, learning_rate=0.05, num_leaves=127, min_child_samples=30, objective='poisson', verbose=-1, random_state=0)
chk.fit(pre[pre.date < '2019-01-01'][F3], pre[pre.date < '2019-01-01'].board)
h19 = pre[pre.date >= '2019-01-01']; p19 = chk.predict(h19[F3])
print('2019 떼어 놓고 검증: 전체 합계 실제/예측', round(h19.board.sum() / p19.sum() * 100, 1), '%, WAPE', round(np.abs(p19 - h19.board).sum() / h19.board.sum() * 100, 1), '%')
ST['cf_check'] = {'ratio': round(h19.board.sum() / p19.sum() * 100, 1), 'wape': round(np.abs(p19 - h19.board).sum() / h19.board.sum() * 100, 1)}
cf = lgb.LGBMRegressor(n_estimators=1500, learning_rate=0.05, num_leaves=127, min_child_samples=30, objective='poisson', verbose=-1, random_state=0)
cf.fit(pre[F3], pre.board)
yrs = {}
for y in [2022, 2023, 2024, 2025, 2026]:
    d = prep(f'{y}-01-01', f'{y}-12-31'); d['pred'] = cf.predict(d[F3])
    yrs[y] = round(d.board.sum() / d.pred.sum() * 100, 1)
    if y == 2025: d25 = d
print(len(S3), '개 역', yrs)
ST['cf_years'] = yrs; ST['n_cf'] = len(S3)
rec = d25.groupby('st')[['board', 'pred']].sum(); rec['rec'] = rec.board / rec.pred * 100
rec = rec.join(types.rename('type'), how='left')
bt = rec.groupby('type')[['board', 'pred']].sum(); bt = (bt.board / bt.pred * 100).reindex(TYPE_ORDER)
print(bt.round(1))
off = d25.groupby('offday')[['board', 'pred']].sum(); print('평일/쉬는날', (off.board / off.pred * 100).round(1).to_dict())
ST['cf_type'] = bt.round(1).to_dict(); ST['cf_offday'] = (off.board / off.pred * 100).round(1).to_dict()
""")
code("""
big = rec[rec.pred > 20000 * 365].sort_values('rec')   # 2019 기준 하루 2만 명 이상 큰 역
show = pd.concat([big.head(10), big.tail(10)])
fig, ax = plt.subplots(1, 2, figsize=(13, 5.6), gridspec_kw={'width_ratios': [1, 1.25]})
ax[0].barh(range(len(show)), show.rec - 100, left=100, color=[TYPE_COL.get(t, GRAY) for t in show.type], height=.7)
ax[0].set_yticks(range(len(show))); ax[0].set_yticklabels(show.index, fontsize=9.5); ax[0].axvline(100, color=INK2, lw=1)
for i, v in enumerate(show.rec): ax[0].text(v + (2 if v >= 100 else -2), i, f'{v:.0f}', va='center', ha='left' if v >= 100 else 'right', fontsize=8.5, color=INK2)
ax[0].set_xlabel('2025 회복률 (%)'); ax[0].set_title('큰 역(2019 하루 2만 명+) 중 덜/더 돌아온 10곳'); ax[0].grid(axis='y', visible=False)
ax[0].legend(handles=[mpl.patches.Patch(color=TYPE_COL[t], label=t) for t in TYPE_ORDER], fontsize=8.5, loc='lower right')
s = stations.join(rec, how='inner').dropna(subset=['lat'])
s = s[(s.lat.between(37.42, 37.71)) & (s.lon.between(126.76, 127.19))]
norm = mpl.colors.TwoSlopeNorm(vmin=70, vcenter=100, vmax=130)
cmap = mpl.colors.LinearSegmentedColormap.from_list('dv', ['#f47230', '#efefef', '#257de0'])
sc = ax[1].scatter(s.lon, s.lat, c=s.rec.clip(70, 130), cmap=cmap, norm=norm, s=np.sqrt(s.pred / 365) / 2.2, edgecolor='#999999', lw=.4)
for nm in ['강남', '여의도', '광화문', '홍대입구', '성수', '잠실', '명동', '신림', '마곡', '건대입구']:
    if nm in s.index: ax[1].annotate(nm, (s.loc[nm, 'lon'], s.loc[nm, 'lat']), xytext=(4, 3), textcoords='offset points', fontsize=8.5, color=INK)
ax[1].set_aspect(1.26); ax[1].set_xticks([]); ax[1].set_yticks([]); ax[1].grid(False)
for sp in ax[1].spines.values(): sp.set_visible(False)
cb = fig.colorbar(sc, ax=ax[1], shrink=.6, pad=.01); cb.set_label('회복률 (%)', color=INK2)
ax[1].set_title('서울 안 역별 회복률 (원 크기 = 2019 기준 승차)')
fig.tight_layout(); save(fig, 'fig9_recovery.png'); plt.show()
ST['rec_low'] = big.head(10).rec.round(1).to_dict(); ST['rec_high'] = big.tail(10).rec.round(1).to_dict()
ST['rec_named'] = rec.loc[[x for x in ['강남', '역삼', '선릉', '삼성', '여의도', '광화문', '시청', '을지로입구', '홍대입구', '명동', '잠실', '건대입구', '신림', '성수', '가산디지털단지'] if x in rec.index], 'rec'].round(1).to_dict()
print(ST['rec_named'])
""")
md("""
2019년을 떼어 놓고 검증했을 때 모델의 1년 합계는 실제와 1% 안쪽으로 맞았습니다(역·일 단위 WAPE 7.4%). 비교 기준으로 쓸 만하다고 판단했습니다.
이 기준으로 2025년 회복률은 95.2%, 2026년(1~11월)은 97.5%입니다. 단순 연간 비교(평일 94%, 쉬는 날 92%)보다 조금 높은데, 2025년에 공휴일이 많았던 걸 모델이 감안했기 때문입니다.

H3는 반만 맞았습니다. 회복률이 역마다 크게 갈리는 건 맞는데, 예상한 방향(오피스 역이 덜 돌아왔을 것)은 틀렸습니다. 업무지구형은 102%로 2019년보다 많고, 덜 돌아온 건 주거형(91%)과 번화가·여가형(93%)입니다.
출근은 돌아왔고, 동네에서 타는 사람과 저녁에 놀러 나가는 사람이 덜 돌아왔다고 보면 3장의 시간대 결과(17시 105%, 22시 이후 70%대)와도 맞습니다.

예외가 강남역입니다. 업무지구형인데 77%로 큰 역 중 하위권입니다. 강남역은 퇴근 뒤 저녁 약속으로 타는 비중이 큰 역이라 저녁·심야 감소를 그대로 맞은 걸로 봅니다. 반대로 성수(184%)는 원래 업무·공장 지역이던 곳이 놀러 가는 동네가 된 경우라 모델이 알 수 없는 변화입니다.
하위권에 부천·송내·부평·주안·상록수 같은 경기·인천 구간 역이 여럿 있는 것도 눈에 띕니다. 그사이 생긴 다른 길(광역버스, 새 노선)로 옮겨 갔을 수 있는데, 이 자료만으로는 확인할 수 없습니다.
""")

md("""
## 9. 요금 인상과 기후동행카드 (H4)
요금이 오른 날을 기준으로 앞 8주와 뒤 8주의 평일 하루 평균을 비교하고, 1년 전 같은 날짜 구간의 앞뒤 비율과 한 번 더 나눴습니다(계절 효과 제거). 같은 계산을 아무 일도 없던 날(가짜 기준일)에도 해서 이 정도 흔들림이 원래 있는지 같이 봤습니다.

처음엔 모델 잔차로 단절 시계열(ITS)을 돌렸는데, 가짜 기준일(2024-06-28)에서도 똑같이 +2.6%가 나와서 버렸습니다. 학습 구간 끝에서 모델이 과적합된 게 그대로 효과처럼 보인 겁니다.
""")
code("""
S4 = complete('2022-01-01', '2026-11-30')
tot = panel[panel.st.isin(S4)].groupby('date').board.sum().rename('board').reset_index().merge(cal, on='date')
reg = tot[(tot.offday == 0) & (tot.long_before == 0) & (tot.long_after == 0) & (tot.bridge == 0)]
def did(h):
    h = pd.Timestamp(h); out = []
    for yb in (0, 1):
        hh = h - pd.DateOffset(years=yb)
        pre = reg[(reg.date >= hh - pd.Timedelta(days=56)) & (reg.date < hh)].board.mean()
        post = reg[(reg.date >= hh) & (reg.date < hh + pd.Timedelta(days=56))].board.mean()
        out.append(post / pre)
    return (out[0] / out[1] - 1) * 100
EV = [('2023-10-07', '요금 1,250→1,400원', 'event'), ('2024-01-27', '기후동행카드 출시', 'event'), ('2025-06-28', '요금 1,400→1,550원', 'event'),
      ('2024-04-15', '가짜 기준일', 'placebo'), ('2024-06-28', '가짜 기준일', 'placebo'), ('2024-10-14', '가짜 기준일', 'placebo'),
      ('2025-03-17', '가짜 기준일', 'placebo'), ('2025-10-20', '가짜 기준일', 'placebo'), ('2026-04-13', '가짜 기준일', 'placebo')]
dv = pd.DataFrame([(d, l, k, did(d)) for d, l, k in EV], columns=['date', 'label', 'kind', 'effect'])
print(dv.round(2))
pl = dv[dv.kind == 'placebo'].effect
print('가짜 기준일 범위', pl.min().round(2), '~', pl.max().round(2))
fig, ax = plt.subplots(figsize=(10, 4.2))
short = {'요금 1,250→1,400원': '요금 인상\\n(1,400원)', '기후동행카드 출시': '기후동행\\n카드', '요금 1,400→1,550원': '요금 인상\\n(1,550원)', '가짜 기준일': '가짜\\n기준일'}
lab = [f"{r.date[2:]}\\n{short[r.label]}" for r in dv.itertuples()]
ax.bar(range(len(dv)), dv.effect, color=[BLUE if k == 'event' else LGRAY for k in dv.kind], width=.65)
ax.axhspan(pl.min(), pl.max(), color='#efefef', zorder=0); ax.axhline(0, color=INK2, lw=1)
for i, v in enumerate(dv.effect): ax.text(i, v + (.15 if v >= 0 else -.15), f'{v:+.1f}%', ha='center', va='bottom' if v >= 0 else 'top', fontsize=9, color=INK2)
ax.set_xticks(range(len(dv))); ax.set_xticklabels(lab, fontsize=8.5); ax.set_ylim(-2.5, 2.5)
ax.set_ylabel('앞뒤 8주 변화, 작년 대비 (%)'); ax.set_title('사건 전후 평일 승차 변화 (회색 띠 = 가짜 기준일 6개의 범위)', pad=12)
save(fig, 'fig10_fare.png'); plt.show()
ST['fare'] = dv.round(2).to_dict('records'); ST['placebo_range'] = [round(pl.min(), 2), round(pl.max(), 2)]
""")
md("""
세 사건 모두 가짜 기준일이 만드는 흔들림(−0.75% ~ +1.14%) 안이거나 그 경계에 있습니다. 2025년 인상은 오히려 +1.2%로, 줄기는커녕 작년보다 조금 더 탔습니다. 150원 인상으로 평일 지하철 승객이 눈에 띄게 줄었다는 증거는 이 자료로는 안 보입니다. H4는 채택.
2023년 인상은 1년 전(2022년 가을)이 코로나 회복기라 비교 기준 자체가 흔들려서, 숫자를 크게 믿지는 않습니다.
기후동행카드는 이미 타던 사람이 정기권으로 갈아타는 게 대부분이라 총량으로는 안 잡히는 게 자연스럽습니다. 버스→지하철 전환 같은 건 이 자료로 볼 수 없습니다.
""")

md("""
## 10. 정리
| 가설 | 결과 |
|---|---|
| H1 LightGBM이 지난주 같은 요일보다 오차 20%+ 감소 | 채택. 차이는 공휴일 다음 주·연휴 앞뒤·명절에서 크게 벌어짐 |
| H2 비 효과는 역 유형마다 다르고 여가형이 크다 | 기각. 유형 차이는 1~2%p, 대신 쉬는 날 감소가 평일의 2배 가까이 |
| H3 회복률 90% 안팎, 오피스 역이 낮다 | 반만 채택. 회복률은 갈리지만 업무지구형이 가장 높고 주거·여가형이 낮음 |
| H4 요금 인상 뒤 2% 이상 감소 없음 | 채택. 가짜 기준일 흔들림 범위 안 |
| H5 심야가 가장 덜 회복 | 채택. 22시 이후 70%대, 17시는 2019년보다 많음 |

한계
- 교통카드 기준이라 1회권·정기권 일부는 빠질 수 있고, 무임승차(65세 이상)도 카드 태그로 들어와 섞여 있습니다.
- 날씨는 실제 관측값을 넣었습니다. 실제 운영이라면 예보를 넣어야 하고, 그만큼 성능이 조금 떨어질 겁니다.
- 회복률은 "2019년 수요가 그대로였다면"이라는 가정 위의 숫자입니다. 주변 재개발·신규 노선 같은 변화는 모델이 모르는 것이라 개별 역 숫자는 참고만 해야 합니다.
- 요금 효과는 총량 비교라 정기권 전환, 버스와의 대체 같은 건 못 봅니다.
""")
code("""
with open(OUT + 'stats.json', 'w', encoding='utf-8') as fp: json.dump(ST, fp, ensure_ascii=False, indent=1, default=str)
print(json.dumps(ST, ensure_ascii=False, default=str)[:3000])
""")

nb['cells'] = C
nb['metadata']['kernelspec'] = {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'}
nbf.write(nb, 'subway_forecast.ipynb')
print('ok', len(C))
