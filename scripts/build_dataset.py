"""원자료 → 분석용 파일.
data/panel.parquet     역·일 승하차(호선 합산), 2015-01-01 ~ 2026-11-30
data/calendar.parquet  날짜별 달력·공휴일·날씨
data/hourly.parquet    역·월·시간대 승하차
data/stations.parquet  역 좌표, 호선 목록
"""
import sys, io, pathlib
import numpy as np, pandas as pd, holidays
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from common import norm_name
from load_raw import load_all

D = pathlib.Path(__file__).resolve().parent.parent / "data"

def panel():
    df = load_all()
    df["st"] = df["station"].map(norm_name)
    p = df.groupby(["date", "st"], as_index=False)[["board", "alight"]].sum()
    lines = df.groupby("st")["line"].agg(lambda s: "/".join(sorted(set(s)))).rename("lines")
    p.to_parquet(D / "panel.parquet", index=False)
    return p, lines

def calendar():
    days = pd.DataFrame({"date": pd.date_range("2015-01-01", "2026-12-31")})
    kr = holidays.KR(years=range(2015, 2027))
    days["holiday_name"] = days["date"].dt.date.map(lambda d: kr.get(d, ""))
    days["dow"] = days["date"].dt.dayofweek
    days["is_holiday"] = (days["holiday_name"] != "").astype(int)
    days["offday"] = ((days["dow"] >= 5) | (days["is_holiday"] == 1)).astype(int)
    # 쉬는 날이 며칠 이어지는 덩어리 안에 있는지, 그 앞뒤 평일인지
    grp = (days["offday"].diff() != 0).cumsum()
    days["off_run"] = days.groupby(grp)["offday"].transform("size") * days["offday"]
    days["before_off"] = ((days["offday"] == 0) & (days["offday"].shift(-1) == 1)).astype(int)
    days["after_off"] = ((days["offday"] == 0) & (days["offday"].shift(1) == 1)).astype(int)
    days["long_before"] = ((days["offday"] == 0) & (days["off_run"].shift(-1) >= 3)).astype(int)
    days["long_after"] = ((days["offday"] == 0) & (days["off_run"].shift(1) >= 3)).astype(int)
    hn = days["holiday_name"]
    days["seollal"] = hn.str.contains("설날").astype(int)
    days["chuseok"] = hn.str.contains("추석").astype(int)
    # 끼인 평일(앞뒤가 다 쉬는 날)
    days["bridge"] = ((days["offday"] == 0) & (days["offday"].shift(1) == 1) & (days["offday"].shift(-1) == 1)).astype(int)
    days["doy"] = days["date"].dt.dayofyear
    days["month"] = days["date"].dt.month
    # 연말(12/24~31)과 1월 초는 따로 표시
    days["year_end"] = ((days["month"] == 12) & (days["date"].dt.day >= 24)).astype(int)
    w = pd.read_parquet(D / "weather_daily.parquet")
    days = days.merge(w, on="date", how="left")
    days.to_parquet(D / "calendar.parquet", index=False)
    return days

def hourly():
    b = (D / "raw" / "hourly_monthly.csv").read_bytes()
    h = pd.read_csv(io.StringIO(b.decode("cp949", errors="replace")), dtype=str)
    h = h.rename(columns={"사용월": "ym", "호선명": "line", "지하철역": "station"})
    vc = [c for c in h.columns if "시-" in c]
    long = h.melt(id_vars=["ym", "line", "station"], value_vars=vc, var_name="col", value_name="n")
    long["hour"] = long["col"].str[:2].astype(int)
    long["kind"] = np.where(long["col"].str.contains("승차"), "board", "alight")
    long["n"] = pd.to_numeric(long["n"], errors="coerce").fillna(0)
    long["st"] = long["station"].map(norm_name)
    out = long.pivot_table(index=["ym", "st", "hour"], columns="kind", values="n", aggfunc="sum").reset_index()
    out["ym"] = pd.to_datetime(out["ym"], format="%Y%m")
    out.to_parquet(D / "hourly.parquet", index=False)
    return out

def stations(lines):
    m = pd.read_csv(D / "raw" / "station_master.csv", encoding="cp949")
    m["st"] = m["역사명"].astype(str).map(norm_name)
    xy = m.groupby("st")[["위도", "경도"]].mean().rename(columns={"위도": "lat", "경도": "lon"})
    s = lines.to_frame().join(xy, how="left").reset_index().rename(columns={"index": "st"})
    s.to_parquet(D / "stations.parquet", index=False)
    print("좌표 없는 역:", s[s.lat.isna()].st.tolist())
    return s

if __name__ == "__main__":
    p, lines = panel(); print("panel", p.shape)
    c = calendar(); print("calendar", c.shape)
    h = hourly(); print("hourly", h.shape, h.ym.min(), h.ym.max())
    s = stations(lines); print("stations", s.shape)
