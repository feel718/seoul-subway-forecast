"""운영 예측 모델용 특징. 모든 과거값은 7일 이상 전 것만 쓴다(7일 앞까지 예측 가능)."""
import numpy as np, pandas as pd

def make_features(panel, cal, start, end, min_mean=300):
    p = panel[(panel.date >= pd.Timestamp(start) - pd.Timedelta(days=400)) & (panel.date <= end)].copy()
    # 기간 안에 하루도 안 빠진 역만
    full = pd.date_range(start, end)
    cnt = p[p.date.between(full[0], full[-1])].groupby("st").date.nunique()
    mean = p[p.date.between(full[0], full[-1])].groupby("st").board.mean()
    keep = cnt[(cnt == len(full)) & (mean >= min_mean)].index
    p = p[p.st.isin(keep)]
    # 빈 날 채워서 시차 계산이 날짜 기준이 되게
    idx = pd.MultiIndex.from_product([keep, pd.date_range(p.date.min(), end)], names=["st", "date"])
    p = p.set_index(["st", "date"]).reindex(idx).reset_index().sort_values(["st", "date"])
    p = p.merge(cal[["date", "offday"]], on="date", how="left")
    g = p.groupby("st")["board"]
    for k in (7, 14, 21, 28, 364):
        p[f"lag{k}"] = g.shift(k)
    p["lag7_off"] = p.groupby("st")["offday"].shift(7)
    p["lag364_off"] = p.groupby("st")["offday"].shift(364)
    # 같은 요일 4주 평균(쉬는 날이었던 주는 빼고), 없으면 그냥 평균
    same = np.stack([p[f"lag{k}"].values for k in (7, 14, 21, 28)])
    offs = np.stack([p.groupby("st")["offday"].shift(k).values for k in (7, 14, 21, 28)])
    work = np.where(offs == 0, same, np.nan)
    with np.errstate(all="ignore"):
        p["dow4"] = np.nanmean(same, axis=0)
        p["dow4_clean"] = np.nanmean(work, axis=0)
    p["dow4_clean"] = p["dow4_clean"].fillna(p["dow4"])
    # 7일 전까지의 최근 평일 평균 / 쉬는 날 평균 (8주 창)
    b = p["board"]
    p["_wd"] = b.where(p.offday == 0); p["_od"] = b.where(p.offday == 1)
    for col, name in (("_wd", "wd56"), ("_od", "od56")):
        p[name] = p.groupby("st")[col].transform(lambda s: s.shift(7).rolling(56, min_periods=10).mean())
    p["roll28"] = p.groupby("st")["board"].transform(lambda s: s.shift(7).rolling(28, min_periods=20).mean())
    p["trend"] = p["roll28"] / p.groupby("st")["board"].transform(lambda s: s.shift(35).rolling(28, min_periods=20).mean())
    p["off_ratio"] = p["od56"] / p["wd56"]
    p["yoy"] = p["roll28"] / p.groupby("st")["board"].transform(lambda s: s.shift(371).rolling(28, min_periods=20).mean())
    p = p.drop(columns=["_wd", "_od", "offday"])
    p = p[p.date.between(full[0], full[-1])]
    p = p.merge(cal, on="date", how="left")
    # 기준값: 오늘이 쉬는 날이면 최근 쉬는 날 평균, 아니면 같은 요일 평일 평균
    p["base"] = np.where(p.offday == 1, p["od56"].fillna(p["dow4"]), p["dow4_clean"])
    p["base"] = p["base"].fillna(p["lag7"]).clip(lower=1)
    p["st_cat"] = p["st"].astype("category")
    return p

CAL_FEATS = ["dow", "offday", "is_holiday", "off_run", "before_off", "after_off", "long_before", "long_after",
             "seollal", "chuseok", "bridge", "doy", "month", "year_end"]
WX_FEATS = ["temp", "temp_min", "temp_max", "rain", "rain_day", "rain_hours", "snow_depth", "humid", "wind"]
LAG_FEATS = ["lag7", "lag14", "lag21", "lag28", "lag364", "lag7_off", "lag364_off", "dow4", "dow4_clean",
             "wd56", "od56", "roll28", "trend", "off_ratio", "yoy"]
