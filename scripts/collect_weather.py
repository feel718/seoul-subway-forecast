"""기상청 ASOS 시간자료(data.go.kr 15057210), 서울(108) 2016-01 ~ 2026-11 → 일 단위로 묶음.
일자료 서비스는 활용신청이 안 돼 있어서 시간자료를 받아 직접 합쳤다.
환경변수 DATA_GO_KR_KEY 필요. 한 번에 999행까지라 한 달씩 요청."""
import os, time, requests, pandas as pd
from concurrent.futures import ThreadPoolExecutor
KEY = os.environ["DATA_GO_KR_KEY"]
URL = "https://apis.data.go.kr/1360000/AsosHourlyInfoService/getWthrDataList"

def month(start):
    end = start + pd.offsets.MonthEnd(0)
    p = dict(serviceKey=KEY, pageNo=1, numOfRows=999, dataType="JSON", dataCd="ASOS", dateCd="HR",
             startDt=start.strftime("%Y%m%d"), startHh="00", endDt=end.strftime("%Y%m%d"), endHh="23", stnIds="108")
    for t in range(6):
        try:
            r = requests.get(URL, params=p, timeout=60)
            return r.json()["response"]["body"]["items"]["item"]
        except Exception:
            time.sleep(3 + 3 * t)
    raise RuntimeError(f"failed {start}")

months = pd.date_range("2016-01-01", "2026-11-01", freq="MS")
with ThreadPoolExecutor(8) as ex:
    rows = [it for items in ex.map(month, months) for it in items]
h = pd.DataFrame(rows)
keep = {"tm": "time", "ta": "temp", "rn": "rain", "hm": "humid", "ws": "wind", "dsnw": "snow_depth"}
h = h[list(keep)].rename(columns=keep)
h["time"] = pd.to_datetime(h["time"])
for c in ["temp", "rain", "humid", "wind", "snow_depth"]:
    h[c] = pd.to_numeric(h[c], errors="coerce")
h[["rain", "snow_depth"]] = h[["rain", "snow_depth"]].fillna(0)
h["date"] = h["time"].dt.normalize()
h["rain_day"] = h["rain"].where(h["time"].dt.hour.between(6, 21), 0)  # 사람들이 움직이는 시간대 비
d = h.groupby("date").agg(temp=("temp", "mean"), temp_min=("temp", "min"), temp_max=("temp", "max"),
                          rain=("rain", "sum"), rain_day=("rain_day", "sum"), rain_hours=("rain", lambda s: (s > 0).sum()),
                          snow_depth=("snow_depth", "max"), humid=("humid", "mean"), wind=("wind", "mean")).reset_index()
d.to_parquet("data/weather_daily.parquet", index=False)
print(d.shape, d.date.min(), d.date.max(), d.isna().sum().to_dict())
