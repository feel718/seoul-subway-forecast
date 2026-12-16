"""원자료 CSV를 하나로 읽는다. 파일마다 인코딩(cp949/utf-8 BOM)·따옴표·소수점 표기가 제각각이라 따로 처리."""
import pathlib, io, pandas as pd
RAW = pathlib.Path(__file__).resolve().parent.parent / "data" / "raw"

def read_one(p):
    b = p.read_bytes()
    for enc in ("utf-8-sig", "cp949"):
        try:
            txt = b.decode(enc); break
        except UnicodeDecodeError:
            continue
    else:
        txt = b.decode("cp949", errors="replace")
    # 중간에 열이 하나 더 붙은 줄이 섞여 있음 → 헤더 무시하고 앞 5열만
    df = pd.read_csv(io.StringIO(txt), dtype=str, header=None, skiprows=1,
                     names=["date", "line", "station", "board", "alight", "reg", "x1", "x2"], usecols=range(5), engine="python")
    return df

def load_all():
    files = sorted(RAW.glob("CARD_SUBWAY_MONTH_*.csv"))
    df = pd.concat([read_one(p) for p in files], ignore_index=True)
    df["date"] = pd.to_datetime(df["date"].str.strip(), format="%Y%m%d")
    for c in ["board", "alight"]:
        df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0).astype("int64")
    for c in ["line", "station"]:
        df[c] = df[c].str.strip()
    return df.drop_duplicates()

if __name__ == "__main__":
    df = load_all()
    print(df.shape, df.date.min(), df.date.max())
    print(df.groupby(df.date.dt.year).agg(rows=("board", "size"), board=("board", "sum"), days=("date", "nunique")))
    print(df.line.value_counts().to_string())
    df.to_parquet(RAW.parent / "daily_raw.parquet", index=False)
