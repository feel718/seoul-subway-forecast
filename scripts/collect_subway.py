"""서울시 지하철 역별 일별 승하차(OA-12914) 파일을 전부 받는다.
연도 파일(2015~2022)과 월 파일(2023-01~)이 섞여 있어서 목록(filelist.txt)대로 받음."""
import sys, time, pathlib, requests

RAW = pathlib.Path(__file__).resolve().parent.parent / "data" / "raw"
URL = "https://datafile.seoul.go.kr/bigfile/iot/inf/nio_download.do?&useCache=false"

def main():
    rows = [l.split() for l in (RAW / "filelist.txt").read_text().splitlines() if l.strip()]
    for name, seq in rows:
        out = RAW / name
        if out.exists() and out.stat().st_size > 10000:
            continue
        for attempt in range(4):
            try:
                r = requests.post(URL, data={"infId": "OA-12914", "seqNo": "", "seq": seq, "infSeq": "3"},
                                  headers={"Referer": "https://data.seoul.go.kr/"}, timeout=300)
                r.raise_for_status()
                out.write_bytes(r.content)
                print(name, len(r.content), flush=True)
                break
            except Exception as e:
                print("retry", name, e, file=sys.stderr)
                time.sleep(5)



def extra():
    """시간대별 승하차(월 단위, OA-12252)와 역 좌표(OA-21232)는 시트 전체 내려받기로 한 번에."""
    sheet = "https://datafile.seoul.go.kr/bigfile/iot/sheet/csv/download.do"
    for inf, name in [("OA-12252", "hourly_monthly.csv"), ("OA-21232", "station_master.csv")]:
        r = requests.post(sheet, data={"infId": inf, "srvType": "S", "serviceKind": "1", "infSeq": "1",
                                       "ssUserId": "SAMPLE_VIEW"}, headers={"Referer": "https://data.seoul.go.kr/"}, timeout=600)
        r.raise_for_status(); (RAW / name).write_bytes(r.content); print(name, len(r.content))


if __name__ == "__main__":
    main()
    extra()
