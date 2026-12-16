import re
# 역 이름이 바뀐 곳. 같은 역을 하나로 이어 붙이려고 옛 이름 → 지금 이름
RENAME = {"뚝섬유원지": "자양", "당고개": "불암산", "지제": "평택지제", "청량리(지상)": "청량리", "청량리(지하)": "청량리"}

def norm_name(s):
    s = s.strip()
    if s in RENAME:
        return RENAME[s]
    s = re.sub(r"\(.*?\)", "", s).strip()
    s = re.sub(r"역$", "", s) if s not in ("서울역",) else s
    return RENAME.get(s, s)
