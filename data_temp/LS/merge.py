import pandas as pd

hist = pd.read_csv("ls_lot_history_261001_261031.csv", encoding="utf-8-sig")
lk   = pd.read_csv("ls_lot_history_oper_261001_261031.csv", encoding="utf-8-sig")

n0 = len(hist)
hist = hist.merge(lk, on=["MAT_ID", "FLOW", "OPER"], how="left")
assert len(hist) == n0, "키 중복으로 행이 늘어남: lookup 키 중복 확인 필요"

hist.to_csv("MWIPLOTHIS_261001_261006.csv", index=False, encoding="utf-8-sig")