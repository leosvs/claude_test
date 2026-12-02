from common import *; from uplift_models import design
for s in ("train", "test"):
    c = ["row_id", "recency", "history", "mens", "womens", "newbie", "zip_code", "channel", "treatment"]
    d = pd.read_parquet(ROOT / f"data/processed/{s}.parquet", columns=c + (["visit", "conversion"] if s == "train" else []))
    d["log_history"] = np.log(d.history)
    design(d).assign(row_id=d.row_id, **({k: d[k] for k in ("treatment", "visit", "conversion")} if s == "train" else {})).to_csv(ROOT / f"data/processed/grf_{s}.csv", index=False)
