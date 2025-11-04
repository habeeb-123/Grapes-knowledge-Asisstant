import pandas as pd
import json
from pathlib import Path
 
DATA_DIR = Path("data")
TRIPLE_FILE = DATA_DIR / "/home/syedaiml/new_task_1/grapes_triples.csv"
OUT_FILE = DATA_DIR / "relations.json"
 
def main():
    df = pd.read_csv(TRIPLE_FILE)
 
    # Normalize column names
    df.columns = [c.lower().strip() for c in df.columns]
 
    # Rename predicate → relation
    if "predicate" in df.columns and "relation" not in df.columns:
        df = df.rename(columns={"predicate": "relation"})
 
    # If source is missing, create it
    if "source" not in df.columns:
        df["source"] = "grapes_dataset"
 
    # Check final required columns
    required = {"subject", "relation", "object", "source"}
    if not required.issubset(df.columns):
        raise ValueError(f"CSV must contain columns: {required}\nFound: {df.columns.tolist()}")
 
    relations = []
    for _, row in df.iterrows():
        s = str(row["subject"]).strip()
        r = str(row["relation"]).strip()
        o = str(row["object"]).strip()
        src = str(row["source"]).strip()
 
        if not s or not o:
            continue
 
        relations.append({
            "subject": s,
            "relation": r,
            "object": o,
            "source": src
        })
 
    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    OUT_FILE.write_text(json.dumps(relations, indent=2, ensure_ascii=False), encoding="utf8")
    print(f"Saved {len(relations)} relations → {OUT_FILE}")
 
if __name__ == "__main__":
    main()
