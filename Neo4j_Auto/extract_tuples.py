import pandas as pd
import csv
import re
 
INPUT = "/home/syedaiml/new_task_1/grapes_unified.csv"
OUTPUT = "grapes_triples.csv"
 
def normalize(x):
    return re.sub(r"\s+", " ", str(x)).strip()
 
df = pd.read_csv(INPUT)
triples = []
 
for _, row in df.iterrows():
    sheet = normalize(row["Sheet"])
    text = normalize(row["Text"])
    triples.append((sheet, "contains_information_about", text))
 
with open(OUTPUT, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["Subject", "Predicate", "Object"])
    w.writerows(triples)
 
print(f"Extracted {len(triples)} triples")
print(f"Saved to {OUTPUT}")
