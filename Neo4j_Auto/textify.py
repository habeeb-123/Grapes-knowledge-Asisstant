import pandas as pd
import re
 
FILE = "Neo4j_Auto/19.06.2025-Grapes weather forecast-Cultivation information in Maharashtra-Miyabi (1) 1.xlsx"
OUTPUT = "grapes_unified.csv"
 
def clean_text(x):
    if pd.isna(x):
        return None
    x = str(x)
    x = re.sub(r"\s+", " ", x).strip()
    if len(x) < 5:  
        return None
    if all(c in "-_=." for c in x):
        return None
    return x
 
def extract_from_calendar(df):
    # Detect header row containing word "Month"
    hr = df[df.apply(lambda r: r.astype(str).str.contains("Month", case=False, na=False)).any(axis=1)]
    if len(hr) == 0:
        return []
    header_index = hr.index[0]
    df = pd.read_excel(FILE, sheet_name="Oct-Sept Farmer calender", header=header_index)
    df = df.dropna(subset=[df.columns[-1]])  # keep rows having content in activity column
    results = []
    for _, r in df.iterrows():
        month = clean_text(r.get("Month"))
        activity = clean_text(r.get("Farmer work activity Planning") or r.get(df.columns[-1]))
        if activity:
            results.append(("Oct-Sept Farmer calender", month if month else "", activity))
    return results
 
def extract_generic(df, sheet_name):
    results = []
    for _, row in df.iterrows():
        for cell in row:
            text = clean_text(cell)
            if text:
                results.append((sheet_name, "", text))
    return results
 
def extract_all_sheets():
    xl = pd.ExcelFile(FILE)
    all_data = []
 
    for sheet in xl.sheet_names:
        df = xl.parse(sheet_name=sheet, dtype=str)
 
        if "Farmer calender" in sheet:
            print(f"→ Extracting structured farmer calendar data from: {sheet}")
            all_data.extend(extract_from_calendar(df))
        else:
            print(f"→ Extracting generic advisory text from: {sheet}")
            all_data.extend(extract_generic(df, sheet))
 
    return all_data
 
if __name__ == "__main__":
    data = extract_all_sheets()
    df = pd.DataFrame(data, columns=["Sheet", "Category", "Text"])
    df.to_csv(OUTPUT, index=False)
    print(f"\n Extracted {len(df)} advisory text lines")
    print(f" Saved to: {OUTPUT}")
