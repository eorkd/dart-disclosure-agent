import sqlite3
import json
import os
import re

def clean_date(val):
    if not val or val == "-":
        return None
    val = str(val).strip()
    match = re.search(r"(\d{4})[.-/]?(\d{2})[.-/]?(\d{2})", val)
    if match:
        return f"{match.group(1)}-{match.group(2)}-{match.group(3)}"
    return val

def load_manifest(db_path, manifest_path):
    print(f"[load_manifest] Loading manifest from {manifest_path}...")
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    
    count = 0
    with open(manifest_path, "r", encoding="utf-8") as f:
        for line in f:
            data = json.loads(line)
            cursor.execute("""
                INSERT OR REPLACE INTO disclosures (
                    rcept_no, doc_id, corp_code, corp_name, stock_code,
                    industry, sector, doc_group, doc_subtype, report_nm,
                    rcept_dt, flr_nm, is_correction, base_year, base_month, file_path
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                data.get("rcept_no"),
                data.get("doc_id"),
                data.get("corp_code"),
                data.get("corp_name"),
                data.get("stock_code"),
                data.get("industry"),
                data.get("sector"),
                data.get("doc_group"),
                data.get("doc_subtype"),
                data.get("report_nm"),
                clean_date(data.get("rcept_dt")),
                data.get("flr_nm"),
                1 if data.get("is_correction") else 0,
                data.get("base_year"),
                data.get("base_month"),
                data.get("file_path")
            ))
            count += 1
            
    conn.commit()
    conn.close()
    print(f"[load_manifest] Loaded {count} items into 'disclosures' master table.")

if __name__ == "__main__":
    import sys
    if len(sys.argv) != 3:
        sys.exit("usage: python load_manifest.py <disclosure_database.db> <manifest.jsonl>")
    load_manifest(sys.argv[1], sys.argv[2])
