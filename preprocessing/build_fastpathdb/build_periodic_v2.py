"""
[v2] periodic_financials / periodic_standard_items / periodic_segments 빌드

기존 build_periodic.py는 '한 공시 = 한 행'으로 넣으면서 parts[1]만 읽어
연결/별도, 당기/전기/전전기 구분 없이 뒤섞였다. v2는 '가. 요약연결재무정보' /
'나. 요약별도재무정보' 두 섹션을 각각 잘라내 is_consolidated를 실측값으로
확정하고, 각 표의 3개 기간 컬럼(당기/전기/전전기)을 3개 행으로 정규화한다.

주의: 회사마다 '나.요약별도재무정보'처럼 띄어쓰기가 없기도 해 정규식은
공백을 선택적으로 처리한다. 은행/증권 등 업종 특화 지표(BIS/NIM 등)는
스키마 범위 밖으로 명시적으로 제외 (Slow-Path 전담).
"""
import sqlite3
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (
    clean_int, clean_float, find_md_file, get_corpus_base,
    split_row, is_artifact_row, normalize_label, robust_kv_extract, get
)

CONSOL_HEADING_RE = re.compile(r'#+\s*가\.\s*요약연결재무정보')
STANDALONE_HEADING_RE = re.compile(r'#+\s*나\.\s*요약별도재무정보')
NEXT_TOP_HEADING_RE = re.compile(r'^#{1,2}\s')

FIN_LABELS = {
    "자산총계": "total_assets",
    "부채총계": "total_liabilities",
    "자본총계": "total_equity",
    "매출액": "revenue",
}
OP_PROFIT_PREFIXES = ("영업이익", "영업손익")
# 사업보고서(연간)=당기순이익, 반기보고서=반기순이익, 분기보고서=분기순이익
NET_INCOME_PREFIXES = ("연결총당기순이익", "당기순이익", "반기순이익", "분기순이익")


def _slice_section(lines, start_re, end_res):
    start_idx = None
    for i, line in enumerate(lines):
        if start_re.search(line):
            start_idx = i + 1
            break
    if start_idx is None:
        return []
    end_idx = len(lines)
    for j in range(start_idx, len(lines)):
        if any(r.search(lines[j]) for r in end_res):
            end_idx = j
            break
    return lines[start_idx:end_idx]


def _parse_financial_block(block_lines, doc_id, corp_name, doc_subtype,
                            base_year, base_month, is_consolidated):
    metrics = {"current": {}, "prior": {}, "prior2": {}}
    period_keys = ["current", "prior", "prior2"]

    for line in block_lines:
        parts = split_row(line)
        if not parts or is_artifact_row(parts):
            continue
        label = normalize_label(parts[0])
        if not label:
            continue

        values = parts[1:4] if len(parts) >= 4 else parts[1:] + [None] * (3 - len(parts[1:]))
        values = values[:3]

        field = FIN_LABELS.get(label)
        if field is None and label.startswith(OP_PROFIT_PREFIXES):
            field = "operating_profit"
        if field is None and label.startswith(NET_INCOME_PREFIXES) and "net_income" not in metrics["current"]:
            field = "net_income"

        if field:
            for pk, v in zip(period_keys, values):
                if v is not None:
                    metrics[pk][field] = clean_int(v)

    rows = []
    for i, pk in enumerate(period_keys):
        m = metrics[pk]
        if not m:
            continue
        debt_ratio = None
        if m.get("total_liabilities") is not None and m.get("total_equity"):
            debt_ratio = round(m["total_liabilities"] / m["total_equity"] * 100, 2)
        op_margin = None
        if m.get("operating_profit") is not None and m.get("revenue"):
            op_margin = round(m["operating_profit"] / m["revenue"] * 100, 2)
        rows.append({
            "doc_id": doc_id, "corp_name": corp_name, "doc_subtype": doc_subtype,
            "base_year": base_year - i, "base_month": base_month,
            "period_type": pk, "is_consolidated": is_consolidated,
            "revenue": m.get("revenue"), "operating_profit": m.get("operating_profit"),
            "net_income": m.get("net_income"), "total_assets": m.get("total_assets"),
            "total_liabilities": m.get("total_liabilities"), "total_equity": m.get("total_equity"),
            "debt_ratio_pct": debt_ratio, "operating_margin_pct": op_margin,
        })
    return rows


def parse_periodic_financials_v2(md_content, doc_id, corp_name, doc_subtype, base_year, base_month):
    lines = md_content.split("\n")
    consol_block = _slice_section(lines, CONSOL_HEADING_RE, [STANDALONE_HEADING_RE, NEXT_TOP_HEADING_RE])
    standalone_block = _slice_section(lines, STANDALONE_HEADING_RE, [NEXT_TOP_HEADING_RE])

    rows = []
    if consol_block:
        rows += _parse_financial_block(consol_block, doc_id, corp_name, doc_subtype,
                                        base_year, base_month, is_consolidated=1)
    if standalone_block:
        rows += _parse_financial_block(standalone_block, doc_id, corp_name, doc_subtype,
                                        base_year, base_month, is_consolidated=0)
    return rows


def extract_dividend_stats(md_content):
    result = {"dividend_per_share": None, "dividend_yield_pct": None, "payout_ratio_pct": None}
    for line in md_content.split("\n"):
        parts = split_row(line)
        if not parts or is_artifact_row(parts) or len(parts) < 3:
            continue
        label = normalize_label(parts[0])
        stock_type = parts[1].strip() if len(parts) > 1 else ""
        if stock_type != "보통주":
            continue
        current_val = parts[2]
        if label.startswith("주당 현금배당금") or label.startswith("주당현금배당금"):
            result["dividend_per_share"] = clean_int(current_val)
        elif label.startswith("현금배당수익률"):
            result["dividend_yield_pct"] = clean_float(current_val)
        elif "현금배당성향" in label:
            result["payout_ratio_pct"] = clean_float(current_val)
    return result


def extract_rnd_stats(md_content):
    result = {"rnd_expense_amount": None, "rnd_ratio_pct": None}
    for line in md_content.split("\n"):
        parts = split_row(line)
        if not parts or is_artifact_row(parts) or len(parts) < 3:
            continue
        label = normalize_label(parts[0])
        current_val = parts[2] if len(parts) > 2 else parts[-1]
        if label.startswith("연구개발비용계") or label.startswith("연구개발비용 계"):
            result["rnd_expense_amount"] = clean_int(current_val)
        elif label.startswith("연구개발비") and "매출액" in label and "비율" in label:
            result["rnd_ratio_pct"] = clean_float(current_val)
    return result


def extract_employee_stats(md_content):
    lines = md_content.split("\n")
    in_section = False
    header_parts = None
    total_count, avg_salary = None, None
    for line in lines:
        stripped = line.strip()
        if re.match(r'#+\s*바\.\s*직원\s*등의\s*현황', stripped):
            in_section = True
            continue
        if in_section and stripped.startswith("#"):
            break
        if not in_section:
            continue
        parts = split_row(line)
        if not parts:
            continue
        if header_parts is None and any(("직원" in p and "합" in p and "계" in p) for p in parts):
            header_parts = parts
            continue
        label = normalize_label(parts[0]).replace(" ", "")
        if header_parts and label in ("합계", "합"):
            total_idx = next((i for i, p in enumerate(header_parts)
                               if "직원" in p and "합" in p and "계" in p and "급여" not in p and "근속" not in p), None)
            salary_idx = next((i for i, p in enumerate(header_parts)
                                if "1인평균급여" in p.replace(" ", "")), None)
            if total_idx is not None and total_idx < len(parts):
                total_count = clean_int(parts[total_idx])
            if salary_idx is not None and salary_idx < len(parts):
                avg_salary = clean_int(parts[salary_idx])
    return {"total_employee_count": total_count, "avg_salary_amount": avg_salary}


def parse_periodic_standard_items_v2(md_content, corp_name, base_year, base_month):
    div = extract_dividend_stats(md_content)
    rnd = extract_rnd_stats(md_content)
    emp = extract_employee_stats(md_content)
    generic = robust_kv_extract(md_content)
    return {
        "corp_name": corp_name, "base_year": base_year, "base_month": base_month,
        "dividend_per_share": div["dividend_per_share"],
        "dividend_yield_pct": div["dividend_yield_pct"],
        "payout_ratio_pct": div["payout_ratio_pct"],
        "total_employee_count": emp["total_employee_count"],
        "avg_salary_amount": emp["avg_salary_amount"],
        "rnd_expense_amount": rnd["rnd_expense_amount"],
        "rnd_ratio_pct": rnd["rnd_ratio_pct"],
        "largest_shareholder_ratio": clean_float(get(generic, "최대주주 등의 소유주식 비율", "최대주주등 소유주식비율")),
    }


def parse_periodic_segments_v2(md_content, doc_id, corp_name, base_year, base_month):
    """부문별 매출/영업이익 (기존 로직 유지 - 이미 어느 정도 성공적이었음)."""
    segments = []
    in_section = False
    for line in md_content.split("\n"):
        stripped = line.strip()
        if re.search(r'#+\s*.*부문별.*(매출|현황|실적)', stripped) or re.search(r'#+\s*.*사업부문.*현황', stripped):
            in_section = True
            continue
        if in_section and stripped.startswith("##"):
            in_section = False
        if not in_section:
            continue
        parts = split_row(line)
        if not parts or is_artifact_row(parts) or len(parts) < 3:
            continue
        label = normalize_label(parts[0])
        if not label or label in ("구분", "부문", "합계", "합 계"):
            continue
        numeric_cells = [clean_int(p) for p in parts[1:] if clean_int(p) is not None]
        if not numeric_cells:
            continue
        segments.append({
            "doc_id": doc_id, "corp_name": corp_name, "base_year": base_year, "base_month": base_month,
            "segment_name": label, "main_products": None,
            "segment_revenue": numeric_cells[0] if len(numeric_cells) > 0 else None,
            "segment_op_profit": numeric_cells[1] if len(numeric_cells) > 1 else None,
        })
    return segments


def build_periodic_v2(db_path, corpus_dir):
    print("[build_periodic_v2] Processing preprocessed/periodic/<법인명>/<접수번호_유형_연월>/*.md ...")
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()

    cursor.execute("SELECT doc_id, corp_name, doc_subtype, base_year, base_month FROM disclosures WHERE doc_group = 'periodic'")
    docs = cursor.fetchall()

    base_dir = os.path.join(corpus_dir, "preprocessed", "periodic")

    fin_rows_count, item_count, segment_count, parse_failed = 0, 0, 0, 0

    for doc_id, corp_name, doc_subtype, base_year, base_month in docs:
        rcept_no = doc_id.split("_")[-1]
        md_file = find_md_file(base_dir, corp_name, rcept_no)
        if not md_file:
            parse_failed += 1
            continue

        # 본문 파일은 접미사 없는 <접수번호>.md (감사보고서 등 부속서류는 <접수번호>_XXXXX.md)
        main_md = os.path.join(os.path.dirname(md_file), f"{rcept_no}.md")
        if os.path.exists(main_md):
            md_file = main_md

        try:
            with open(md_file, "r", encoding="utf-8") as mf:
                content = mf.read()
        except Exception:
            parse_failed += 1
            continue

        by_ = base_year or 0
        bm_ = base_month or 12

        fin_rows = parse_periodic_financials_v2(content, doc_id, corp_name, doc_subtype, by_, bm_)
        for r in fin_rows:
            cursor.execute("""
                INSERT OR REPLACE INTO periodic_financials (
                    doc_id, corp_name, doc_subtype, base_year, base_month, period_type, is_consolidated,
                    revenue, operating_profit, net_income, total_assets, total_liabilities, total_equity,
                    debt_ratio_pct, operating_margin_pct
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                r["doc_id"], r["corp_name"], r["doc_subtype"], r["base_year"], r["base_month"],
                r["period_type"], r["is_consolidated"], r["revenue"], r["operating_profit"],
                r["net_income"], r["total_assets"], r["total_liabilities"], r["total_equity"],
                r["debt_ratio_pct"], r["operating_margin_pct"]
            ))
            fin_rows_count += 1

        item = parse_periodic_standard_items_v2(content, corp_name, by_, bm_)
        cursor.execute("""
            INSERT OR REPLACE INTO periodic_standard_items (
                doc_id, corp_name, base_year, base_month, dividend_per_share, dividend_yield_pct,
                payout_ratio_pct, total_employee_count, avg_salary_amount, rnd_expense_amount,
                rnd_ratio_pct, largest_shareholder_ratio
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            doc_id, item["corp_name"], item["base_year"], item["base_month"],
            item["dividend_per_share"], item["dividend_yield_pct"], item["payout_ratio_pct"],
            item["total_employee_count"], item["avg_salary_amount"], item["rnd_expense_amount"],
            item["rnd_ratio_pct"], item["largest_shareholder_ratio"]
        ))
        item_count += 1

        for seg in parse_periodic_segments_v2(content, doc_id, corp_name, by_, bm_):
            cursor.execute("""
                INSERT INTO periodic_segments (doc_id, corp_name, base_year, base_month,
                    segment_name, main_products, segment_revenue, segment_op_profit)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                seg["doc_id"], seg["corp_name"], seg["base_year"], seg["base_month"],
                seg["segment_name"], seg["main_products"], seg["segment_revenue"], seg["segment_op_profit"]
            ))
            segment_count += 1

    conn.commit()
    conn.close()
    print(f"[build_periodic_v2] financial_rows={fin_rows_count}, standard_items={item_count}, "
          f"segments={segment_count}, parse_failed={parse_failed}")


if __name__ == "__main__":
    corpus_base = get_corpus_base()
    db_file = os.path.join(os.path.dirname(os.path.abspath(__file__)), "disclosure_database_v2.db")
    build_periodic_v2(db_file, corpus_base)
