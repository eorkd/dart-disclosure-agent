"""
[v2] holding_summary / holding_relatives / holding_pledge_contracts 빌드

원문 확인 결과 holding이 4개 유형 중 가장 규칙적인 표 구조를 가지고 있었다
(FASTPATH_SCHEMA_DESIGN.md 2-9~2-11 참고). 다만 "요약정보" 표는 헤더 행 자체가
데이터 행과 값 개수가 같아 robust_kv_extract의 아티팩트 필터에 안 걸리는
특수 케이스라, 이 부분만 전용 스캐너로 별도 처리한다.
"""
import sqlite3
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (
    clean_int, clean_float, find_md_file, robust_kv_extract, get,
    get_corpus_base, iter_table_rows, normalize_label
)


def extract_summary_shares(md_content: str):
    """'보유주식등의 수 및 보유비율' 표에서 직전/이번 보고서의 (주식수, 비율)을 정확히 집는다."""
    prev = (None, None)
    curr = (None, None)
    for parts in iter_table_rows(md_content):
        label = normalize_label(parts[0])
        if "보유주식등의 수 및 보유비율" not in label or len(parts) < 4:
            continue
        tag = parts[1].strip()
        if tag == "직전 보고서":
            prev = (clean_int(parts[2]), clean_float(parts[3]))
        elif tag == "이번 보고서":
            curr = (clean_int(parts[2]), clean_float(parts[3]))
    return prev, curr


def extract_section_text(md_content: str, heading_pattern: str):
    """'## 4. 보유목적' 같은 마크다운 헤딩 다음에 나오는 표의 첫 유효 텍스트를 반환."""
    lines = md_content.split("\n")
    capturing = False
    for line in lines:
        if re.match(heading_pattern, line.strip()):
            capturing = True
            continue
        if capturing:
            if line.strip().startswith("#"):
                break
            m = re.match(r'^\|\s*(.+?)\s*\|$', line.strip())
            if m and m.group(1) not in ("---", "열 1"):
                return m.group(1).replace("<br>", " ").strip()
    return None


def extract_reporter_identity(md_content: str):
    """
    '(1) 보고자 개요' 표는 한 행에 [라벨, 하위라벨A, 값A, 하위라벨B, 값B] 두 쌍이 나란히
    오는 특수 구조라(예: '성명(명칭) | 한글 | 삼성물산주식회사 | 한자(영문) | 三星物産...'),
    범용 robust_kv_extract(라벨=parts[0] 또는 parts[1] 기준)로는 값이 엉뚱하게 잡힌다
    (예: 종류별 보유내역 표의 역할태그 '보고자' 행과 이름이 겹쳐 비율(5.05) 값을 이름으로
    잘못 채택하는 사례를 실측으로 확인). 이 표 안에서만 별도로 정확히 스캔한다.
    """
    name, relation = None, None
    in_section = False
    for line in md_content.split("\n"):
        stripped = line.strip()
        if re.search(r'\(1\)\s*보고자\s*개요', stripped):
            in_section = True
            continue
        if in_section and re.match(r'#+\s', stripped):
            break
        if not in_section or not line.startswith("|"):
            continue
        parts = [p.strip() for p in line.split("|")[1:-1]]
        if not parts:
            continue
        label = normalize_label(parts[0])
        if label == "성명(명칭)" and name is None:
            for i, cell in enumerate(parts[1:], start=1):
                if cell == "한글" and i + 1 < len(parts) and parts[i + 1]:
                    name = parts[i + 1]
                    break
        if "발행회사와의 관계" in parts and relation is None:
            idx = parts.index("발행회사와의 관계")
            for v in parts[idx + 1:]:
                if v and v != "-":
                    relation = v
                    break
    return name, relation


def parse_holding_summary_v2(md_content: str) -> dict:
    data = robust_kv_extract(md_content)
    reporter_name, reporter_relation = extract_reporter_identity(md_content)
    (prev_shares, prev_ratio), (curr_shares, curr_ratio) = extract_summary_shares(md_content)
    change_ratio = None
    if prev_ratio is not None and curr_ratio is not None:
        change_ratio = round(curr_ratio - prev_ratio, 4)
    return {
        "head_reporter_name": reporter_name,
        "reporter_relation": reporter_relation,
        "report_reason": get(data, "보고사유"),
        "holding_purpose": extract_section_text(md_content, r'#+\s*4\.\s*보유목적'),
        "duty_event_date": get(data, "보고의무발생일"),
        "report_base_date": get(data, "보고서작성기준일"),
        "prev_shares_count": prev_shares, "prev_ratio_pct": prev_ratio,
        "curr_shares_count": curr_shares, "curr_ratio_pct": curr_ratio,
        "change_ratio_pct": change_ratio,
    }


def extract_relative_identities(md_content: str) -> dict:
    """
    '(1) 특별관계자 개요' 표(연번, 성명, 구분, 관계, 생년월일, 국적, 주소, 직업, 발행회사와의 관계)
    에서만 신원 정보를 뽑는다. 이 문서에는 뒤쪽에 '나. 계약 내용'처럼 '연번 | 성명 | 관계 |
    생년월일' 순서가 겹치는 다른 표가 또 나오는데(질권/담보 계약 등), 문서 전체를 훑으면
    그 표의 값(예: 생년월일 '450715')이 나중에 덮어써서 이름을 이상한 값으로 오염시킨다.
    반드시 이 절 안에서만 스캔해야 한다.
    """
    identities = {}
    in_section = False
    for line in md_content.split("\n"):
        stripped = line.strip()
        if re.search(r'\(1\)\s*특별관계자\s*개요', stripped):
            in_section = True
            continue
        if in_section and re.match(r'#+\s', stripped):
            break
        if not in_section or not line.startswith("|"):
            continue
        parts = [p.strip() for p in line.split("|")[1:-1]]
        if not parts or not parts[0].isdigit() or len(parts) < 8:
            continue
        name = parts[1].strip()
        identities[name] = {
            "entity_type": parts[2] if len(parts) > 2 else None,
            "relation": parts[3] if len(parts) > 3 else None,
            "nationality": parts[5] if len(parts) > 5 else None,
            "job_category": parts[7] if len(parts) > 7 else None,
            # "발행회사와의 관계" - 표의 마지막(9번째) 컬럼. relation("보고자와의 구체적 관계")과
            # 값이 다를 수 있어(예: 삼성생명보험은 보고자와의 관계=계열회사, 발행회사와의 관계=최대주주)
            # 별도 컬럼으로 둔다.
            "issuer_relation": parts[8] if len(parts) > 8 else None,
        }
    return identities


def parse_holding_relatives_v2(md_content: str):
    """
    '(1) 특별관계자 개요' 표에서 신원 정보를, '가. 주식등의 종류별 보유내역' 표
    (특별관계자로 시작하는 행)에서 이름을 매칭해 합계 주수·비율을 가져온다.
    '보고자'로 시작하는 행(본인 자신)은 제외한다 - 본인은 holding_summary에
    head_reporter_name/reporter_relation으로 이미 별도 저장되며, 특별관계자
    목록에 본인이 섞여 들어가면 "이 기업의 특별관계자는?" 같은 질의에 본인
    자신이 특별관계자인 것처럼 오답하게 된다 (실측 확인된 사고).
    """
    identities = extract_relative_identities(md_content)

    relatives = []
    seen_names = set()
    for parts in iter_table_rows(md_content):
        if not parts or parts[0] != "특별관계자":
            continue
        name = parts[1].strip() if len(parts) > 1 else None
        if not name or name in seen_names:
            continue
        numeric_cells = [p for p in parts[2:] if clean_int(p) is not None]
        if len(numeric_cells) < 2:
            continue
        shares = clean_int(numeric_cells[-2])
        ratio = clean_float(numeric_cells[-1])
        ident = identities.get(name, {})
        relatives.append({
            "name": name,
            "entity_type": ident.get("entity_type"),
            "relation": ident.get("relation"),
            "issuer_relation": ident.get("issuer_relation"),
            "nationality": ident.get("nationality"),
            "job_category": ident.get("job_category"),
            "curr_shares_count": shares,
            "curr_ratio_pct": ratio,
        })
        seen_names.add(name)
    return relatives


def parse_holding_pledges_v2(md_content: str):
    """'나. 계약 내용' 표 (연번/성명/관계/.../계약상대방/계약의종류/체결일/기간/비율/비고)."""
    pledges = []
    capturing = False
    for line in md_content.split("\n"):
        if re.match(r'#+\s*나\.\s*계약\s*내용', line.strip()):
            capturing = True
            continue
        if capturing and line.strip().startswith("#") and "계약 내용" not in line:
            capturing = False
        if not capturing:
            continue
        parts = [p.strip() for p in line.split("|")[1:-1]] if line.startswith("|") else None
        if not parts or len(parts) < 10 or not parts[0].isdigit():
            continue
        pledges.append({
            "reporter_name": parts[1],
            "counterparty": parts[6] if len(parts) > 6 else None,
            "contract_type": parts[7] if len(parts) > 7 else None,
            "contract_date": parts[8] if len(parts) > 8 else None,
            "contract_period": parts[9] if len(parts) > 9 else None,
            "ratio_pct": clean_float(parts[10]) if len(parts) > 10 else None,
        })
    return pledges


def build_holding_v2(db_path, corpus_dir):
    print("[build_holding_v2] Processing preprocessed/holding/<법인명>/<접수번호>/*.md ...")
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()

    cursor.execute("SELECT doc_id, corp_name, doc_subtype FROM disclosures WHERE doc_group = 'holding'")
    docs = cursor.fetchall()

    base_dir = os.path.join(corpus_dir, "preprocessed", "holding")

    summary_count, relative_count, pledge_count, parse_failed = 0, 0, 0, 0

    for doc_id, corp_name, doc_subtype in docs:
        rcept_no = doc_id.split("_")[-1] if "_" in doc_id else doc_id
        md_file = find_md_file(base_dir, corp_name, rcept_no)
        if not md_file:
            parse_failed += 1
            continue

        try:
            with open(md_file, "r", encoding="utf-8") as mf:
                content = mf.read()
        except Exception:
            parse_failed += 1
            continue

        s = parse_holding_summary_v2(content)
        cursor.execute("""
            INSERT OR REPLACE INTO holding_summary (
                doc_id, corp_name, head_reporter_name, reporter_relation, report_reason,
                holding_purpose, duty_event_date, report_base_date,
                prev_shares_count, prev_ratio_pct, curr_shares_count, curr_ratio_pct, change_ratio_pct
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            doc_id, corp_name, s["head_reporter_name"], s["reporter_relation"], s["report_reason"],
            s["holding_purpose"], s["duty_event_date"], s["report_base_date"],
            s["prev_shares_count"], s["prev_ratio_pct"], s["curr_shares_count"], s["curr_ratio_pct"],
            s["change_ratio_pct"]
        ))
        summary_count += 1

        for r in parse_holding_relatives_v2(content):
            cursor.execute("""
                INSERT INTO holding_relatives (
                    doc_id, name, entity_type, relation, issuer_relation, nationality, job_category,
                    curr_shares_count, curr_ratio_pct
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                doc_id, r["name"], r["entity_type"], r["relation"], r["issuer_relation"],
                r["nationality"], r["job_category"], r["curr_shares_count"], r["curr_ratio_pct"]
            ))
            relative_count += 1

        for p in parse_holding_pledges_v2(content):
            cursor.execute("""
                INSERT INTO holding_pledge_contracts (
                    doc_id, reporter_name, counterparty, contract_type, contract_date,
                    contract_period, ratio_pct
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """, (
                doc_id, p["reporter_name"], p["counterparty"], p["contract_type"], p["contract_date"],
                p["contract_period"], p["ratio_pct"]
            ))
            pledge_count += 1

    conn.commit()
    conn.close()
    print(f"[build_holding_v2] summary={summary_count}, relatives={relative_count}, "
          f"pledges={pledge_count}, parse_failed={parse_failed}")


if __name__ == "__main__":
    corpus_base = get_corpus_base()
    db_file = os.path.join(os.path.dirname(os.path.abspath(__file__)), "disclosure_database_v2.db")
    build_holding_v2(db_file, corpus_base)
