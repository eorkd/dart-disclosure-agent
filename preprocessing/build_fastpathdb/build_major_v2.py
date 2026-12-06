"""
[v2] major_treasury_stocks / major_capital_raisings 빌드
대상: 자기주식 취득/처분 "상위 요약 항목", CB/BW/유상증자 "상위 요약 항목"만.
자기주식 취득방법별 세부내역, 사채 조기상환 스케줄·배정대상자별 내역 등
다단 병합헤더 표는 대상에서 제외 (Slow-Path 전담).
"""
import sqlite3
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (
    clean_int, clean_float, clean_date, find_md_file,
    robust_kv_extract, get, get_corpus_base, iter_table_rows, normalize_label
)


def extract_channel_value(md_content: str, label_prefix: str):
    """
    '6. 처분방법' / '취득방법'처럼 채널별로 행이 갈라지는 항목에서,
    실제로 값(0/'-'가 아닌 수량)이 찍힌 행의 하위 라벨(채널명)을 값으로 채택한다.
    예: 시장을통한매도=-, 장외처분=498,135  ->  '장외처분(주)' 반환
    """
    for parts in iter_table_rows(md_content):
        label = normalize_label(parts[0])
        if not label.startswith(label_prefix):
            continue
        sub_label = None
        qty = None
        for cell in parts[1:]:
            if not cell or cell == "-" or cell == parts[0]:
                continue
            if clean_int(cell) is not None and re.search(r'\d', cell):
                qty = cell
            elif sub_label is None:
                sub_label = cell
        if qty is not None and clean_int(qty) not in (None, 0):
            return sub_label
    return None


def extract_period_dates(md_content: str, label_prefix: str):
    """
    '4. 처분예정기간' 처럼 라벨 칸(parts[0])이 시작일/종료일 두 행에 걸쳐 반복되고,
    실제 시작/종료 구분은 parts[2](하위 라벨)에 담기는 패턴 전용 추출기.
    robust_kv_extract는 라벨(parts[0])이 두 행에서 동일해 '먼저 나온 값(시작일)'만
    잡고 종료일을 놓치므로, 하위 라벨까지 함께 보는 이 함수로 별도 처리한다.
    """
    start_date, end_date = None, None
    for parts in iter_table_rows(md_content):
        label = normalize_label(parts[0])
        if not label.startswith(label_prefix):
            continue
        sub_label = parts[2].strip() if len(parts) > 2 else ""
        value = None
        for cell in reversed(parts[1:]):
            if cell and cell not in ("-", parts[0], sub_label):
                value = cell
                break
        if not value:
            continue
        if "시작" in sub_label:
            start_date = value
        elif "종료" in sub_label:
            end_date = value
    return start_date, end_date


def extract_treasury_sum(md_content: str, label_prefix: str):
    """
    '1. 취득예정주식(주)' / '2. 취득예정금액(원)'처럼 같은 라벨이 보통주식/기타주식 두 행으로
    나뉘어 있는 항목의 합계를 낸다. robust_kv_extract는 라벨(parts[0])이 두 행에서 같으면
    '먼저 나온 값(보통주식)'만 잡고 기타주식 몫을 그냥 버리는데(실측 확인: 삼성전자
    자기주식취득 결정에서 보통주식 2.68조원만 잡히고 기타주식 3,172억원이 누락돼 총액이
    약 3,172억원 적게 나오던 문제), 이 함수는 해당 라벨의 모든 행을 훑어 합산한다.
    """
    total = None
    for parts in iter_table_rows(md_content):
        label = normalize_label(parts[0])
        if not label.startswith(label_prefix):
            continue
        value = None
        for cell in reversed(parts[1:]):
            if cell and cell not in ("-", parts[0]):
                value = cell
                break
        n = clean_int(value)
        if n is not None:
            total = (total or 0) + n
    return total


def parse_treasury_v2(md_content: str) -> dict:
    data = robust_kv_extract(md_content)
    action_type = "처분" if get(data, "처분예정주식(주)", "처분예정금액(원)") else "취득"
    method = (extract_channel_value(md_content, "처분방법")
              or extract_channel_value(md_content, "취득방법")
              or get(data, "취득방법", "처분방법"))
    start_date, end_date = None, None
    for prefix in ("취득예정기간", "취득예상기간", "처분예정기간", "처분예상기간"):
        start_date, end_date = extract_period_dates(md_content, prefix)
        if start_date or end_date:
            break
    share_count = (extract_treasury_sum(md_content, "취득예정주식(주)")
                   or extract_treasury_sum(md_content, "처분예정주식(주)")
                   or clean_int(get(data, "취득예정주식수")))
    buyback_amount = (extract_treasury_sum(md_content, "취득예정금액(원)")
                       or extract_treasury_sum(md_content, "처분예정금액(원)")
                       or clean_int(get(data, "취득 예정 금액")))
    return {
        "action_type": action_type,
        "share_count": share_count,
        "buyback_amount": buyback_amount,
        "price_per_share": clean_int(get(data, "1주당 가액", "처분 대상 주식가격(원)")),
        "method": method,
        "purpose": get(data, "취득목적", "처분목적"),
        "broker_name": get(data, "위탁투자중개업자"),
        "start_date": clean_date(start_date),
        "end_date": clean_date(end_date),
    }


FUND_PURPOSE_LABELS = ["시설자금 (원)", "영업양수자금 (원)", "운영자금 (원)",
                       "채무상환자금 (원)", "타법인 증권 취득자금 (원)", "기타자금 (원)"]


def extract_fund_purpose(md_content: str):
    """
    '3. 자금조달의 목적' 하위에 항목별(시설자금/운영자금/채무상환자금 등) 금액이
    행으로 나뉘어 있는 표에서, 0이 아닌 금액이 찍힌 항목명을 자금조달목적으로 채택한다.
    """
    for parts in iter_table_rows(md_content):
        if len(parts) < 2:
            continue
        sub_label = normalize_label(parts[1])
        if sub_label not in FUND_PURPOSE_LABELS:
            continue
        amount = None
        for cell in reversed(parts[2:]):
            if cell and cell != "-":
                amount = cell
                break
        if amount is not None and clean_int(amount) not in (None, 0):
            return sub_label.replace(" (원)", "")
    return None


def compute_equity_raise_amount(md_content: str):
    """
    유상증자는 CB/BW와 달리 '조달총액' 단일 필드가 없고 신주 수 x 발행가액으로만
    역산 가능하다 (예: '1. 신주의 종류와 수 | 보통주식 (주) | 1,940,200',
    '6. 신주 발행가액 | 보통주식 (원) | 30,400').
    """
    share_count, issue_price = None, None
    for parts in iter_table_rows(md_content):
        label = normalize_label(parts[0])
        sub_label = normalize_label(parts[1]) if len(parts) > 1 else ""
        if not sub_label.startswith("보통주식"):
            continue
        value = None
        for cell in reversed(parts[2:]):
            if cell and cell != "-":
                value = clean_int(cell)
                break
        if value is None:
            continue
        if label.startswith("신주의 종류와 수") and share_count is None:
            share_count = value
        elif label.startswith("신주 발행가액") and issue_price is None:
            issue_price = value
    return share_count * issue_price if share_count and issue_price else None


def parse_capital_raising_v2(md_content: str) -> dict:
    data = robust_kv_extract(md_content)
    raised_amount = clean_int(get(
        data, "사채의 권면(전자등록)총액 (원)", "자금조달총액(원)", "사채권면총액(원)", "발행총액"
    ))
    if raised_amount is None:
        raised_amount = compute_equity_raise_amount(md_content)
    return {
        "raised_amount": raised_amount,
        "issue_price": clean_int(get(data, "발행가액(원)", "1주당 발행가액", "보통주식 (원)")),
        "conversion_price": clean_int(get(data, "전환가액 (원/주)", "전환가액(원)", "교환가액(원)")),
        "interest_rate": clean_float(get(data, "표면이자율 (%)", "표면이율", "만기이율")),
        "fund_purpose": extract_fund_purpose(md_content),
        "payment_date": clean_date(get(data, "납입일", "청약일")),
        "maturity_date": clean_date(get(data, "사채만기일", "만기일")),
    }


def build_major_v2(db_path, corpus_dir):
    print("[build_major_v2] Processing preprocessed/major/<법인명>/<접수번호>/*.md ...")
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()

    cursor.execute("SELECT doc_id, corp_name, doc_subtype, report_nm FROM disclosures WHERE doc_group = 'major'")
    docs = cursor.fetchall()

    base_dir = os.path.join(corpus_dir, "preprocessed", "major")

    treasury_count, raising_count, skipped, parse_failed = 0, 0, 0, 0

    for doc_id, corp_name, doc_subtype, report_nm in docs:
        subtype = doc_subtype or report_nm or ""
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

        if "자기주식" in subtype:
            parsed = parse_treasury_v2(content)
            cursor.execute("""
                INSERT OR REPLACE INTO major_treasury_stocks (
                    doc_id, corp_name, doc_subtype, action_type, share_count,
                    buyback_amount, price_per_share, method, purpose, broker_name,
                    start_date, end_date
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                doc_id, corp_name, subtype, parsed["action_type"], parsed["share_count"],
                parsed["buyback_amount"], parsed["price_per_share"], parsed["method"],
                parsed["purpose"], parsed["broker_name"], parsed["start_date"], parsed["end_date"]
            ))
            treasury_count += 1

        elif any(k in subtype for k in ["증자", "사채", "채무증권", "감자"]):
            parsed = parse_capital_raising_v2(content)
            cursor.execute("""
                INSERT OR REPLACE INTO major_capital_raisings (
                    doc_id, corp_name, doc_subtype, raised_amount, issue_price,
                    conversion_price, interest_rate, fund_purpose, payment_date, maturity_date
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                doc_id, corp_name, subtype, parsed["raised_amount"], parsed["issue_price"],
                parsed["conversion_price"], parsed["interest_rate"], parsed["fund_purpose"],
                parsed["payment_date"], parsed["maturity_date"]
            ))
            raising_count += 1
        else:
            # 합병/분할/소송 등 구조조정류는 v2에서 아직 검증 전 - Slow-Path 전담
            skipped += 1

    conn.commit()
    conn.close()
    print(f"[build_major_v2] treasury={treasury_count}, capital_raisings={raising_count}, "
          f"skipped(구조조정류/미검증)={skipped}, parse_failed={parse_failed}")


if __name__ == "__main__":
    corpus_base = get_corpus_base()
    db_file = os.path.join(os.path.dirname(os.path.abspath(__file__)), "disclosure_database_v2.db")
    build_major_v2(db_file, corpus_base)
