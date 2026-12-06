"""
[v2] exchange_contracts 빌드
대상 서브타입: 단일판매공급계약체결/해지, 신규시설투자등 만 (투자판단관련주요경영사항 제외 -
표가 아예 없는 자유서술형이라 Slow-Path 전담).
"""
import sqlite3
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import clean_int, clean_float, clean_date, find_md_file, robust_kv_extract, get, get_corpus_base

TARGET_SUBTYPES = {"단일판매공급계약체결", "단일판매공급계약해지", "신규시설투자등"}


def parse_exchange_v2(md_content: str) -> dict:
    data = robust_kv_extract(md_content)
    return {
        # "확정 계약금액"을 "계약금액 총액(원)"보다 먼저 본다: 실측 확인 결과, [기재정정] 문서에서
        # 계약금액이 변경될 때 본문의 "확정 계약금액" 행은 정정후 값으로 정확히 갱신되는데
        # "계약금액 총액(원)" 행은 갱신 안 된 구 값이 그대로 남아있는 사례가 있었다(원본 공시
        # 자체의 불일치 - 정정사항 요약표에는 둘 다 갱신된다고 나오는데 본문 표만 한쪽이 안 됨).
        "contract_amount": clean_int(
            get(data, "확정 계약금액", "계약금액 총액(원)", "계약금액(원)", "계약금액", "투자금액(원)", "투자내역")
        ),
        "counterparty": get(data, "계약상대방", "계약상대"),
        "contract_start_date": clean_date(get(data, "시작일")) or clean_date(get(data, "투자기간")),
        "contract_end_date": clean_date(get(data, "종료일")),
        "sales_ratio_pct": clean_float(get(data, "매출액대비(%)", "매출액 대비", "자기자본대비(%)")),
        # "정정사유"/"판매ㆍ공급지역"은 각각 해지사유/투자목적과 의미가 달라 후보에서 뺐다
        # (실측: 계약금액 정정 사유가 "해지 사유"로, 판매지역("대한민국")이 "투자목적"으로
        # 잘못 채워지는 사고가 render_row로 필드를 노출한 뒤에야 드러남 - 확인 안 된 후보 키를
        # "일단 채워지니 낫다"는 이유로 넣어두면 안 된다는 반례).
        "cancel_reason": get(data, "해지 주요사유"),
        "investment_purpose": get(data, "투자목적"),
    }


def build_exchange_v2(db_path, corpus_dir):
    print("[build_exchange_v2] Processing preprocessed/exchange/<법인명>/<접수번호>/*.md ...")
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()

    cursor.execute("SELECT doc_id, corp_name, doc_subtype FROM disclosures WHERE doc_group = 'exchange'")
    docs = cursor.fetchall()

    base_dir = os.path.join(corpus_dir, "preprocessed", "exchange")

    inserted, skipped_subtype, parse_failed = 0, 0, 0

    for doc_id, corp_name, doc_subtype in docs:
        if doc_subtype not in TARGET_SUBTYPES:
            skipped_subtype += 1
            continue

        rcept_no = doc_id.split("_")[-1] if "_" in doc_id else doc_id
        md_file = find_md_file(base_dir, corp_name, rcept_no)
        if not md_file:
            parse_failed += 1
            continue

        try:
            with open(md_file, "r", encoding="utf-8") as mf:
                parsed = parse_exchange_v2(mf.read())
        except Exception:
            parse_failed += 1
            continue

        cursor.execute("""
            INSERT OR REPLACE INTO exchange_contracts (
                doc_id, corp_name, doc_subtype, contract_amount, counterparty,
                contract_start_date, contract_end_date, sales_ratio_pct,
                cancel_reason, investment_purpose
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            doc_id, corp_name, doc_subtype,
            parsed["contract_amount"], parsed["counterparty"],
            parsed["contract_start_date"], parsed["contract_end_date"], parsed["sales_ratio_pct"],
            parsed["cancel_reason"], parsed["investment_purpose"]
        ))
        inserted += 1

    conn.commit()
    conn.close()
    print(f"[build_exchange_v2] inserted={inserted}, skipped(비대상 서브타입)={skipped_subtype}, parse_failed={parse_failed}")


if __name__ == "__main__":
    corpus_base = get_corpus_base()
    db_file = os.path.join(os.path.dirname(os.path.abspath(__file__)), "disclosure_database_v2.db")
    build_exchange_v2(db_file, corpus_base)
