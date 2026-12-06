"""
[v2] Fast-Path 정형 DB 스키마 초기화 (FASTPATH_SCHEMA_DESIGN.md 기준)

기존 disclosure_database.db는 전혀 건드리지 않는다. 완전히 새로운 파일
(disclosure_database_v2.db)에 새 스키마를 만든다.

핵심 변경점 (원본 대비):
1. periodic_financials: "한 공시 = 한 행"이 아니라 "한 회계기간 = 한 행"으로
   정규화 (period_type: current/prior/prior2, is_consolidated 실측값)
2. periodic_standard_items: 배당/임직원/R&D를 재무 핵심지표와 분리
3. exchange_contracts: 계약체결/해지/시설투자만 (투자판단관련주요경영사항 제외)
4. major_treasury_stocks / major_capital_raisings: 상위 요약 항목만
5. holding_summary / holding_relatives / holding_pledge_contracts:
   신뢰도 상향 (특별관계자·질권계약 정식 추출)
"""
import sqlite3
import os

DDL_STATEMENTS = """
PRAGMA journal_mode = WAL;
PRAGMA synchronous = NORMAL;
PRAGMA foreign_keys = ON;

-- 1. 공통 마스터 (기존 disclosures와 동일 - load_manifest.py 그대로 재사용)
CREATE TABLE IF NOT EXISTS disclosures (
    rcept_no TEXT PRIMARY KEY,
    doc_id TEXT NOT NULL UNIQUE,
    corp_code TEXT NOT NULL,
    corp_name TEXT NOT NULL,
    stock_code TEXT,
    industry TEXT NOT NULL,
    sector TEXT NOT NULL,
    doc_group TEXT NOT NULL,
    doc_subtype TEXT,
    report_nm TEXT NOT NULL,
    rcept_dt TEXT NOT NULL,
    flr_nm TEXT,
    is_correction INTEGER DEFAULT 0,
    base_year INTEGER,
    base_month INTEGER,
    file_path TEXT NOT NULL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
CREATE INDEX IF NOT EXISTS idx_disclosures_corp_name ON disclosures(corp_name);
CREATE INDEX IF NOT EXISTS idx_disclosures_doc_group ON disclosures(doc_group);
CREATE INDEX IF NOT EXISTS idx_disclosures_rcept_dt ON disclosures(rcept_dt);

-- 2. periodic_financials: 당기/전기/전전기 x 연결/별도 정규화
CREATE TABLE IF NOT EXISTS periodic_financials (
    periodic_id         INTEGER PRIMARY KEY AUTOINCREMENT,
    doc_id              TEXT NOT NULL REFERENCES disclosures(doc_id) ON DELETE CASCADE,
    corp_name           TEXT NOT NULL,
    doc_subtype         TEXT NOT NULL,   -- quarter/half/annual
    base_year           INTEGER NOT NULL,
    base_month          INTEGER NOT NULL,
    period_type         TEXT NOT NULL,   -- current/prior/prior2
    is_consolidated     INTEGER NOT NULL, -- 1=연결, 0=별도 (실측값)

    revenue             INTEGER,
    operating_profit    INTEGER,
    net_income          INTEGER,
    total_assets        INTEGER,
    total_liabilities   INTEGER,
    total_equity        INTEGER,
    debt_ratio_pct      REAL,
    operating_margin_pct REAL,

    UNIQUE(doc_id, is_consolidated, period_type)
);
CREATE INDEX IF NOT EXISTS idx_pf_lookup ON periodic_financials(corp_name, base_year, base_month, is_consolidated);

-- 3. periodic_standard_items: 배당/임직원/R&D (문서당 1행)
CREATE TABLE IF NOT EXISTS periodic_standard_items (
    doc_id                    TEXT PRIMARY KEY REFERENCES disclosures(doc_id) ON DELETE CASCADE,
    corp_name                 TEXT NOT NULL,
    base_year                 INTEGER,
    base_month                INTEGER,

    dividend_per_share        INTEGER,
    dividend_yield_pct        REAL,
    payout_ratio_pct          REAL,
    total_employee_count      INTEGER,
    avg_salary_amount         INTEGER,
    rnd_expense_amount        INTEGER,
    rnd_ratio_pct             REAL,
    largest_shareholder_ratio REAL
);

-- 4. periodic_segments (기존과 동일 - 이미 어느 정도 성공적이었음)
CREATE TABLE IF NOT EXISTS periodic_segments (
    segment_id          INTEGER PRIMARY KEY AUTOINCREMENT,
    doc_id              TEXT NOT NULL REFERENCES disclosures(doc_id) ON DELETE CASCADE,
    corp_name           TEXT NOT NULL,
    base_year           INTEGER,
    base_month          INTEGER,
    segment_name        TEXT NOT NULL,
    main_products       TEXT,
    segment_revenue     INTEGER,
    segment_op_profit   INTEGER
);
CREATE INDEX IF NOT EXISTS idx_segment_lookup ON periodic_segments(corp_name, base_year, segment_name);

-- 5. exchange_contracts: 계약체결/해지/시설투자 (투자판단관련주요경영사항 제외)
CREATE TABLE IF NOT EXISTS exchange_contracts (
    doc_id              TEXT PRIMARY KEY REFERENCES disclosures(doc_id) ON DELETE CASCADE,
    corp_name           TEXT NOT NULL,
    doc_subtype         TEXT NOT NULL,
    contract_amount     INTEGER,
    counterparty        TEXT,
    contract_start_date TEXT,
    contract_end_date   TEXT,
    sales_ratio_pct     REAL,
    cancel_reason       TEXT,
    investment_purpose  TEXT
);

-- 6. major_treasury_stocks: 자기주식 요약 항목만 (기존과 컬럼 동일, 파서만 교체)
CREATE TABLE IF NOT EXISTS major_treasury_stocks (
    doc_id              TEXT PRIMARY KEY REFERENCES disclosures(doc_id) ON DELETE CASCADE,
    corp_name           TEXT NOT NULL,
    doc_subtype         TEXT NOT NULL,
    action_type         TEXT,   -- 취득/처분
    share_count         INTEGER,
    buyback_amount      INTEGER,
    price_per_share     INTEGER,
    method              TEXT,
    purpose             TEXT,
    broker_name         TEXT,
    start_date          TEXT,
    end_date            TEXT
);

-- 7. major_capital_raisings: CB/BW/유상증자 상위 요약만
CREATE TABLE IF NOT EXISTS major_capital_raisings (
    doc_id              TEXT PRIMARY KEY REFERENCES disclosures(doc_id) ON DELETE CASCADE,
    corp_name           TEXT NOT NULL,
    doc_subtype         TEXT NOT NULL,
    raised_amount       INTEGER,
    issue_price         INTEGER,
    conversion_price    INTEGER,
    interest_rate       REAL,
    fund_purpose        TEXT,
    payment_date        TEXT,
    maturity_date       TEXT
);

-- 8. holding_summary: 요약정보 (신뢰도 상향)
CREATE TABLE IF NOT EXISTS holding_summary (
    doc_id              TEXT PRIMARY KEY REFERENCES disclosures(doc_id) ON DELETE CASCADE,
    corp_name           TEXT NOT NULL,  -- 발행회사(대상회사)
    head_reporter_name  TEXT,
    reporter_relation   TEXT,
    report_reason       TEXT,
    holding_purpose     TEXT,
    duty_event_date     TEXT,
    report_base_date    TEXT,
    prev_shares_count   INTEGER,
    prev_ratio_pct      REAL,
    curr_shares_count   INTEGER,
    curr_ratio_pct      REAL,
    change_ratio_pct    REAL
);

-- 9. holding_relatives: 특별관계자 명단 (신뢰도 상향)
-- relation: "보고자와의 구체적 관계" (본인 기준) / issuer_relation: "발행회사와의 관계"
-- (실측 확인: 이 둘은 DART 원문 표에서 서로 다른 별개 컬럼이며 값도 다를 수 있다 - 예:
-- 삼성전자 대량보유상황보고서에서 삼성생명보험은 보고자와의 관계="계열회사"이지만
-- 발행회사(삼성전자)와의 관계는 "최대주주"로 서로 다르다.)
CREATE TABLE IF NOT EXISTS holding_relatives (
    relative_id         INTEGER PRIMARY KEY AUTOINCREMENT,
    doc_id              TEXT NOT NULL REFERENCES disclosures(doc_id) ON DELETE CASCADE,
    name                TEXT,
    entity_type         TEXT,
    relation            TEXT,
    issuer_relation      TEXT,
    nationality         TEXT,
    job_category        TEXT,
    curr_shares_count   INTEGER,
    curr_ratio_pct      REAL
);
CREATE INDEX IF NOT EXISTS idx_relatives_doc ON holding_relatives(doc_id);
CREATE INDEX IF NOT EXISTS idx_relatives_name ON holding_relatives(name);

-- 10. holding_pledge_contracts: 질권/담보 등 보유주식 계약 (신규)
CREATE TABLE IF NOT EXISTS holding_pledge_contracts (
    contract_id         INTEGER PRIMARY KEY AUTOINCREMENT,
    doc_id              TEXT NOT NULL REFERENCES disclosures(doc_id) ON DELETE CASCADE,
    reporter_name       TEXT,
    counterparty        TEXT,
    contract_type       TEXT,
    contract_date       TEXT,
    contract_period     TEXT,
    ratio_pct           REAL
);
CREATE INDEX IF NOT EXISTS idx_pledge_doc ON holding_pledge_contracts(doc_id);
"""


def init_db_v2(db_path):
    print(f"[init_db_v2] Initializing v2 database at {db_path}...")
    os.makedirs(os.path.dirname(db_path), exist_ok=True)
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    cursor.executescript(DDL_STATEMENTS)
    conn.commit()
    conn.close()
    print("[init_db_v2] All v2 tables created successfully.")


if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    db_file = os.path.join(here, "disclosure_database_v2.db")
    init_db_v2(db_file)
