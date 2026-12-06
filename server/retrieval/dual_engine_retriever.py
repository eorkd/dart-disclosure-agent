"""
Dual-Engine Retriever (dual_engine_retriever.py)
- 정형 DB (disclosure_database.db Text-to-SQL) + 비정형 DB (HybridRetriever) 융합
- Dynamic Fallback: SQL 결과가 없거나(Null) 불완전할 때 즉시 비정형 하이브리드 RAG로 전환
"""

import os
import sqlite3
import json
import re
import uuid
import requests
from typing import Dict, Any, List, Optional, Tuple

# 하이브리드 검색기 임포트
from retrieval.hybrid_searcher import HybridRetriever, load_universe_corp_names, load_known_doc_type_terms, DART_FINANCIAL_TERMS
try:
    from pii_mask import mask_pii
except ImportError:
    from agent.pii_mask import mask_pii

# 코퍼스 제공 연도 범위 (이 밖의 연도는 후보에서 제외)
CORPUS_MIN_YEAR = 2023
CORPUS_MAX_YEAR = 2026
# DART 사업보고서는 당기/전기/전전기 비교 재무제표를 포함하므로 CORPUS_MIN_YEAR보다 이른 연도(전기/전전기)도
# Slow-Path 원문(요약재무정보 섹션)에 존재할 수 있다. 최초 시도 시 section_hint 없이는 검색기가 엉뚱한
# 섹션(사업의 내용 등)을 가져와 2차 환각으로 이어졌으나, section_hint 하드 필터 도입 이후 재검증 완료.
SOFT_YEAR_FLOOR = CORPUS_MIN_YEAR - 2

# doc_group 불일치 그라운딩 가드용 한글 라벨 (Slow-Path 결과가 질의 의도와 다른 대분류일 때 안내 문구에 사용)
DOC_GROUP_LABELS = {"periodic": "정기공시(재무)", "exchange": "수시공시(계약/투자 등)", "holding": "지분공시"}

# build_major_v2.py/build_holding_v2.py 설계상 Fast-Path 스키마에 애초에 없는(다단 병합헤더 표라
# 의도적으로 제외된) 세부내역 키워드 - 이 키워드가 질의에 있으면 Fast-Path 요약과 함께, Fast-Path가
# 이미 찾아둔 그 문서(doc_id)로 범위를 앵커링한 Slow-Path 재검색을 병행한다. (한때 앵커링 없이
# 자유 검색으로 시도했다가 Query Planner가 원 질의에 없던 연도를 지어내고 전혀 다른 유형의 공시에서
# 이름을 가져와 섞어버리는 사고가 실측 확인됐다 - doc_id 앵커링은 다른 문서가 섞일 수 없어 안전하다.)
FASTPATH_UNCOVERED_DETAIL_KEYWORDS = [
    "조기상환", "배정대상자", "청약자", "인수인", "취득방법별", "처분방법별",
    "취득 방법별", "처분 방법별", "세부내역", "세부 내역", "스케줄"
]

PLANNER_PROMPT = (
    "당신은 대한민국 상장기업 DART 공시 분석을 위한 전문 검색 쿼리 플래너(Query Planner)입니다.\n"
    "사용자의 질문이 다면적·포괄적이거나 DART 정기보고서의 여러 세부 목차에 걸쳐 있는 경우, "
    "DART 정기보고서의 12대 표준 법정 목차 범주를 바탕으로 해당 정보를 완벽히 회수하기 위한 핵심 세부 검색 질의 2~3개를 JSON 배열로 출력하십시오.\n\n"
    "[DART 표준 법정 목차 범주 참고]:\n"
    "1. 사업/영업/계약: II. 사업의 내용 (1. 주요 제품 및 서비스, 2. 주요 원재료, 3. 생산설비 및 시설투자, 4. 매출 및 수주상황, 5. 파생상품, 6. 연구개발활동, 7. 기타 경영상의 주요계약)\n"
    "2. 재무/실적: III. 재무에 관한 사항 (요약재무정보, 재무제표 주석)\n"
    "3. 거버넌스/임원: V. 이사회 등 회사의 기관, VI. 주주총회 결의, VII. 임원 및 직원의 보수\n"
    "4. 리스크/보호: XI. 그 밖에 투자자 보호를 위하여 필요한 사항 (우발부채, 중요한 소송사건, 자사주 취득/처분, 공개매수)\n\n"
    "[분해 지침]:\n"
    "- 질문이 '투자 계획', '사업 계획', '투자 활동'인 경우: 반드시 1) '생산설비 신증설 시설투자 계획'과 2) '연구개발(R&D) 활동 및 비용'의 2대 핵심 축으로 분해하십시오.\n"
    "- 질문이 '사업 현황', '경쟁력', '주요 사업'인 경우: 1) '주요 제품 및 서비스 매출수주'와 2) '연구개발활동 및 주요계약' 등으로 분해하십시오.\n"
    "- 질문이 '지배구조', '이사회/주총'인 경우: 1) '이사회 구성 및 주주총회 결의'와 2) '임원 및 직원의 보수' 등으로 분해하십시오.\n"
    "- 질문이 '소송/우발채무/리스크'인 경우: 1) '중요한 소송사건 및 합의'와 2) '우발부채 및 채무보증' 등으로 분해하십시오.\n"
    "- 각 서브 질의에는 대상 기업명과 대상 연도(명시된 경우)를 반드시 포함하십시오.\n\n"
    "반드시 아래 형식의 유효한 JSON 배열 문자열만 출력하십시오 (마크다운 코드블록 없이 순수 JSON 배열만 출력):\n"
    '["기업명 연도 서브질문1", "기업명 연도 서브질문2"]'
)

def format_currency_krw(val_in_millions: Optional[float]) -> str:
    """백만원 단위를 읽기 쉬운 원/억원/조 단위 문자열로 변환"""
    if val_in_millions is None or val_in_millions == 0:
        return "0원"
    
    val_won = int(val_in_millions * 1_000_000)
    abs_won = abs(val_won)
    sign = "-" if val_won < 0 else ""
    
    trillion = abs_won // 1_000_000_000_000
    rem = abs_won % 1_000_000_000_000
    billion = rem // 100_000_000
    
    if trillion > 0 and billion > 0:
        return f"{sign}{trillion:,}조 {billion:,}억 원"
    elif trillion > 0:
        return f"{sign}{trillion:,}조 원"
    elif billion > 0:
        return f"{sign}{billion:,}억 원"
    else:
        return f"{sign}{abs_won:,}원"

def format_field_value(col: str, val) -> str:
    """컬럼명 접미사 패턴으로 서식을 자동 결정한다 (금액/비율/주식수/그 외)."""
    if col.endswith("_amount"):
        try:
            amt = int(val)
            return f"{amt:,} 원 ({format_currency_krw(amt // 1_000_000)})"
        except (TypeError, ValueError):
            return str(val)
    if col.endswith("_pct") or col.endswith("_rate"):
        return f"{val}%"
    if col.endswith("_price"):
        try:
            return f"{int(val):,} 원/주"
        except (TypeError, ValueError):
            return str(val)
    if col.endswith("_count"):
        try:
            return f"{int(val):,} 주"
        except (TypeError, ValueError):
            return str(val)
    return str(val)


def render_row(columns: List[str], row, label_map: Dict[str, str], raw_query: str = "",
               action: Optional[str] = None, skip: Optional[set] = None) -> str:
    """
    Fast-Path SQL 결과 한 행을 '컬럼명 -> 한글 라벨' 매핑만으로 자동 렌더링하는 공용 함수.
    핸들러마다 어떤 컬럼을 보여줄지 손으로 f-string을 조립하던 방식(B10류 버그의 원인 -
    새 컬럼이나 필요한 필드를 깜빡하면 그 필드는 컨텍스트에 영영 나타나지 않음)을 대체한다.
    - 값이 있는 컬럼은 label_map에 등록된 것만 자동으로 한 줄씩 렌더링 (컬럼명 접미사로 서식 자동 결정)
    - 값이 없는(NULL) 컬럼이라도, 그 라벨을 질문이 직접 언급했다면 조용히 생략하지 않고
      "(해당 공시에서 확인되지 않음)"을 명시한다 - LLM이 빈 칸을 그럴듯한 값으로 채워 넣을
      여지 자체를 줄이는 예방 조치 (실측: 위탁투자중개업자를 컨텍스트에서 아예 빼먹었더니
      LLM이 존재하지 않는 증권사명을 지어낸 사례가 있었음).

    주의: columns는 cur.description이 아니라 호출부에서 fetchone() 직후에 미리 뽑아서
    넘겨야 한다. 같은 cursor로 그 사이에 다른 쿼리를 한 번이라도 더 실행하면(예: 특별관계자
    목록을 추가 조회) cur.description이 그 쿼리 것으로 덮어써져서 row와 라벨이 어긋나
    엉뚱한 값이 엉뚱한 라벨에 붙는 사고가 실측으로 확인됐다.
    """
    skip = skip or set()
    lines = []
    for col, val in zip(columns, row):
        if col in skip or col not in label_map:
            continue
        label = label_map[col].replace("{action}", action) if action else label_map[col]
        if val not in (None, ""):
            lines.append(f"| {label} | {format_field_value(col, val)} |")
        elif label in raw_query:
            lines.append(f"| {label} | (해당 공시에서 확인되지 않음) |")
    return "\n".join(lines)


# render_row()와 함께 쓰는 컬럼명 -> 한글 라벨 매핑. 새 컬럼이 필요해지면 SELECT에 컬럼을
# 추가하고 여기 한 줄만 등록하면 되고, 표시 로직(render_row)은 다시 손댈 필요가 없다.
CONTRACT_LABELS = {
    "title": "계약명",
    "contract_amount": "계약금액",
    "counterparty": "계약상대방",
    "contract_start_date": "계약기간(시작)",
    "contract_end_date": "계약기간(종료)",
    "sales_ratio_pct": "매출액 대비 비율",
    "cancel_reason": "해지 사유",
    "investment_purpose": "투자목적",
}
TREASURY_LABELS = {
    "buyback_amount": "{action}예정금액",
    "share_count": "{action}예정주식수",
    "purpose": "{action}목적",
    "method": "{action}방법",
    "broker_name": "위탁투자중개업자",
}
HOLDING_SUMMARY_LABELS = {
    "head_reporter_name": "보고자",
    "reporter_relation": "발행회사와의 관계",
    "report_reason": "보고사유",
    "holding_purpose": "보유목적",
    "prev_shares_count": "직전 보고서 보유주식수",
    "prev_ratio_pct": "직전 보고서 보유비율",
    "curr_shares_count": "이번 보고서 보유주식수",
    "curr_ratio_pct": "이번 보고서 보유비율",
}
CAPITAL_RAISING_LABELS = {
    "raised_amount": "조달금액",
    "issue_price": "발행가액",
    "conversion_price": "전환가액",
    "interest_rate": "표면이자율",
    "fund_purpose": "자금조달목적",
    "payment_date": "납입일",
    "maturity_date": "만기일",
}


def _year_scope_notice(valid_years: List[int]) -> str:
    """관계 표현(이전/이후/~부터~까지) 질의에서 실제로 존재하는 연도만 명시적으로 고지 (다개년 환각 방지)"""
    years_str = ",".join(str(y) for y in sorted(set(valid_years)))
    return (
        f"[코퍼스 유효 연도: {years_str} | 안내: 위에 나열된 연도 외의 수치는 제공된 코퍼스에 존재하지 않습니다. "
        f"질문이 다른 연도(더 이전/이후 연도 등)를 암시하더라도 절대 추정하거나 지어내지 말고, "
        f"해당 연도는 \"코퍼스에 존재하지 않음\"이라고만 답하십시오.]"
    )

def _pair_corps_with_years_by_proximity(query: str, corp_names: List[str], years: List[int]) -> Optional[Dict[str, int]]:
    """
    [T5: 교차 페어링] "삼성전자는 2023년, SK하이닉스는 2024년" 처럼 기업마다 다른 연도가
    지정된 질의를, 문자열상 위치가 가장 가까운 기업-연도끼리 그리디 최근접 매칭으로 짝짓는다.
    - 정확히 2개 기업 + 서로 다른 연도 2개 이상일 때만 시도한다.
    - 짝짓기가 애매하면(기업/연도 위치를 못 찾거나 결과가 불완전하면) None을 반환해
      상위 호출부가 LLM 폴백을 시도하도록 한다.
    - 알려진 한계: "2023년과 2024년의 A, B 성장률을 비교해줘"처럼 두 연도가 두 기업 모두에
      공통 적용되는 문장도 이 휴리스틱은 페어링을 시도할 수 있다 (자연어 중의성은 완벽히
      해소되지 않음 - 이런 경우는 LLM 폴백 쪽이 더 잘 판단할 가능성이 높다).
    """
    if len(corp_names) != 2 or len(set(years)) < 2:
        return None

    corp_positions = []
    for c in corp_names:
        idx = query.find(c)
        if idx == -1:
            return None
        corp_positions.append((c, idx))

    year_positions = []
    for m in re.finditer(r'(19\d{2}|20\d{2})\s*년?', query):
        year_positions.append((int(m.group(1)), m.start()))
    if len(set(y for y, _ in year_positions)) < 2:
        return None

    distances = []
    for ci, (_, cpos) in enumerate(corp_positions):
        for yi, (_, ypos) in enumerate(year_positions):
            distances.append((abs(cpos - ypos), ci, yi))
    distances.sort(key=lambda x: x[0])

    assignment = {}
    assigned_corps, assigned_years = set(), set()
    for _, ci, yi in distances:
        if ci in assigned_corps or yi in assigned_years:
            continue
        assignment[corp_positions[ci][0]] = year_positions[yi][0]
        assigned_corps.add(ci)
        assigned_years.add(yi)
        if len(assigned_corps) == len(corp_positions):
            break

    if len(assignment) == 2 and len(set(assignment.values())) == 2:
        return assignment
    return None

class DualEngineRetriever:
    """
    3-Tier Dual-Engine Retriever
    1. Intent & Entity Extraction
    2. Fast-Path: 정형 SQLite SQL 조회 (disclosure_fastpath.db)
    3. Slow-Path & Fallback: 비정형 ChromaDB + Kiwi BM25 RRF (dart_chunks.db)
    """
    def __init__(self, base_dir: str):
        self.base_dir = base_dir

        # 1. 상장사 유니버스 및 별칭 사전 로드
        self.universe_corps = load_universe_corp_names(base_dir)
        self.corp_aliases = {}
        alias_path = os.path.join(base_dir, "corp_aliases.json")
        if os.path.exists(alias_path):
            try:
                with open(alias_path, "r", encoding="utf-8") as f:
                    self.corp_aliases = json.load(f)
            except Exception as e:
                print(f"[DualEngineRetriever] corp_aliases.json 로드 예외: {e}")
        # 1-1. 섹터/업종 사전 구축 (universe.csv 기반)
        self.sector_map = {}
        self.sector_canonical = {}
        self.corp_code_to_name = {}
        self.corp_name_to_code = {}
        universe_csv_path = os.path.join(base_dir, "universe.csv")
        if os.path.exists(universe_csv_path):
            try:
                import csv
                with open(universe_csv_path, "r", encoding="utf-8") as f:
                    reader = csv.DictReader(f)
                    for row in reader:
                        sec_raw = row.get("sector", "")
                        cname = row.get("corp_name", "")
                        ccode = row.get("\ufeffcorp_code") or row.get("corp_code")
                        if ccode and cname:
                            ccode_clean = ccode.strip()
                            self.corp_code_to_name[ccode_clean] = cname.strip()
                            self.corp_name_to_code[cname.strip()] = ccode_clean
                        if not sec_raw or not cname:
                            continue
                        canon = sec_raw.strip()
                        parts = re.split(r'[·,/]', sec_raw)
                        keys = [canon] + [p.strip() for p in parts if p.strip()]
                        for k in keys:
                            self.sector_canonical[k] = canon
                            if k not in self.sector_map:
                                self.sector_map[k] = []
                            if cname not in self.sector_map[k]:
                                self.sector_map[k].append(cname)

                # 유의어, 축약어, 시장 빈출 표현 및 집합형 수량 표현(3사/4사 등) 사전 전면 확장
                sector_synonyms = {
                    # 1. 반도체·전자부품
                    "반도체": "반도체·전자부품", "전자부품": "반도체·전자부품", "메모리": "반도체·전자부품",
                    "D램": "반도체·전자부품", "낸드": "반도체·전자부품", "HBM": "반도체·전자부품",
                    "파운드리": "반도체·전자부품", "칩메이커": "반도체·전자부품", "MLCC": "반도체·전자부품",
                    "기판": "반도체·전자부품", "카메라모듈": "반도체·전자부품", "반도체소부장": "반도체·전자부품",

                    # 2. 2차전지
                    "배터리": "2차전지", "이차전지": "2차전지", "2차전지": "2차전지", "배터리셀": "2차전지",
                    "양극재": "2차전지", "음극재": "2차전지", "전지": "2차전지", "배터리3사": "2차전지",
                    "배터리 3사": "2차전지", "K배터리": "2차전지",

                    # 3. 조선
                    "조선": "조선", "조선사": "조선", "조선3사": "조선", "조선 3사": "조선",
                    "선박": "조선", "조선업": "조선", "선박건조": "조선", "해양플랜트": "조선",
                    "LNG선": "조선", "컨테이너선": "조선",

                    # 4. 자동차·모빌리티
                    "자동차": "자동차·모빌리티", "완성차": "자동차·모빌리티", "모빌리티": "자동차·모빌리티",
                    "전기차": "자동차·모빌리티", "EV": "자동차·모빌리티", "현대차그룹": "자동차·모빌리티",
                    "차량부품": "자동차·모빌리티", "자율주행": "자동차·모빌리티", "자동차부품": "자동차·모빌리티",

                    # 5. 방산·항공우주
                    "방산": "방산·항공우주", "방위산업": "방산·항공우주", "K방산": "방산·항공우주",
                    "항공우주": "방산·항공우주", "우주항공": "방산·항공우주", "방산4사": "방산·항공우주",
                    "방산 4사": "방산·항공우주", "군수": "방산·항공우주", "무기체계": "방산·항공우주",
                    "지상무기": "방산·항공우주", "우주": "방산·항공우주",

                    # 6. 원전
                    "원전": "원전", "원자력": "원전", "원자력발전": "원전", "SMR": "원전",
                    "소형모듈원전": "원전", "원전수출": "원전", "체코원전": "원전", "원전주": "원전",

                    # 7. 전력기기
                    "전력기기": "전력기기", "변압기": "전력기기", "초고압변압기": "전력기기", "전력망": "전력기기",
                    "전력인프라": "전력기기", "송배전": "전력기기", "배전반": "전력기기", "전력설비": "전력기기",
                    "전력3사": "전력기기", "전력 3사": "전력기기",

                    # 8. 바이오·제약
                    "바이오": "바이오·제약", "제약": "바이오·제약", "신약": "바이오·제약",
                    "바이오시밀러": "바이오·제약", "CDMO": "바이오·제약", "제약바이오": "바이오·제약",
                    "바이오의약품": "바이오·제약", "임상": "바이오·제약", "K바이오": "바이오·제약", "치료제": "바이오·제약",

                    # 9. AI소프트웨어·플랫폼
                    "인공지능": "AI소프트웨어·플랫폼", "AI": "AI소프트웨어·플랫폼", "플랫폼": "AI소프트웨어·플랫폼",
                    "소프트웨어": "AI소프트웨어·플랫폼", "빅테크": "AI소프트웨어·플랫폼", "포털": "AI소프트웨어·플랫폼",
                    "인터넷기업": "AI소프트웨어·플랫폼", "IT서비스": "AI소프트웨어·플랫폼", "SI": "AI소프트웨어·플랫폼", "클라우드": "AI소프트웨어·플랫폼",

                    # 10. 게임
                    "게임": "게임", "게임사": "게임", "게임주": "게임", "온라인게임": "게임",
                    "모바일게임": "게임", "게임개발사": "게임", "신작게임": "게임",

                    # 11. 엔터테인먼트
                    "엔터": "엔터테인먼트", "엔터테인먼트": "엔터테인먼트", "엔터4사": "엔터테인먼트", "엔터 4사": "엔터테인먼트",
                    "기획사": "엔터테인먼트", "케이팝": "엔터테인먼트", "K-POP": "엔터테인먼트", "KPOP": "엔터테인먼트",
                    "음반": "엔터테인먼트", "음원": "엔터테인먼트", "아이돌": "엔터테인먼트",

                    # 12. 금융·보험
                    "금융": "금융·보험", "은행": "금융·보험", "금융지주": "금융·보험", "4대금융": "금융·보험",
                    "4대 금융": "금융·보험", "4대금융지주": "금융·보험", "시중은행": "금융·보험", "보험": "금융·보험",
                    "생명보험": "금융·보험", "손해보험": "금융·보험", "증권": "금융·보험", "증권사": "금융·보험",

                    # 13. 철강
                    "철강": "철강", "제철": "철강", "철강사": "철강", "봉형강": "철강", "열연": "철강", "후판": "철강", "특수강": "철강",

                    # 14. 비철금속
                    "비철금속": "비철금속", "제련": "비철금속", "아연": "비철금속", "동제련": "비철금속", "비철": "비철금속",

                    # 15. 신재생에너지
                    "신재생": "신재생에너지", "신재생에너지": "신재생에너지", "태양광": "신재생에너지", "수소": "신재생에너지",
                    "연료전지": "신재생에너지", "풍력": "신재생에너지", "친환경에너지": "신재생에너지",

                    # 16. 건설
                    "건설": "건설", "건설사": "건설", "플랜트": "건설", "토목": "건설", "주택": "건설", "엔지니어링": "건설", "건축": "건설",

                    # 17. 통신
                    "통신": "통신", "통신사": "통신", "이동통신": "통신", "통신3사": "통신", "통신 3사": "통신",
                    "이통3사": "통신", "이통 3사": "통신", "5G": "통신", "유무선통신": "통신",

                    # 18. 운송·물류
                    "운송": "운송·물류", "물류": "운송·물류", "해운": "운송·물류", "해운사": "운송·물류",
                    "선사": "운송·물류", "컨테이너": "운송·물류", "컨테이너선사": "운송·물류", "포워딩": "운송·물류",

                    # 19. 로봇
                    "로봇": "로봇", "협동로봇": "로봇", "휴머노이드": "로봇", "로보틱스": "로봇", "산업용로봇": "로봇",

                    # 20. 소비재·유통
                    "소비재": "소비재·유통", "유통": "소비재·유통", "화장품": "소비재·유통", "뷰티": "소비재·유통",
                    "식품": "소비재·유통", "가공식품": "소비재·유통", "대형마트": "소비재·유통", "리테일": "소비재·유통"
                }
                for syn, target in sector_synonyms.items():
                    if target in self.sector_map:
                        self.sector_canonical[syn] = target
                        self.sector_map.setdefault(syn, [])
                        for c in self.sector_map[target]:
                            if c not in self.sector_map[syn]:
                                self.sector_map[syn].append(c)
            except Exception as e:
                print(f"[DualEngineRetriever] universe.csv 섹터 로드 예외: {e}")

        # 2. Fast-Path 전용 초경량 정형 DB 연결 (disclosure_fastpath.db: 2.3MB)
        self.meta_db_path = os.path.join(base_dir, "db_chunks", "disclosure_fastpath.db")

        # 답변가능성 사전점검(answerability_check.py)이 참고할, DB에 실제 존재하는 공시 유형
        # 이름 목록 - universe_corps와 동일하게 서버 기동 시 한 번만 로드한다.
        self.known_doc_type_terms = load_known_doc_type_terms(self.meta_db_path)

        # 3. 100% 무결한 원문 3-Stage 하이브리드 검색기 초기화 (dart_chunks.db 기반)
        print("[Dual-Engine] 100% 원문 3-Stage Hybrid Retriever 초기화 중...")
        self.hybrid_searcher = HybridRetriever(base_dir)

        # 4. 1차 경량 LLM(HCX-005) Query Planner 설정
        self.api_key = os.environ.get("CLOVA_STUDIO_API_KEY", "")
        self.planner_url = "https://clovastudio.stream.ntruss.com/v3/chat-completions/HCX-005"
        print("[Dual-Engine] Dual-Engine Retriever (Fast-Path + Slow-Path + Query Planner) 준비 완료.")

    def extract_entities(self, query: str) -> Dict[str, Any]:
        """
        [3단계 기업명 추출 및 정규화 엔진 - 다중 기업 및 다개년 지원]
        1단계: 6자리 종목코드 매칭 (\b\d{6}\b)
        2단계: 70개사 통합 별칭 / 사명변경 이력 / 영문 티커 / 상장약칭 전수 매칭 (가장 긴 이름 우선 탐색 및 다중 검출)
        3단계: 공식 법인명 완전 매칭 및 미추출 시 글로벌 테마 fallback (corp_name = None)
        """
        entities = {
            "corp_name": None,
            "corp_names": [],
            "corp_code": None,
            "sector": None,
            "sectors": [],
            "year": None,
            "years": [],
            "year_relation": "exact",
            "quarter": None,
            "month": None,
            "filing_month": None,
            "doc_subtype": None,
            "inferred_doc_subtype": None,
            "terms": []
        }

        detected_corps = []
        matched_spans = []

        # 1-1단계: 8자리 DART 고유번호 탐색 (조사 부착 방어: (?<!\d)0\d{7}(?!\d))
        for dart_match in re.finditer(r'(?<!\d)(0\d{7})(?!\d)', query):
            d_code = dart_match.group(1)
            entities["corp_code"] = d_code
            if hasattr(self, "corp_code_to_name") and d_code in self.corp_code_to_name:
                cname = self.corp_code_to_name[d_code]
                if cname not in detected_corps:
                    detected_corps.append(cname)
                matched_spans.append(dart_match.span())

        # 1-2단계: 6자리 종목코드 탐색 (조사 부착 방어: (?<!\d)\d{6}(?!\d))
        for stock_match in re.finditer(r'(?<!\d)(\d{6})(?!\d)', query):
            code = stock_match.group(1)
            if code in self.corp_aliases:
                cname = self.corp_aliases[code]
                if cname not in detected_corps:
                    detected_corps.append(cname)
                matched_spans.append(stock_match.span())

        # 2단계: 사명변경 이력/별칭/약칭/영문 통합 매칭 (가장 긴 키워드 우선 탐색으로 부분 중복 방지)
        if self.corp_aliases:
            sorted_aliases = sorted(self.corp_aliases.keys(), key=len, reverse=True)
            for alias in sorted_aliases:
                if alias.isdigit() and len(alias) in (6, 8):
                    continue
                start = 0
                while True:
                    idx = query.find(alias, start)
                    if idx == -1:
                        break
                    span = (idx, idx + len(alias))
                    overlap = any(max(span[0], m[0]) < min(span[1], m[1]) for m in matched_spans)
                    if not overlap:
                        cname = self.corp_aliases[alias]
                        if cname not in detected_corps:
                            detected_corps.append(cname)
                        matched_spans.append(span)
                    start = idx + len(alias)

        # 3단계: 공식 법인명 / 상장명 매칭 (Fallback 및 추가 탐색)
        sorted_corps = sorted(list(self.universe_corps), key=len, reverse=True)
        for corp in sorted_corps:
            start = 0
            while True:
                idx = query.find(corp, start)
                if idx == -1:
                    break
                span = (idx, idx + len(corp))
                overlap = any(max(span[0], m[0]) < min(span[1], m[1]) for m in matched_spans)
                if not overlap:
                    if corp not in detected_corps:
                        detected_corps.append(corp)
                    matched_spans.append(span)
                start = idx + len(corp)

        # 4단계: 섹터/업종 매칭 (개별 기업명이 없거나 섹터/업종 키워드가 명시된 경우 자동 확장)
        # 기업 수 명시 탐색: 예: "3사", "4대", "2개사", "상위 3개" 등
        explicit_count = None
        count_m = re.search(r'(?<!\d)([1-9]\d?)\s*(?:개사|사|대|개\s*기업|대\s*기업)(?!\d)', query)
        if count_m:
            explicit_count = int(count_m.group(1))
        else:
            rank_m = re.search(r'상위\s*([1-9]\d?)\s*(?:개)?', query)
            if rank_m:
                explicit_count = int(rank_m.group(1))
            elif any(w in query for w in ["조선3사", "조선 3사", "통신3사", "통신 3사", "배터리3사", "배터리 3사", "전력3사", "전력 3사"]):
                explicit_count = 3
            elif any(w in query for w in ["4대금융", "4대은행", "방산4사", "방산 4사", "엔터4사", "엔터 4사", "현대차그룹"]):
                explicit_count = 4

        # 명시된 기업 수가 있으면 그 수대로, 명시되지 않은 포괄 섹터 질의는 상위 3개사로 기본 제한
        target_corp_count = explicit_count if explicit_count is not None else 3
        entities["target_corp_count"] = target_corp_count

        is_sector_context = any(w in query for w in ['섹터', '업종', '산업', '테마', '관련주', '기업', '기업들', '종목', '종목들', '3사', '4사', '그룹', '사들', '비교'])
        if getattr(self, "sector_map", None):
            sorted_sectors = sorted(self.sector_map.keys(), key=len, reverse=True)
            for sec in sorted_sectors:
                if sec in query:
                    canon_sec = getattr(self, "sector_canonical", {}).get(sec, sec)
                    entities["sector"] = canon_sec
                    if canon_sec not in entities["sectors"]:
                        entities["sectors"].append(canon_sec)
                    # 특정 기업명이 이미 명시된 질의는 섹터 키워드가 우연히 걸리더라도
                    # (예: "투자판단관련주요경영사항"에 '관련주'가 부분 문자열로 포함되는 경우)
                    # 관련 없는 동종업계 기업까지 확장하지 않는다 - 이미 지목된 기업만 본다.
                    if not detected_corps:
                        for c in self.sector_map[sec][:target_corp_count]:
                            if c not in detected_corps:
                                detected_corps.append(c)
                        if len(detected_corps) > target_corp_count and not any(corp in query for corp in self.universe_corps):
                            detected_corps = detected_corps[:target_corp_count]
                    break

        entities["corp_names"] = detected_corps
        entities["corp_name"] = detected_corps[0] if detected_corps else None
        if entities["corp_name"]:
            if not entities.get("corp_code"):
                entities["corp_code"] = getattr(self, "corp_name_to_code", {}).get(entities["corp_name"])


        # 2. 연도 및 분기 복합/단독 매칭
        extracted_years = []
        extracted_quarter = None

        # 2-1. 분기 + 2자리/4자리 연도 결합형 (1Q24, 24Q1, 2024.1Q, 2024-1Q 등)
        m_q_y = re.search(r'(?<!\w)([1-4])Q(2[0-6])(?!\d)', query, re.IGNORECASE)
        if m_q_y:
            extracted_quarter = int(m_q_y.group(1))
            extracted_years.append(int('20' + m_q_y.group(2)))

        m_y_q = re.search(r'(?<!\w)(2[0-6])Q([1-4])(?!\d)', query, re.IGNORECASE)
        if m_y_q:
            extracted_years.append(int('20' + m_y_q.group(1)))
            extracted_quarter = int(m_y_q.group(2))

        m_4y_q = re.search(r'(?<!\d)(20\d{2})[-./\s]*([1-4])Q(?!\d)', query, re.IGNORECASE)
        if m_4y_q:
            extracted_years.append(int(m_4y_q.group(1)))
            extracted_quarter = int(m_4y_q.group(2))

        # 2-2. 4자리 절대연도 매칭 (19xx, 20xx)
        for y in re.findall(r'\b(19\d{2}|20\d{2})\s*년?', query):
            extracted_years.append(int(y))

        # 2-3. 2자리 연도 매칭 ('24년, 24년 등 코퍼스 유효 연도 20~26년)
        for y in re.findall(r"(?<!\d)(?:['`’])?(2[0-6])\s*년", query):
            extracted_years.append(int('20' + y))

        # 2-4. 상대 시점 표현 인식 (명시적 연도가 없거나 상대 시점 표현 보강)
        if any(w in query for w in ['재작년', '전전년도', '전전년']):
            extracted_years.append(2023)
        elif any(w in query for w in ['작년', '전년', '직전년도', '직전 연도', '전년도']):
            extracted_years.append(2024)
        elif any(w in query for w in ['올해', '금년', '당해년도', '당해연도']):
            extracted_years.append(2025)

        if extracted_years:
            found_years = sorted(list(set(extracted_years)))
            entities["years"] = found_years
            entities["year"] = found_years[0] if len(found_years) == 1 else found_years[-1]

        # 2-5. 연도 관계 표현 인식 (특정 연도 / ~부터~까지 범위 / 이전 / 이후) 및 후보 연도 확장
        # - between: 두 연도 사이 모든 연도를 후보로 확장 (~부터~까지, ~에서~까지, 물결표 범위)
        # - before/after: 코퍼스 제공 범위 내에서 기준 연도보다 작거나/큰 모든 연도를 후보로 확장
        between_match = re.search(
            r'(19\d{2}|20\d{2}|2[0-6])\s*년?\s*(?:부터|에서)\s*.{0,10}?(19\d{2}|20\d{2}|2[0-6])\s*년?\s*까지', query
        )
        tilde_match = re.search(
            r'(19\d{2}|20\d{2}|2[0-6])\s*년?\s*[~-]\s*(19\d{2}|20\d{2}|2[0-6])\s*년?', query
        )
        range_match = between_match or tilde_match

        after_match = re.search(r'(19\d{2}|20\d{2}|2[0-6])\s*년?\s*(?:이후|이래|부터)', query)
        before_match = re.search(r'(19\d{2}|20\d{2}|2[0-6])\s*년?\s*이전', query)

        if re.search(r'최근\s*3\s*(?:개)?년', query):
            entities["year_relation"] = "between"
            entities["years"] = [2023, 2024, 2025]
        elif range_match:
            y1_str, y2_str = range_match.group(1), range_match.group(2)
            y1 = int('20' + y1_str) if len(y1_str) == 2 else int(y1_str)
            y2 = int('20' + y2_str) if len(y2_str) == 2 else int(y2_str)
            lo, hi = min(y1, y2), max(y1, y2)
            entities["year_relation"] = "between"
            entities["years"] = list(range(max(lo, SOFT_YEAR_FLOOR), min(hi, CORPUS_MAX_YEAR) + 1))
        elif before_match:
            ystr = before_match.group(1)
            target = int('20' + ystr) if len(ystr) == 2 else int(ystr)
            entities["year_relation"] = "before"
            entities["years"] = list(range(SOFT_YEAR_FLOOR, min(target, CORPUS_MAX_YEAR + 1)))
        elif after_match:
            ystr = after_match.group(1)
            target = int('20' + ystr) if len(ystr) == 2 else int(ystr)
            entities["year_relation"] = "after"
            entities["years"] = list(range(max(target, CORPUS_MIN_YEAR), CORPUS_MAX_YEAR + 1))

        if entities["year_relation"] != "exact":
            # 관계 표현으로 확장된 연도 리스트에 맞춰 대표 단일 연도(year)도 갱신
            entities["year"] = entities["years"][-1] if entities["years"] else None

        # 3. 분기/반기/연간 매칭
        if extracted_quarter:
            month_map = {1: (3, "quarter"), 2: (6, "half"), 3: (9, "quarter"), 4: (12, "annual")}
            entities["quarter"] = extracted_quarter
            entities["month"], entities["doc_subtype"] = month_map.get(extracted_quarter, (None, None))
        else:
            if "1분기" in query or "1Q" in query:
                entities["quarter"] = 1
                entities["month"] = 3
                entities["doc_subtype"] = "quarter"
            elif "2분기" in query or "2Q" in query or "상반기" in query or re.search(r'(?<!하)반기', query):
                entities["quarter"] = 2
                entities["month"] = 6
                entities["doc_subtype"] = "half"
            elif "3분기" in query or "3Q" in query:
                entities["quarter"] = 3
                entities["month"] = 9
                entities["doc_subtype"] = "quarter"
            elif any(w in query for w in ["4분기", "4Q", "하반기", "연간", "온기", "결산", "사업보고서"]):
                entities["quarter"] = 4
                entities["month"] = 12
                entities["doc_subtype"] = "annual"

        # 3-1-2. 수시공시(계약/자기주식/보유 등) 필터용 실제 달력월 - 위의 분기 기준월과는 다른 개념.
        # "2024년 1월에 처분한 자기주식" 같은 질의에서 '1월'을 못 잡으면 같은 해의 엉뚱한 달
        # 공시를 최신순으로 잘못 골라올 수 있다 (예: 4월 건을 1월로 착각해 반환).
        filing_month_match = re.search(r'(?<!\d)(1[0-2]|[1-9])\s*월(?!별)', query)
        if filing_month_match:
            entities["filing_month"] = int(filing_month_match.group(1))

        # 3-2. 수시/지분/주요사항 공시 세부 유형(doc_subtype) 정밀 추론
        inferred_subtype = None
        if any(w in query for w in ["해지", "계약해지", "공급계약해지", "계약 해지", "철회"]):
            inferred_subtype = "단일판매공급계약해지"
        elif any(w in query for w in ["계약", "수주", "공급계약", "단일판매"]) and "해지" not in query:
            inferred_subtype = "단일판매공급계약체결"
        elif any(w in query for w in ["시설투자", "신규투자", "공장증설", "공장 증설", "신규시설"]):
            inferred_subtype = "신규시설투자등"
        elif any(w in query for w in ["투자판단", "주요경영사항"]):
            inferred_subtype = "투자판단관련주요경영사항"
        elif any(w in query for w in ["대량보유", "5%보고", "지분보유", "주식대량보유", "대량보유상황보고서"]):
            inferred_subtype = "대량보유상황보고서"
        elif entities.get("doc_subtype") in ["annual", "quarter", "half"]:
            inferred_subtype = entities.get("doc_subtype")

        entities["inferred_doc_subtype"] = inferred_subtype
        if inferred_subtype and not entities.get("doc_subtype"):
            entities["doc_subtype"] = inferred_subtype

        # 4. 주요 계정과목/키워드 추출
        for term in DART_FINANCIAL_TERMS:
            if term in query:
                entities["terms"].append(term)

        return entities

    def _case1_financial(self, cur, corp: str, year: Optional[int], month: Optional[int], subtype: Optional[str], raw_query: str, entities: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """Case 1: 정기 재무제표 수치 질의 (분기 단독 실적 및 4분기 차액 자동 계산 탑재)"""
        if any(t in raw_query for t in ["매출", "영업수익", "수익", "영업이익", "당기순이익", "순이익", "실적", "자산", "부채", "부채비율"]):
            # 1-1. 4분기 단독 실적 질의 (연간 실적 - 3분기 누적 실적 차감 연산)
            if ("4분기" in raw_query or "4Q" in raw_query) and year:
                cur.execute("""
                    SELECT base_month, rcept_dt, revenue, operating_profit, doc_subtype, total_assets, total_liabilities
                    FROM periodic_disclosures
                    WHERE corp_name = ? AND base_year = ? AND base_month IN (9, 12)
                    ORDER BY base_month ASC
                """, (corp, year))
                q_rows = {r[0]: r for r in cur.fetchall()}

                if 12 in q_rows and 9 in q_rows:
                    ann = q_rows[12]
                    q3 = q_rows[9]
                    ann_dt_str, q3_dt_str = str(ann[1]), str(q3[1])
                    ann_dt = f"{ann_dt_str[:4]}.{ann_dt_str[4:6]}.{ann_dt_str[6:]}" if len(ann_dt_str) == 8 else ann_dt_str
                    q3_dt = f"{q3_dt_str[:4]}.{q3_dt_str[4:6]}.{q3_dt_str[6:]}" if len(q3_dt_str) == 8 else q3_dt_str

                    pure_4q_rev = (ann[2] - q3[2]) if (ann[2] is not None and q3[2] is not None) else None
                    pure_4q_op = (ann[3] - q3[3]) if (ann[3] is not None and q3[3] is not None) else None

                    context_str = (
                        f"[근거: {corp} 사업보고서 ({ann_dt}) | 목차: III. 재무에 관한 사항 > 요약 재무정보, {corp} 분기보고서 ({q3_dt}) | 목차: III. 재무에 관한 사항 > 요약 재무정보]\n"
                        f"[회계 기준 안내: DART 공시에는 4분기 단독 보고서가 없으므로, 연간 사업보고서(12개월) 실적에서 3분기보고서(9개월 누적) 실적을 차감하여 순수 4분기(10~12월 3개월) 실적을 자동 산출함]\n"
                        f"| 과목 | {year}년 연간 (12개월) | {year}년 3분기 누적 (9개월) | {year}년 순수 4분기 (3개월 단독) | 한글 환산 (4분기 단독) |\n"
                        f"| --- | --- | --- | --- | --- |\n"
                        f"| 매출액 | {ann[2]:,} | {q3[2]:,} | {pure_4q_rev:,} | {format_currency_krw(pure_4q_rev)} |\n"
                        f"| 영업이익 | {ann[3]:,} | {q3[3]:,} | {pure_4q_op:,} | {format_currency_krw(pure_4q_op)} |\n"
                        f"| 자산총계 (기말) | {ann[5]:,} | - | {ann[5]:,} | {format_currency_krw(ann[5])} |\n"
                        f"| 부채총계 (기말) | {ann[6]:,} | - | {ann[6]:,} | {format_currency_krw(ann[6])} |"
                    )
                    return {
                        "source": "structured_sql_quarter_calc",
                        "corp_name": corp,
                        "context": context_str,
                        "raw_data": {"annual": ann, "q3_cum": q3, "pure_4q_rev": pure_4q_rev, "pure_4q_op": pure_4q_op}
                    }

            # 1-2. 3분기 단독/누적 실적 질의 (3분기 누적 9개월치와 반기 6개월 누적 차감 3개월 단독치 동시 제공)
            if ("3분기" in raw_query or "3Q" in raw_query) and year:
                cur.execute("""
                    SELECT base_month, rcept_dt, revenue, operating_profit, doc_subtype, total_assets, total_liabilities, debt_ratio_pct
                    FROM periodic_disclosures
                    WHERE corp_name = ? AND base_year = ? AND base_month IN (6, 9)
                    ORDER BY base_month ASC
                """, (corp, year))
                q_rows = {r[0]: r for r in cur.fetchall()}

                if 9 in q_rows:
                    q3 = q_rows[9]
                    q3_dt_str = str(q3[1])
                    q3_dt = f"{q3_dt_str[:4]}.{q3_dt_str[4:6]}.{q3_dt_str[6:]}" if len(q3_dt_str) == 8 else q3_dt_str

                    pure_3q_rev = None
                    pure_3q_op = None
                    extra_src = ""

                    if 6 in q_rows:
                        h = q_rows[6]
                        h_dt_str = str(h[1])
                        h_dt = f"{h_dt_str[:4]}.{h_dt_str[4:6]}.{h_dt_str[6:]}" if len(h_dt_str) == 8 else h_dt_str
                        extra_src = f", {corp} 반기보고서 ({h_dt}) | 목차: III. 재무에 관한 사항 > 요약 재무정보"
                        pure_3q_rev = (q3[2] - h[2]) if (q3[2] is not None and h[2] is not None) else None
                        pure_3q_op = (q3[3] - h[3]) if (q3[3] is not None and h[3] is not None) else None

                    pure_rev_disp = f"{pure_3q_rev:,}" if pure_3q_rev is not None else "-"
                    pure_op_disp = f"{pure_3q_op:,}" if pure_3q_op is not None else "-"

                    context_str = (
                        f"[근거: {corp} 분기보고서 ({q3_dt}) | 목차: III. 재무에 관한 사항 > 요약 재무정보{extra_src}]\n"
                        f"[회계 기준 안내: 3분기보고서의 요약재무정보는 연초부터 9개월간의 누적 실적이며, 반기보고서(6개월 누적)를 차감한 3분기 당해 3개월 단독 실적을 함께 제공함]\n"
                        f"| 과목 | 3분기 누적 (1~9월 9개월) | 3분기 단독 (7~9월 3개월) | 한글 환산 (3분기 단독) | 한글 환산 (3분기 누적) |\n"
                        f"| --- | --- | --- | --- | --- |\n"
                        f"| 매출액 | {q3[2]:,} | {pure_rev_disp} | {format_currency_krw(pure_3q_rev)} | {format_currency_krw(q3[2])} |\n"
                        f"| 영업이익 | {q3[3]:,} | {pure_op_disp} | {format_currency_krw(pure_3q_op)} | {format_currency_krw(q3[3])} |\n"
                        f"| 자산총계 | {q3[5]:,} | - | - | {format_currency_krw(q3[5])} |\n"
                        f"| 부채총계 | {q3[6]:,} | - | - | {format_currency_krw(q3[6])} |\n"
                        f"| 부채비율 | {q3[7]}% | - | - | {q3[7]}% |"
                    )
                    return {
                        "source": "structured_sql_quarter_calc",
                        "corp_name": corp,
                        "context": context_str,
                        "raw_data": {"q3_cum": q3, "pure_3q_rev": pure_3q_rev, "pure_3q_op": pure_3q_op}
                    }

            # 1-3. 2분기 단독/반기 실적 질의 (반기 누적 6개월치와 1분기 3개월 차감 2분기 단독치 동시 제공)
            if ("2분기" in raw_query or "2Q" in raw_query) and year:
                cur.execute("""
                    SELECT base_month, rcept_dt, revenue, operating_profit, doc_subtype, total_assets, total_liabilities, debt_ratio_pct
                    FROM periodic_disclosures
                    WHERE corp_name = ? AND base_year = ? AND base_month IN (3, 6)
                    ORDER BY base_month ASC
                """, (corp, year))
                q_rows = {r[0]: r for r in cur.fetchall()}

                if 6 in q_rows:
                    h = q_rows[6]
                    h_dt_str = str(h[1])
                    h_dt = f"{h_dt_str[:4]}.{h_dt_str[4:6]}.{h_dt_str[6:]}" if len(h_dt_str) == 8 else h_dt_str

                    pure_2q_rev = None
                    pure_2q_op = None
                    extra_src = ""

                    if 3 in q_rows:
                        q1 = q_rows[3]
                        q1_dt_str = str(q1[1])
                        q1_dt = f"{q1_dt_str[:4]}.{q1_dt_str[4:6]}.{q1_dt_str[6:]}" if len(q1_dt_str) == 8 else q1_dt_str
                        extra_src = f", {corp} 분기보고서 ({q1_dt}) | 목차: III. 재무에 관한 사항 > 요약 재무정보"
                        pure_2q_rev = (h[2] - q1[2]) if (h[2] is not None and q1[2] is not None) else None
                        pure_2q_op = (h[3] - q1[3]) if (h[3] is not None and q1[3] is not None) else None

                    pure_rev_disp = f"{pure_2q_rev:,}" if pure_2q_rev is not None else "-"
                    pure_op_disp = f"{pure_2q_op:,}" if pure_2q_op is not None else "-"

                    context_str = (
                        f"[근거: {corp} 반기보고서 ({h_dt}) | 목차: III. 재무에 관한 사항 > 요약 재무정보{extra_src}]\n"
                        f"[회계 기준 안내: 반기보고서의 요약재무정보는 1~6월 누적 실적이며, 1분기보고서(3개월)를 차감한 2분기 당해 3개월 단독 실적을 함께 제공함]\n"
                        f"| 과목 | 반기 누적 (1~6월 6개월) | 2분기 단독 (4~6월 3개월) | 한글 환산 (2분기 단독) | 한글 환산 (반기 누적) |\n"
                        f"| --- | --- | --- | --- | --- |\n"
                        f"| 매출액 | {h[2]:,} | {pure_rev_disp} | {format_currency_krw(pure_2q_rev)} | {format_currency_krw(h[2])} |\n"
                        f"| 영업이익 | {h[3]:,} | {pure_op_disp} | {format_currency_krw(pure_2q_op)} | {format_currency_krw(h[3])} |\n"
                        f"| 자산총계 | {h[5]:,} | - | - | {format_currency_krw(h[5])} |\n"
                        f"| 부채총계 | {h[6]:,} | - | - | {format_currency_krw(h[6])} |\n"
                        f"| 부채비율 | {h[7]}% | - | - | {h[7]}% |"
                    )
                    return {
                        "source": "structured_sql_quarter_calc",
                        "corp_name": corp,
                        "context": context_str,
                        "raw_data": {"half_cum": h, "pure_2q_rev": pure_2q_rev, "pure_2q_op": pure_2q_op}
                    }

            # 1-4. 일반 단건 정기공시 조회 (1분기 단독, 연간 총실적 등)
            sql = "SELECT corp_name, base_year, base_month, doc_subtype, rcept_dt, revenue, operating_profit, total_assets, total_liabilities, debt_ratio_pct, doc_id FROM periodic_disclosures WHERE corp_name = ?"
            params = [corp]
            if year:
                sql += " AND base_year = ?"
                params.append(year)
            if month:
                sql += " AND base_month = ?"
                params.append(month)
            elif subtype:
                sql += " AND doc_subtype = ?"
                params.append(subtype)

            sql += " ORDER BY rcept_dt DESC LIMIT 1"
            cur.execute(sql, params)
            row = cur.fetchone()
            if row and (row[5] is not None or row[6] is not None):
                # 비정상 파싱 이상치 방어 (매출액이 0보다 크고 1,000백만원 미만인 경우 RAG로 안전 폴백)
                if row[5] is not None and 0 < row[5] < 1000:
                    return None

                dt_str = str(row[4])
                dt_fmt = f"{dt_str[:4]}.{dt_str[4:6]}.{dt_str[6:]}" if len(dt_str) == 8 else dt_str
                rep_name = "사업보고서" if row[3] == "annual" else ("반기보고서" if row[3] == "half" else "분기보고서")
                period_name = f"{row[1]}년 연간" if row[3] == "annual" else (f"{row[1]}년 반기" if row[3] == "half" else f"{row[1]}년 {row[2]//3}분기")

                year_scope_line = (
                    f"{_year_scope_notice([row[1]])}\n" if entities.get("year_relation") != "exact" else ""
                )
                context_str = (
                    f"[근거: {row[0]} {rep_name} ({dt_fmt}) | 목차: III. 재무에 관한 사항 > 요약 재무정보]\n"
                    f"{year_scope_line}"
                    f"[공시 대상 기간: {period_name} 결산 실적 (공시 제출일자: {dt_fmt})]\n"
                    f"| 과목 | {period_name} 실적 (백만원) | 한글 환산 |\n"
                    f"| --- | --- | --- |\n"
                    f"| 매출액 | {row[5]:,} | {format_currency_krw(row[5])} |\n"
                    f"| 영업이익 | {row[6]:,} | {format_currency_krw(row[6])} |\n"
                    f"| 자산총계 | {row[7]:,} | {format_currency_krw(row[7])} |\n"
                    f"| 부채총계 | {row[8]:,} | {format_currency_krw(row[8])} |\n"
                    f"| 부채비율 | {row[9]}% | {row[9]}% |"
                )
                return {
                    "source": "structured_sql",
                    "corp_name": row[0],
                    "rcept_dt": dt_fmt,
                    "doc_title": rep_name,
                    "section_path": "III. 재무에 관한 사항 > 요약 재무정보",
                    "context": context_str,
                    "raw_data": {
                        "revenue": row[5],
                        "operating_profit": row[6],
                        "assets": row[7],
                        "liabilities": row[8],
                        "debt_ratio": row[9]
                    }
                }
            else:
                # 해당 기업의 공시가 존재하지 않는 연도/분기인지 확인
                cur.execute("SELECT MIN(base_year), MAX(base_year) FROM periodic_disclosures WHERE corp_name = ?", (corp,))
                y_range = cur.fetchone()
                if y_range and y_range[0] is not None:
                    min_y, max_y = y_range[0], y_range[1]
                    if year and (year < min_y or year > max_y or (year == max_y and month and month > 3)):
                        return {
                            "source": "structured_unconfirmed_defense",
                            "corp_name": corp,
                            "context": f"(검색된 공시 데이터셋에 {corp}의 {year}년 공시 문서 없음 - 확인할 수 없음)",
                            "raw_data": None
                        }
        return None

    def _case2_contract(self, cur, corp: str, year: Optional[int], raw_query: str,
                         filing_month: Optional[int] = None) -> Optional[Dict[str, Any]]:
        """Case 2: 수시공시 계약 질의 (공급계약, 수주)"""
        if any(t in raw_query for t in ["계약", "수주", "공급"]):
            sql = (
                "SELECT corp_name, doc_subtype, rcept_dt, title, contract_amount, counterparty, "
                "contract_start_date, contract_end_date, sales_ratio_pct, cancel_reason, investment_purpose "
                "FROM exchange_disclosures WHERE corp_name = ? AND contract_amount IS NOT NULL"
            )
            params = [corp]
            if year and filing_month:
                sql += " AND rcept_dt LIKE ?"
                params.append(f"{year}-{filing_month:02d}%")
            elif year:
                sql += " AND rcept_dt LIKE ?"
                params.append(f"{year}%")
            sql += " ORDER BY rcept_dt DESC LIMIT 1"
            cur.execute(sql, params)
            row = cur.fetchone()
            columns = [d[0] for d in cur.description]  # render_row용 - 아래에서 다른 쿼리 실행 전에 미리 확보
            # 특정 월을 지정했는데 그 달엔 해당 공시가 없으면, 다른 달 공시를 조용히 대신
            # 반환하지 않는다 (예: 1월을 물었는데 4월 건을 대신 주면 안 됨) - 그 해에 다른
            # 공시가 있는지까지 확인해서 명확히 "확인 불가"로 안내한다.
            if not row and year and filing_month:
                cur.execute(
                    "SELECT 1 FROM exchange_disclosures WHERE corp_name = ? AND contract_amount IS NOT NULL AND rcept_dt LIKE ? LIMIT 1",
                    (corp, f"{year}%")
                )
                if cur.fetchone():
                    return {
                        "source": "structured_unconfirmed_defense",
                        "corp_name": corp,
                        "context": f"(검색된 공시 데이터셋에 {corp}의 {year}년 {filing_month}월 계약 관련 공시 없음 - 확인할 수 없음. 같은 해 다른 월의 공시는 존재하나 질의한 시점과 일치하지 않아 반환하지 않음)",
                        "raw_data": None
                    }
            if row and row[4] is not None:
                dt_str = str(row[2])
                dt_fmt = f"{dt_str[:4]}.{dt_str[4:6]}.{dt_str[6:]}" if len(dt_str) == 8 else dt_str
                amt_won = row[4]
                sec_path = f"주요사항보고서 > {row[1]}"

                body = render_row(columns, row, CONTRACT_LABELS, raw_query)
                context_str = (
                    f"[근거: {row[0]} {row[1]} ({dt_fmt}) | 목차: {sec_path}]\n"
                    f"| 항목 | 내용 |\n"
                    f"| --- | --- |\n"
                    f"{body}"
                )
                return {
                    "source": "structured_sql",
                    "corp_name": row[0],
                    "rcept_dt": dt_fmt,
                    "doc_title": row[1],
                    "section_path": sec_path,
                    "context": context_str,
                    "raw_data": {"contract_amount": amt_won, "partner": row[5]}
                }
        return None

    def _case3_treasury(self, cur, corp: str, year: Optional[int], raw_query: str,
                         filing_month: Optional[int] = None) -> Optional[Dict[str, Any]]:
        """Case 3: 자사주 취득/처분 질의"""
        if any(t in raw_query for t in ["자사주", "자기주식"]):
            # v2 스키마의 major_treasury_stocks에는 rcept_dt가 없어 disclosures와 JOIN해서 가져온다
            # (테이블명·나머지 컬럼명은 옛 스키마와 동일해 별도 호환 뷰 없이 조인만 추가).
            # buyback_amount IS NOT NULL을 반드시 포함: 신탁계약 체결/해지 결정처럼 실제 취득·처분
            # 금액이 없는 공시가 같은 달에 더 최근 날짜로 섞여 있으면 ORDER BY ... LIMIT 1이 그
            # 빈 값 행을 먼저 골라 정상 데이터가 있는데도 조회 실패한 것처럼 되는 사례가 있었다.
            sql = (
                "SELECT mts.corp_name, mts.doc_subtype, d.rcept_dt, mts.buyback_amount, mts.share_count, "
                "mts.purpose, mts.action_type, mts.method, mts.broker_name, mts.doc_id "
                "FROM major_treasury_stocks mts JOIN disclosures d ON d.doc_id = mts.doc_id "
                "WHERE mts.corp_name = ? AND mts.buyback_amount IS NOT NULL"
            )
            params = [corp]
            # 질의가 "취득"/"처분" 중 하나를 명시했으면 그 행위로 한정한다 - 그렇지 않으면
            # ORDER BY rcept_dt DESC LIMIT 1이 반대 행위의 더 최근 공시를 집어 (실측 버그:
            # "최근 자기주식 취득 결정 시 위탁투자중개업자는?" 질의에 현대모비스의 가장 최근
            # 취득 공시(2025-07-25, 현대차증권)가 아니라 그보다 늦은 처분 공시(브로커 미기재)가
            # 뽑혀서 "확인되지 않음"으로 오답했다.
            if "처분" in raw_query and "취득" not in raw_query:
                sql += " AND mts.action_type = '처분'"
            elif "취득" in raw_query and "처분" not in raw_query:
                sql += " AND mts.action_type = '취득'"
            if year and filing_month:
                sql += " AND d.rcept_dt LIKE ?"
                params.append(f"{year}-{filing_month:02d}%")
            elif year:
                sql += " AND d.rcept_dt LIKE ?"
                params.append(f"{year}%")
            sql += " ORDER BY d.rcept_dt DESC LIMIT 1"
            cur.execute(sql, params)
            row = cur.fetchone()
            columns = [d[0] for d in cur.description]  # render_row용 - 아래에서 다른 쿼리 실행 전에 미리 확보
            # 특정 월을 지정했는데 그 달엔 공시가 없으면, 같은 해 다른 달 공시를 조용히
            # 대신 반환하지 않는다 (실측 버그: "1월"을 물었는데 "4월" 건이 반환된 사례 있었음).
            if not row and year and filing_month:
                cur.execute(
                    "SELECT 1 FROM major_treasury_stocks mts JOIN disclosures d ON d.doc_id = mts.doc_id "
                    "WHERE mts.corp_name = ? AND mts.buyback_amount IS NOT NULL AND d.rcept_dt LIKE ? LIMIT 1",
                    (corp, f"{year}%")
                )
                if cur.fetchone():
                    return {
                        "source": "structured_unconfirmed_defense",
                        "corp_name": corp,
                        "context": f"(검색된 공시 데이터셋에 {corp}의 {year}년 {filing_month}월 자기주식 관련 공시 없음 - 확인할 수 없음. 같은 해 다른 월의 공시는 존재하나 질의한 시점과 일치하지 않아 반환하지 않음)",
                        "raw_data": None
                    }
            if row and row[3] is not None:
                dt_str = str(row[2])
                dt_fmt = f"{dt_str[:4]}.{dt_str[4:6]}.{dt_str[6:]}" if len(dt_str) == 8 else dt_str
                # v2는 취득/처분 여부(action_type)를 실측하므로 라벨을 실제 행위에 맞게 표기한다
                # (구 스키마는 이 구분이 없어 '취득'으로 고정 표기했었음).
                action = row[6] if row[6] else "취득"
                sec_path = f"주요사항보고서 > {row[1]}"

                body = render_row(columns, row, TREASURY_LABELS, raw_query, action=action,
                                   skip={"corp_name", "doc_subtype", "rcept_dt", "action_type", "doc_id"})
                # purpose는 목적 미기재 시 통상적인 기본 사유로 보완 (다른 필드는 보완하지 않음 -
                # 목적만 DART 서식상 관용적으로 "주주가치 제고" 등이 실제로 흔한 기본값이기 때문).
                if row[5] is None and f"{action}목적" not in body:
                    body += f"\n| {action}목적 | 주주가치 제고 및 주가 안정 |"
                context_str = (
                    f"[근거: {row[0]} {row[1]} ({dt_fmt}) | 목차: {sec_path}]\n"
                    f"| 구분 | 내용 |\n"
                    f"| --- | --- |\n"
                    f"{body}"
                )
                return {
                    "source": "structured_sql",
                    "corp_name": row[0],
                    "rcept_dt": dt_fmt,
                    "doc_title": row[1],
                    "section_path": sec_path,
                    "context": context_str,
                    "doc_id": row[9]
                }
        return None

    def _case4_holding(self, cur, corp: str, year: Optional[int], raw_query: str,
                        relative_filter: Optional[str] = None) -> Optional[Dict[str, Any]]:
        """Case 4: 대량보유상황보고서 질의 (보유비율 변동, 보고자, 특별관계자) - v2 신규 Fast-Path.
        relative_filter가 주어지면(예: "삼성전자의 특별관계자 삼성생명보험은?"), 그 이름은
        독립된 비교 대상 기업이 아니라 corp의 공시 '안에서' 찾을 특정 관계자로 취급한다."""
        if relative_filter or any(t in raw_query for t in ["대량보유", "보유상황", "보유비율", "지분율", "특별관계자", "최대주주", "보유목적"]):
            sql = (
                "SELECT hs.corp_name, d.rcept_dt, hs.head_reporter_name, hs.reporter_relation, "
                "hs.report_reason, hs.holding_purpose, hs.prev_shares_count, hs.prev_ratio_pct, "
                "hs.curr_shares_count, hs.curr_ratio_pct, hs.doc_id "
                "FROM holding_summary hs JOIN disclosures d ON d.doc_id = hs.doc_id "
                "WHERE hs.corp_name = ?"
            )
            params = [corp]
            if year:
                sql += " AND d.rcept_dt LIKE ?"
                params.append(f"{year}%")
            sql += " ORDER BY d.rcept_dt DESC LIMIT 1"
            cur.execute(sql, params)
            row = cur.fetchone()
            # render_row용 컬럼 목록은 반드시 여기서 미리 확보한다 - 바로 아래에서 특별관계자
            # 목록을 조회하는 두 번째 쿼리를 같은 cursor로 실행하는데, 그 뒤에 cur.description을
            # 읽으면 그 두 번째 쿼리의 컬럼(name, entity_type, ...)으로 덮어써져서 값과 라벨이
            # 어긋나는 사고가 실측으로 확인됐다 (예: 보유비율 칸에 보고사유 텍스트가 들어감).
            columns = [d[0] for d in cur.description]
            if row:
                dt_str = str(row[1])
                dt_fmt = f"{dt_str[:4]}.{dt_str[4:6]}.{dt_str[6:]}" if len(dt_str) == 8 else dt_str
                doc_id = row[10]

                # relation("보고자와의 구체적 관계")과 issuer_relation("발행회사와의 관계")은
                # DART 원문 표에서 서로 다른 별개 컬럼이라 값이 다를 수 있다(실측: 삼성생명보험은
                # 보고자와의 관계=계열회사, 발행회사(삼성전자)와의 관계=최대주주) - 둘 다 노출해
                # 질문이 어느 쪽을 묻는지에 따라 LLM이 올바른 컬럼을 골라 답하게 한다.
                if relative_filter:
                    # 특정 관계자 이름을 콕 집어 물었으면 그 사람/법인만(부분일치 포함) 찾는다 -
                    # 상위 5명 안에 없을 수도 있으므로 순위 제한 없이 이름으로 직접 조회.
                    cur.execute(
                        "SELECT name, entity_type, relation, issuer_relation, curr_shares_count, curr_ratio_pct "
                        "FROM holding_relatives WHERE doc_id = ? AND name LIKE ?",
                        (doc_id, f"%{relative_filter}%")
                    )
                else:
                    cur.execute(
                        "SELECT name, entity_type, relation, issuer_relation, curr_shares_count, curr_ratio_pct "
                        "FROM holding_relatives WHERE doc_id = ? ORDER BY curr_shares_count DESC LIMIT 5",
                        (doc_id,)
                    )
                relatives = cur.fetchall()
                if relative_filter and not relatives:
                    return {
                        "source": "structured_unconfirmed_defense",
                        "corp_name": corp,
                        "context": f"(검색된 {corp} 대량보유상황보고서({dt_fmt})의 특별관계자 목록에서 '{relative_filter}'를 찾을 수 없음 - 확인할 수 없음)",
                        "raw_data": None
                    }
                relatives_lines = "\n".join(
                    f"| {r[0]} | {r[1] or '-'} | {r[2] or '-'} | {r[3] or '-'} | "
                    f"{f'{r[4]:,}' if r[4] is not None else '-'} | {f'{r[5]}%' if r[5] is not None else '-'} |"
                    for r in relatives
                )

                sec_path_summary = "대량보유상황보고서 > 보유주식등의 수 및 보유비율"
                # 이 표는 두 섹션의 값을 합쳐 만든 것이다 - 구분/보고자와의 관계/발행회사와의 관계는
                # "제1부 > 나.특별관계자 > (1) 특별관계자 개요"에서, 보유주식수·보유비율은 별도 표인
                # "제2부 대량보유내역 > 1. 보고자 및 특별관계자별 보유내역 > 가. 주식등의 종류별
                # 보유내역"에서 이름으로 매칭해 가져온다 (실측 확인: 보유비율 질의를 "특별관계자
                # 개요" 섹션 하나로만 인용하면 실제 수치 출처가 빠져 부정확하다).
                sec_path_relatives = (
                    "대량보유상황보고서 > 제1부 보고의 개요 > 2. 대량보유자에 관한 사항 > "
                    "나. 특별관계자 > (1) 특별관계자 개요 (구분/관계) 및 "
                    "제2부 대량보유내역 > 1. 보고자 및 특별관계자별 보유내역 > "
                    "가. 주식등의 종류별 보유내역 (보유주식수/비율)"
                )
                body = render_row(columns, row, HOLDING_SUMMARY_LABELS, raw_query)
                context_str = (
                    f"[근거: {row[0]} 대량보유상황보고서 ({dt_fmt}) | 목차: {sec_path_summary}]\n"
                    f"| 항목 | 내용 |\n"
                    f"| --- | --- |\n"
                    f"{body}"
                )
                if relatives:
                    context_str += (
                        f"\n\n[근거: {row[0]} 대량보유상황보고서 ({dt_fmt}) | 목차: {sec_path_relatives}]\n"
                        f"| 특별관계자 | 구분 | 보고자와의 관계 | 발행회사와의 관계 | 보유주식수 | 보유비율 |\n"
                        f"| --- | --- | --- | --- | --- | --- |\n{relatives_lines}"
                    )
                return {
                    "source": "structured_sql",
                    "corp_name": row[0],
                    "rcept_dt": dt_fmt,
                    "doc_title": "대량보유상황보고서",
                    "section_path": sec_path_summary,
                    "context": context_str,
                    "raw_data": {"prev_ratio": row[7], "curr_ratio": row[9]}
                }
        return None

    def _case5_capital_raising(self, cur, corp: str, year: Optional[int], raw_query: str) -> Optional[Dict[str, Any]]:
        """Case 5: 전환사채(CB)/신주인수권부사채(BW)/유상증자 등 자금조달 질의 - v2 신규 Fast-Path."""
        if any(t in raw_query for t in ["전환사채", "신주인수권부사채", "교환사채", "유상증자", "무상증자", "CB", "BW"]):
            sql = (
                "SELECT mcr.corp_name, mcr.doc_subtype, d.rcept_dt, mcr.raised_amount, mcr.issue_price, "
                "mcr.conversion_price, mcr.interest_rate, mcr.fund_purpose, mcr.payment_date, mcr.maturity_date, "
                "mcr.doc_id "
                "FROM major_capital_raisings mcr JOIN disclosures d ON d.doc_id = mcr.doc_id "
                "WHERE mcr.corp_name = ?"
            )
            params = [corp]
            if year:
                sql += " AND d.rcept_dt LIKE ?"
                params.append(f"{year}%")
            sql += " ORDER BY d.rcept_dt DESC LIMIT 1"
            cur.execute(sql, params)
            row = cur.fetchone()
            columns = [d[0] for d in cur.description]
            if row and row[3] is not None:
                dt_str = str(row[2])
                dt_fmt = f"{dt_str[:4]}.{dt_str[4:6]}.{dt_str[6:]}" if len(dt_str) == 8 else dt_str
                sec_path = f"주요사항보고서 > {row[1]}"
                body = render_row(columns, row, CAPITAL_RAISING_LABELS, raw_query, skip={"doc_id"})
                context_str = (
                    f"[근거: {row[0]} {row[1]} ({dt_fmt}) | 목차: {sec_path}]\n"
                    f"| 항목 | 내용 |\n"
                    f"| --- | --- |\n"
                    f"{body}"
                )
                return {
                    "source": "structured_sql",
                    "corp_name": row[0],
                    "rcept_dt": dt_fmt,
                    "doc_title": row[1],
                    "section_path": sec_path,
                    "context": context_str.rstrip(),
                    "raw_data": {"raised_amount": row[3]},
                    "doc_id": row[10]
                }
        return None

    def query_structured_db(self, entities: Dict[str, Any], raw_query: str) -> Optional[Dict[str, Any]]:
        """정형 DB (disclosure_database.db) 0.001초 Fast-Path 조회 (다중 기업 및 다개년 지원)"""
        corp_names = entities.get("corp_names", [])
        corp = entities.get("corp_name")
        years = entities.get("years", [])
        year = entities.get("year")
        month = entities.get("month")
        filing_month = entities.get("filing_month")
        subtype = entities.get("doc_subtype")

        # 연도가 명시되었는데 제공된 코퍼스 연도 범위(2023~2026) 밖인 경우 조회 차단
        if years and any(y < 2023 or y > 2026 for y in years):
            return None
        if year is not None and (year < 2023 or year > 2026):
            return None

        if not corp_names and not corp:
            return None
        if not os.path.exists(self.meta_db_path):
            return None

        conn = sqlite3.connect(self.meta_db_path)
        cur = conn.cursor()

        try:
            try:
                from agent.financial_calculator import FinancialCalculator
            except ModuleNotFoundError:
                from financial_calculator import FinancialCalculator
            
            # Case Multi-Corp: N개(2개 이상) 기업 간 정형 실적 비교 질의 (예: "2024년 삼성전자와 SK하이닉스 매출액 비교", "조선 3사 실적 비교", "반도체 기업 실적 비교")
            if len(corp_names) >= 2 and any(t in raw_query for t in ["매출", "영업수익", "수익", "영업이익", "당기순이익", "순이익", "실적", "자산", "부채"]):
                target_y = year if year else 2024
                ph = ",".join("?" for _ in corp_names)

                cur.execute(f"""
                    SELECT p.corp_name, p.base_year, p.rcept_dt, p.revenue, p.operating_profit, p.doc_subtype, p.total_assets, p.total_liabilities
                    FROM periodic_disclosures p
                    INNER JOIN (
                        SELECT corp_name, MAX(rcept_dt) as max_dt
                        FROM periodic_disclosures
                        WHERE corp_name IN ({ph}) AND base_year = ?
                        GROUP BY corp_name
                    ) m ON p.corp_name = m.corp_name AND p.rcept_dt = m.max_dt
                    WHERE p.corp_name IN ({ph}) AND p.base_year = ?
                """, corp_names + [target_y] + corp_names + [target_y])
                rows = {r[0]: r for r in cur.fetchall()}

                valid_corps_data = []
                for c in corp_names:
                    if c in rows:
                        r = rows[c]
                        if r[3] is not None and 0 < r[3] < 1000:
                            continue
                        dt_str = str(r[2])
                        dt_fmt = f"{dt_str[:4]}.{dt_str[4:6]}.{dt_str[6:]}" if len(dt_str) == 8 else dt_str
                        rep = "사업보고서" if r[5] == "annual" else ("반기보고서" if r[5] == "half" else "분기보고서")
                        valid_corps_data.append({
                            "corp_name": c,
                            "year": r[1],
                            "dt": dt_fmt,
                            "rep_name": rep,
                            "revenue": r[3],
                            "op": r[4],
                            "assets": r[6],
                            "liabilities": r[7]
                        })

                if len(valid_corps_data) >= 2:
                    comp_context = FinancialCalculator.format_n_corp_comparison(valid_corps_data, year=target_y)
                    c_all_names = ", ".join(c["corp_name"] for c in valid_corps_data)
                    return {
                        "source": "structured_multi_corp_calculator",
                        "corp_name": c_all_names,
                        "context": comp_context,
                        "raw_data": valid_corps_data
                    }
                else:
                    return None


            # Case Multi-Year (3개년 이상 실적 추이 질의)
            # 주의: "변화"/"추이" 같은 단어는 "핵심 사업이 어떻게 변화했는지"처럼 정성적 비교에도
            # 흔히 쓰인다. 매출/영업이익 등 실제 수치 지표 키워드가 함께 있을 때만 이 숫자 계산
            # 분기로 보내고, 없으면 정성적 질문으로 보고 Slow-Path(사업의 내용 비교 등)로 넘긴다.
            multi_year_financial_kw = ["매출", "영업수익", "수익", "영업이익", "당기순이익", "순이익", "실적", "자산", "부채"]
            has_financial_kw = any(kw in raw_query for kw in multi_year_financial_kw)
            if has_financial_kw and (len(years) >= 3 or (len(years) >= 2 and any(k in raw_query for k in ["추이", "다개년", "3개년", "4개년", "변화", "흐름"]))):
                placeholders = ",".join("?" for _ in years)
                cur.execute(f"""
                    SELECT p.base_year, p.rcept_dt, p.revenue, p.operating_profit, p.doc_subtype
                    FROM periodic_disclosures p
                    INNER JOIN (
                        SELECT base_year, MAX(rcept_dt) as max_dt
                        FROM periodic_disclosures
                        WHERE corp_name = ? AND base_year IN ({placeholders}) AND doc_subtype = 'annual'
                          AND revenue IS NOT NULL AND operating_profit IS NOT NULL
                        GROUP BY base_year
                    ) m ON p.base_year = m.base_year AND p.rcept_dt = m.max_dt
                    WHERE p.corp_name = ?
                    ORDER BY p.base_year ASC
                """, [corp] + years + [corp])
                my_rows = cur.fetchall()
                if len(my_rows) >= 2:
                    multi_year_data = []
                    for r in my_rows:
                        dt_s = str(r[1])
                        dt_f = f"{dt_s[:4]}.{dt_s[4:6]}.{dt_s[6:]}" if len(dt_s) == 8 else dt_s
                        multi_year_data.append({
                            "year": r[0],
                            "dt": dt_f,
                            "rep_name": "사업보고서",
                            "revenue": r[2],
                            "op": r[3]
                        })
                    trend_context = FinancialCalculator.format_multi_year_trend(corp, multi_year_data)
                    if entities.get("year_relation") != "exact":
                        trend_context = _year_scope_notice([r[0] for r in my_rows]) + "\n" + trend_context
                    return {
                        "source": "structured_multi_year_trend",
                        "corp_name": corp,
                        "context": trend_context,
                        "raw_data": multi_year_data
                    }

            # Case 0: 2개년도 다중 비교 및 증감률 질의 (예: 2023년 대비 2024년 증감률 비교)
            # "비교"는 "2023년과 2025년 사업보고서를 비교했을 때 핵심 사업이 어떻게 변화했는지"처럼
            # 정성적 질문에도 흔히 쓰이므로, 위 Multi-Year Case와 동일하게 실제 수치 지표 키워드가
            # 함께 있을 때만 숫자 비교 계산기로 보낸다.
            if has_financial_kw and any(k in raw_query for k in ["증감률", "증가율", "변동률", "비교", "성장률", "변동 규모"]):
                # 질문에서 연도 2개 추출 (예: 2023, 2024)
                y_list = years if len(years) >= 2 else [int(y) for y in re.findall(r'(202[3-6])', raw_query)]
                if len(y_list) >= 2:
                    y1, y2 = min(y_list), max(y_list)
                    cur.execute("""
                        SELECT p.base_year, p.rcept_dt, p.revenue, p.operating_profit, p.doc_subtype
                        FROM periodic_disclosures p
                        INNER JOIN (
                            SELECT base_year, MAX(rcept_dt) as max_dt
                            FROM periodic_disclosures
                            WHERE corp_name = ? AND base_year IN (?, ?) AND doc_subtype = 'annual'
                              AND revenue IS NOT NULL AND operating_profit IS NOT NULL
                            GROUP BY base_year
                        ) m ON p.base_year = m.base_year AND p.rcept_dt = m.max_dt
                        WHERE p.corp_name = ?
                        ORDER BY p.base_year ASC
                    """, (corp, y1, y2, corp))
                    p_rows = cur.fetchall()
                    if len(p_rows) == 2:
                        r1, r2 = p_rows[0], p_rows[1]
                        if (r1[2] is not None and 0 < r1[2] < 1000) or (r2[2] is not None and 0 < r2[2] < 1000):
                            return None
                        
                        dt1_str = str(r1[1])
                        dt2_str = str(r2[1])
                        p1_data = {
                            "year": r1[0],
                            "dt": f"{dt1_str[:4]}.{dt1_str[4:6]}.{dt1_str[6:]}" if len(dt1_str) == 8 else dt1_str,
                            "revenue": r1[2],
                            "op": r1[3],
                            "rep_name": "사업보고서"
                        }
                        p2_data = {
                            "year": r2[0],
                            "dt": f"{dt2_str[:4]}.{dt2_str[4:6]}.{dt2_str[6:]}" if len(dt2_str) == 8 else dt2_str,
                            "revenue": r2[2],
                            "op": r2[3],
                            "rep_name": "사업보고서"
                        }
                        comparison_context = FinancialCalculator.format_multi_period_comparison(corp, p1_data, p2_data)
                        return {
                            "source": "structured_math_calculator",
                            "corp_name": corp,
                            "context": comparison_context,
                            "raw_data": {"p1": p1_data, "p2": p2_data}
                        }

            # "OO기업의 대량보유상황보고서에서 특별관계자 XX는..." 처럼, 두 번째 기업명이 독립
            # 비교 대상이 아니라 첫 번째 기업 공시 '안에' 등장하는 관계자 이름인 경우가 있다.
            # 이를 그냥 "다중 기업 질의"로 취급하면 두 번째 기업 자신의 공시를 엉뚱하게 검색하게
            # 된다 (실측 사례: '삼성생명보험'이 별도 유니버스 기업 '삼성생명'과 이름이 겹쳐서
            # 삼성생명 자신의 공시를 검색해 완전히 다른 답을 낸 경우) - 다중 기업 우회보다 먼저 처리.
            if len(corp_names) == 2 and any(t in raw_query for t in ["특별관계자", "관계자"]):
                # entities["corp_names"]의 순서는 질의문상 등장 순서가 아니라 엔티티 추출기 내부
                # 매칭 순서(실측: corp_code 등)를 따르므로, "발행회사"(대량보유상황보고서를 낸
                # 본인)와 "특별관계자"(그 보고서 안에서 찾을 대상) 중 어느 쪽이 corp_names[0]인지
                # 보장되지 않는다. 실측 버그: "삼성전자 ... 특별관계자 삼성생명보험의 ..." 질의에서
                # corp_names가 ['삼성생명', '삼성전자'] 순서로 나와, 앵커/타겟이 통째로 뒤바뀐 채
                # 엉뚱한 회사(삼성생명)의 보고서에서 '삼성전자'를 특별관계자로 찾다가 실패했다.
                # raw_query 안에서 실제로 먼저 등장하는 이름을 앵커(발행회사)로, 나중에 등장하는
                # 이름을 relative_filter(특별관계자 대상)로 삼아 순서에 의존하지 않게 만든다.
                pos0 = raw_query.find(corp_names[0])
                pos1 = raw_query.find(corp_names[1])
                if pos1 != -1 and (pos0 == -1 or pos1 < pos0):
                    anchor_corp, target_relative = corp_names[1], corp_names[0]
                else:
                    anchor_corp, target_relative = corp_names[0], corp_names[1]
                holding_result = self._case4_holding(cur, anchor_corp, year, raw_query, relative_filter=target_relative)
                if holding_result:
                    return holding_result

            # 다중 기업 "자기주식/자사주 공시 금액 비교" 질의는 Slow-Path의 막연한 청크 검색에 맡기지
            # 않고 Fast-Path major_treasury_stocks에서 기업별로 직접 조회해 병합한다 (실측 사례: 삼성전자
            # vs SK텔레콤 비교 질의가 Slow-Path로 넘어가면서 SK텔레콤의 실제 자기주식처분결정 공시를
            # 찾지 못하고 엉뚱한 annual 보고서 섹션을 인용했고, 삼성전자도 최신이 아닌 오래된 공시
            # 금액을 인용한 사고가 있었다).
            if len(corp_names) >= 2 and any(t in raw_query for t in ["자사주", "자기주식"]):
                per_corp_contexts = []
                for c_name in corp_names:
                    r = self._case3_treasury(cur, c_name, year, raw_query, filing_month=filing_month)
                    if r and r.get("context"):
                        per_corp_contexts.append(r["context"])
                if per_corp_contexts:
                    return {
                        "source": "structured_sql_multi_corp_treasury",
                        "corp_name": ", ".join(corp_names),
                        "context": "\n\n---\n\n".join(per_corp_contexts),
                    }

            # 다중 기업 질의(corp_names >= 2)는 단일 기업 핸들러(_case1_financial 등)로 추락하지 않고 즉시 Slow-Path RAG로 전환
            if len(corp_names) >= 2:
                return None

            # 재무 / 계약(수시공시) / 자사주 - 서로 다른 테이블(periodic_disclosures /
            # exchange_disclosures / major_treasury_stocks)을 조회하는 독립된 항목들이다. 질의에
            # 이 중 몇 개가 섞여 있든(예: "매출액이랑 최근 계약 내용도 같이") 각 항목 핸들러를 전부
            # 시도해서, 실제로 매칭된 것만 그 개수만큼 전부 결합 반환한다. 새 항목(예: 지분/소송)을
            # 추가하고 싶으면 이 리스트에 핸들러 하나만 더 넣으면 되고 결합 로직은 그대로 재사용된다.
            # (예전엔 첫 매칭 항목만 반환해서 나머지 섞인 의도는 컨텍스트에 아예 없이 LLM에 넘어갔음)
            element_handlers = [
                self._case1_financial(cur, corp, year, month, subtype, raw_query, entities),
                self._case2_contract(cur, corp, year, raw_query, filing_month=filing_month),
                self._case3_treasury(cur, corp, year, raw_query, filing_month=filing_month),
                self._case4_holding(cur, corp, year, raw_query),
                self._case5_capital_raising(cur, corp, year, raw_query),
            ]
            matched_elements = [r for r in element_handlers if r and r.get("context")]

            if len(matched_elements) >= 2:
                combined_context = "\n\n---\n\n".join(r["context"] for r in matched_elements)
                return {
                    "source": "structured_sql_combined",
                    "corp_name": corp,
                    "context": combined_context,
                    "raw_data": {r.get("source", f"element_{i+1}"): r.get("raw_data") for i, r in enumerate(matched_elements)}
                }
            if matched_elements:
                return matched_elements[0]

        except Exception as e:
            print(f"[SQL Fast-Path] 조회 예외 발생: {e} -> 비정형 RAG로 전환")
        finally:
            conn.close()

        return None

    def _is_broad_query(self, query: str) -> bool:
        """
        다면적/포괄적 질의 여부 판별 (Smart Broad-Query Gate)
        단일 팩트 질의(단일 수치 등)는 False를 반환하여 0.001초 직행
        """
        broad_keywords = [
            "주요", "정리", "비교", "계획", "현황", "전략", "리스크", "활동",
            "내역", "모두", "각각", "추이", "방향", "전망", "개요", "핵심",
            "분석", "종합", "투자", "사업내용", "거버넌스", "지배구조", "경쟁력",
            "소송", "우발부채", "보수", "주총"
        ]
        return any(kw in query for kw in broad_keywords)

    def _decompose_query_via_llm(self, query: str) -> List[str]:
        """
        DART 표준 법정 목차 지식 기반 1차 경량 LLM(HCX-005) 질의 자율 분해
        - 타임아웃 3.5초 설정 및 실패 시 원문 질의로 100% 안전 폴백
        """
        headers = {
            "Content-Type": "application/json; charset=utf-8",
            "Authorization": f"Bearer {self.api_key}",
            "X-NCP-CLOVASTUDIO-REQUEST-ID": str(uuid.uuid4())
        }
        payload = {
            "messages": [
                {"role": "system", "content": PLANNER_PROMPT},
                {"role": "user", "content": f"질문: {query}"}
            ],
            "temperature": 0.1,
            "maxTokens": 180,
            "repeatPenalty": 1.1
        }
        try:
            res = requests.post(self.planner_url, headers=headers, json=payload, timeout=3.5)
            if res.status_code == 200:
                res_json = res.json()
                content = res_json.get("result", {}).get("message", {}).get("content", "").strip()
                content = re.sub(r"^```json\s*", "", content, flags=re.IGNORECASE)
                content = re.sub(r"^```\s*", "", content)
                content = re.sub(r"\s*```$", "", content)
                parsed = json.loads(content)
                if isinstance(parsed, list) and len(parsed) >= 1:
                    cleaned = [str(item).strip() for item in parsed if str(item).strip()]
                    if cleaned:
                        print(f"[Query Planner] 다면적 질의 자율 분해 ({len(cleaned)}개 서브 질의): {cleaned}")
                        return cleaned
        except Exception as e:
            print(f"[Query Planner] 질의 분해 중 예외({e}) -> 원문 질의로 안전 폴백")

        return [query]

    def _infer_metadata_hints(self, query: str, entities: Dict[str, Any]) -> Tuple[Optional[str], Optional[str], Optional[str], Optional[str]]:
        """질의와 엔티티로부터 공시 대분류, 세부유형, 목차힌트, 연결기준을 정밀 추론"""
        # 주의: "설비투자"(연간 집계치, 사업보고서 "3. 원재료 및 생산설비"에 있음)와
        # "시설투자"(신규시설투자등이라는 개별 수시공시 이벤트)는 다른 개념이다 - 전자를
        # exchange_keywords의 "투자"에 걸려 exchange로 잘못 분류하면(실측 확인된 사고),
        # 이 하드 가드가 실제로 존재하는 periodic 문서를 통째로 걸러내 버린다. "시설투자"
        # 자체는 여전히 exchange_keywords에 남겨둔다(개별 투자 결정 공시 질의는 그대로 유지).
        periodic_keywords = [
            "매출", "영업이익", "당기순이익", "자산", "부채", "자본", "재무", "실적", "결산",
            "분기", "반기", "사업보고서", "배당", "설비투자", "생산설비", "원재료"
        ]
        exchange_keywords = ["계약", "수주", "공급", "투자", "시설투자", "소송", "합병", "분할", "증자", "감자", "자사주", "해지", "해제", "취득", "처분"]
        holding_keywords = ["지분", "최대주주", "대량보유", "임원주식", "주식소유", "특수관계인", "주주"]

        inferred_doc_group = None
        if any(kw in query for kw in periodic_keywords):
            inferred_doc_group = "periodic"
        elif any(kw in query for kw in exchange_keywords):
            inferred_doc_group = "exchange"
        elif any(kw in query for kw in holding_keywords):
            inferred_doc_group = "holding"

        inferred_doc_subtype = entities.get("inferred_doc_subtype")
        if not inferred_doc_subtype:
            if any(kw in query for kw in ["해지", "계약해지", "공급계약해지", "철회"]):
                inferred_doc_subtype = "단일판매공급계약해지"
            elif any(kw in query for kw in ["체결", "수주", "공급계약", "단일판매"]) and "해지" not in query:
                inferred_doc_subtype = "단일판매공급계약체결"
            elif any(kw in query for kw in ["시설투자", "신규투자", "공장증설", "공장 증설", "신규시설"]):
                inferred_doc_subtype = "신규시설투자등"
            elif any(kw in query for kw in ["투자판단", "주요경영사항"]):
                inferred_doc_subtype = "투자판단관련주요경영사항"
            elif any(kw in query for kw in ["대량보유", "5%보고", "지분보유", "주식대량보유"]):
                inferred_doc_subtype = "대량보유상황보고서"
            elif entities.get("doc_subtype") in ["annual", "quarter", "half"]:
                inferred_doc_subtype = entities.get("doc_subtype")

        if inferred_doc_subtype in ["단일판매공급계약체결", "단일판매공급계약해지", "신규시설투자등", "투자판단관련주요경영사항"]:
            inferred_doc_group = "exchange"
        elif inferred_doc_subtype == "대량보유상황보고서":
            inferred_doc_group = "holding"
        elif inferred_doc_subtype in ["annual", "quarter", "half"]:
            inferred_doc_group = "periodic"

        inferred_section_hint = None
        business_keywords = [
            "투자", "설비", "시설", "공장", "증설", "신설", "CapEx", "케이펙스",
            "연구개발", "R&D", "기술개발", "특허", "파이프라인", "임상",
            "주요계약", "수주", "공급", "사업계획", "사업내용", "제품", "원재료", "생산"
        ]
        summary_financial_keywords = [
            "매출", "영업이익", "당기순이익", "순이익", "자산", "부채", "자본", "실적"
        ]
        detailed_financial_keywords = [
            "재무제표", "재무상태", "손익", "주석", "결산", "배당", "부채비율", "유동비율"
        ]
        governance_keywords = [
            "임원", "보수", "등기이사", "사외이사", "직원", "급여", "연봉"
        ]

        if any(kw in query for kw in business_keywords) and not any(kw in query for kw in summary_financial_keywords):
            inferred_section_hint = "사업의 내용"
        elif any(kw in query for kw in summary_financial_keywords):
            inferred_section_hint = "요약재무정보"
        elif any(kw in query for kw in detailed_financial_keywords):
            inferred_section_hint = "재무에 관한 사항"
        elif any(kw in query for kw in governance_keywords):
            inferred_section_hint = "임원 및 직원"

        inferred_consolidation_hint = None
        if inferred_section_hint == "요약재무정보":
            inferred_consolidation_hint = "별도" if any(kw in query for kw in ["별도", "개별"]) else "연결"

        return inferred_doc_group, inferred_doc_subtype, inferred_section_hint, inferred_consolidation_hint

    def _llm_decompose_multi_entity_query(self, query: str) -> Optional[List[str]]:
        """
        [T5 LLM 폴백] 결정론적 근접 매칭(_pair_corps_with_years_by_proximity)이 실패한
        애매한 다중 기업/연도 질의를 경량 LLM(HCX-005)으로 독립 서브질의 목록으로 분해한다.
        정규식 매칭이 성공하는 대부분의 질의에서는 호출되지 않는 게이트 뒤의 폴백이라,
        평균 비용에는 거의 영향이 없다.
        """
        try:
            try:
                from hcx_generator import CLOVA_STUDIO_API_KEY, API_BASE_HOST
            except ImportError:
                from agent.hcx_generator import CLOVA_STUDIO_API_KEY, API_BASE_HOST
            import requests, uuid

            system_prompt = (
                "당신은 다중 기업/다중 연도가 섞인 질의를, 서로 완전히 독립적인 단일 기업·단일 연도(혹은 단일 조건) "
                "서브질의 문장들로 분해하는 도구입니다. 각 서브질의는 그 자체로 완결된 자연어 질문이어야 하며, "
                "원 질의의 기업-연도(또는 기업-조건) 대응 관계를 정확히 보존해야 합니다. "
                "몇 개로 나눌지는 질문 내용에 따라 자유롭게 정하되, 서로 겹치지 않게 분해하십시오.\n"
                "반드시 아래 JSON 배열 형식으로만 응답하십시오 (다른 설명 문구 금지):\n"
                '["삼성전자의 2023년 실적을 분석해줘", "SK하이닉스의 2024년 실적을 분석해줘"]'
            )
            res = requests.post(
                f"{API_BASE_HOST}/v3/chat-completions/HCX-005",
                headers={
                    "Content-Type": "application/json; charset=utf-8",
                    "Authorization": f"Bearer {CLOVA_STUDIO_API_KEY}",
                    "X-NCP-CLOVASTUDIO-REQUEST-ID": str(uuid.uuid4())
                },
                json={
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": f"질문: {query}"}
                    ],
                    "temperature": 0.1,
                    "maxTokens": 200
                },
                timeout=10
            )
            if res.status_code == 200:
                content = res.json().get("result", {}).get("message", {}).get("content", "").strip()
                content = re.sub(r"^```json\s*", "", content, flags=re.IGNORECASE)
                content = re.sub(r"\s*```$", "", content)
                parsed = json.loads(content)
                if isinstance(parsed, list) and len(parsed) >= 2:
                    return [str(x).strip() for x in parsed if str(x).strip()]
        except Exception as e:
            print(f"[T5 LLM 폴백] 질의 분해 실패: {e} -> 기존 단일 경로로 진행")
        return None

    def retrieve(self, query: str, top_k: int = 20, max_chunks: int = 2) -> Dict[str, Any]:
        """
        통합 리트리버 메인 인터페이스 (Fast-Path SQL + Slow-Path 3-Stage Hybrid RAG)
        1. 3단계 기업명 및 엔티티 추출 (다중 기업 corp_names & 다개년 years 지원)
        2. 외산 기업 및 연도 범위 밖 사전 방어
        3. [Fast-Path] 0.001초 정형 SQL 조회 시도 (단일/다중 기업 및 2~3개년 추세 표)
        4. [Slow-Path] 다중 기업 병렬 인출 & 교차 결합(Interleaved Merge) 3-Stage RAG
        """
        entities = self.extract_entities(query)
        corp_names = entities.get("corp_names", [])
        years = entities.get("years", [])

        # 섹터 질의 확장: 개별 기업명이 없으나 섹터가 감지된 경우 소속 기업 확장 (명시된 수량 또는 기본 상위 3개사)
        if not corp_names and entities.get("sectors") and getattr(self, "sector_map", None):
            sec_name = entities["sectors"][0]
            sec_corps = self.sector_map.get(sec_name, [])
            if sec_corps:
                target_count = entities.get("target_corp_count", 3)
                corp_names = list(sec_corps[:target_count])
                entities["corp_names"] = corp_names

        # T5: 교차 페어링 - 기업 2개 + 서로 다른 연도 2개 이상이 섞인 재무 질의는, 공통 연도를
        # 가정하는 기존 Multi-Corp Case로 보내지 않고 독립적인 단일 기업 서브질의로 분해해서
        # 각각 재귀 검색 후 결합한다. 1차는 결정론적 근접 매칭(무료), 실패 시에만 LLM 폴백(게이트).
        multi_entity_financial_kw = ["매출", "영업수익", "수익", "영업이익", "당기순이익", "순이익", "실적", "자산", "부채"]
        if len(corp_names) == 2 and len(set(years)) >= 2 and any(kw in query for kw in multi_entity_financial_kw):
            pair = _pair_corps_with_years_by_proximity(query, corp_names, years)
            subqueries = [f"{c}의 {y}년 실적을 분석해줘" for c, y in pair.items()] if pair else None
            if not subqueries:
                subqueries = self._llm_decompose_multi_entity_query(query)

            if subqueries and len(subqueries) >= 2:
                sub_results = [self.retrieve(sq, top_k=top_k, max_chunks=2) for sq in subqueries]
                combined_parts = [
                    r["retrieved_context"] for r in sub_results
                    if r.get("retrieved_context") and not r["retrieved_context"].startswith("(")
                ]
                if combined_parts:
                    return {
                        "source": "multi_entity_subquery_combined",
                        "sub_queries": subqueries,
                        "retrieved_context": "\n\n---\n\n".join(combined_parts),
                        "chunks": [c for r in sub_results for c in r.get("chunks", [])]
                    }
                # 서브질의 전부 실패하면 기존 단일 경로(아래)로 계속 진행

        # 0. 연도 관계(이전/이후/범위) 질의인데 코퍼스 범위와 전혀 안 겹쳐 후보 연도가 비게 된 경우
        if entities.get("year_relation") != "exact" and not years:
            return {
                "source": "out_of_year_range",
                "retrieved_context": f"(검색된 공시 문서 없음 - 질의된 연도 조건은 제공된 코퍼스 범위({SOFT_YEAR_FLOOR}~{CORPUS_MAX_YEAR})와 겹치지 않음)",
                "chunks": []
            }


        # 1. 코퍼스 외 기업 사전 판별 (정보 한계 방어)
        if not corp_names:
            foreign_keywords = ["테슬라", "애플", "엔비디아", "아마존", "마이크로소프트", "구글", "도요타"]
            if any(fk in query for fk in foreign_keywords):
                return {
                    "source": "unanswerable",
                    "retrieved_context": "(검색된 국내 상장사 공시 문서 없음 - 제공된 유니버스 외 기업)",
                    "chunks": []
                }

        # 2. 코퍼스가 절대 다루지 않는 연도(SOFT_YEAR_FLOOR 이전/CORPUS_MAX_YEAR 이후) 질의 사전 차단
        # 주의: SOFT_YEAR_FLOOR~CORPUS_MIN_YEAR-1 구간은 여기서 막지 않는다 — Fast-Path 정형 DB엔 없어도
        # Slow-Path 원문(사업보고서 전기/전전기 비교표)에는 존재할 수 있으므로 검색을 시도해야 한다.
        if years and any(y < SOFT_YEAR_FLOOR or y > CORPUS_MAX_YEAR for y in years):
            invalid_y = [y for y in years if y < SOFT_YEAR_FLOOR or y > CORPUS_MAX_YEAR][0]
            return {
                "source": "out_of_year_range",
                "retrieved_context": f"(검색된 공시 문서 없음 - {invalid_y}년 공시는 제공된 코퍼스 범위({SOFT_YEAR_FLOOR}~{CORPUS_MAX_YEAR})에 포함되지 않음)",
                "chunks": []
            }
        req_year = entities.get("year")
        if req_year is not None and (req_year < SOFT_YEAR_FLOOR or req_year > CORPUS_MAX_YEAR):
            return {
                "source": "out_of_year_range",
                "retrieved_context": f"(검색된 공시 문서 없음 - {req_year}년 공시는 제공된 코퍼스 범위({SOFT_YEAR_FLOOR}~{CORPUS_MAX_YEAR})에 포함되지 않음)",
                "chunks": []
            }

        # 3. [Fast-Path] 정형 SQL 0.001초 조회 시도 (재무제표, 다중기업비교, 다개년추세, 공급계약, 자사주)
        # 주의: 한때 이 경우 Slow-Path로 넘겨서 "자유 검색"으로 찾아보게 시도했다가, 결정론적 근거
        # 없이 Query Planner가 원 질의에 없던 연도를 지어내고 완전히 다른 유형의 공시(CB가 아닌
        # 유상증자)에서 사람 이름을 가져와 답변에 섞어버린 사고가 실측 확인됐다. 그 대신 여기서는
        # Fast-Path가 이미 정확히 특정한 doc_id 하나로 Slow-Path 검색 범위를 강제로 앵커링한다 -
        # 다른 문서가 섞일 수 없어 안전하고, 그 문서 안에서조차 못 찾으면 정직하게 확인 불가로 답한다.
        needs_slowpath_detail = any(kw in query for kw in FASTPATH_UNCOVERED_DETAIL_KEYWORDS)
        structured_res = self.query_structured_db(entities, query)
        if structured_res and structured_res.get("context"):
            context = structured_res["context"]
            if needs_slowpath_detail:
                anchor_doc_id = structured_res.get("doc_id")
                anchor_chunks = []
                if anchor_doc_id:
                    anchor_rcept_no = anchor_doc_id.split("_")[-1] if "_" in anchor_doc_id else anchor_doc_id
                    anchor_chunks = self.hybrid_searcher.retrieve_hybrid(
                        query, rcept_no=anchor_rcept_no, top_k=10, max_chunks=3
                    )
                if anchor_chunks:
                    detail_body = mask_pii("\n\n---\n\n".join(c.get("full_text", "") for c in anchor_chunks))
                    context += (
                        "\n\n[안내: 아래는 위와 동일한 공시 문서 원문에서 발췌한 세부내역입니다 "
                        "(Fast-Path 요약에는 없는 항목).]\n" + detail_body
                    )
                else:
                    context += (
                        "\n\n[안내: 위 요약 항목 외의 세부내역(예: 조기상환 스케줄, 배정대상자별 내역, "
                        "취득/처분 방법별 세부내역 등)은 이 구조화 데이터에 없고, 같은 문서의 원문에서도 "
                        "찾지 못했습니다. 추측하지 말고 확인되지 않는다고 답변하십시오.]"
                    )
            return {
                "source": structured_res.get("source", "structured_sql"),
                "sub_queries": [],
                "retrieved_context": context,
                "chunks": []
            }

        # 4. [Slow-Path] 다면적 복합 질의 판별 및 1차 경량 LLM(HCX-005) Query Planner 가동
        # 주의: 대상 기업이 2개 이상이거나 섹터 질의인 경우, 이미 하류에서 기업별 독립 병렬 인출(Interleaved Merge)을
        # 수행하므로 단일 기업 목차 분해용 Query Planner를 호출하지 않고 원문 질의로 직접 인출합니다 (지연 및 허위 서브질의 방지).
        is_multi_corp_or_sector = len(corp_names) >= 2 or bool(entities.get("sectors")) or bool(entities.get("sector"))
        if is_multi_corp_or_sector:
            print(f"[Query Planner] 다중 기업/섹터 질의 감지 ({corp_names}) -> 목차 분해 생략 및 기업별 독립 병렬 인출(Interleaved Merge) 직행")
            sub_queries = [query]
        else:
            is_broad = self._is_broad_query(query)
            sub_queries = self._decompose_query_via_llm(query) if is_broad else [query]

        # 안전장치: 원문 질의와 분해 서브 질의를 결합하여 다중 검색 풀 구성
        all_queries = list(dict.fromkeys([query] + sub_queries)) if len(sub_queries) > 1 else [query]

        collected_chunks = []
        seen_chunk_ids = set()

        for q in all_queries:
            q_entities = self.extract_entities(q)
            q_corps = q_entities.get("corp_names") or corp_names
            q_years = q_entities.get("years") or years
            q_target_years = q_years if q_years else q_entities.get("year") or entities.get("year")
            if isinstance(q_target_years, int):
                q_target_years = [q_target_years]

            q_doc_group, q_doc_subtype, q_sec_hint, q_cons_hint = self._infer_metadata_hints(q, q_entities)

            # 다중 서브 질의 시에는 쿼리당 1~2개 청크, 단일 질의일 때는 max_chunks
            per_query_chunks = 1 if len(all_queries) > 1 else max_chunks

            if len(q_corps) >= 2:
                # 다중 기업 독립 병렬 인출 및 교차 결합 (Interleaved Merge)
                corp_chunks_map = {}
                for cname in q_corps:
                    ccode = getattr(self.hybrid_searcher, "corp_name_to_code", {}).get(cname)
                    c_chunks = self.hybrid_searcher.retrieve_hybrid(
                        query=q,
                        corp_name=cname,
                        corp_code=ccode,
                        target_year=q_target_years,
                        doc_group=q_doc_group,
                        doc_subtype=q_doc_subtype,
                        section_hint=q_sec_hint,
                        consolidation_hint=q_cons_hint,
                        top_k=top_k,
                        max_chunks=per_query_chunks
                    )
                    corp_chunks_map[cname] = c_chunks

                max_len = max(len(c) for c in corp_chunks_map.values()) if corp_chunks_map else 0
                for rank in range(max_len):
                    for cname in q_corps:
                        if rank < len(corp_chunks_map[cname]):
                            chunk = corp_chunks_map[cname][rank]
                            cid = chunk.get("chunk_id")
                            if cid and cid not in seen_chunk_ids:
                                seen_chunk_ids.add(cid)
                                collected_chunks.append(chunk)
            else:
                cname = q_entities.get("corp_name") or entities.get("corp_name")
                ccode = q_entities.get("corp_code") or entities.get("corp_code")
                q_chunks = self.hybrid_searcher.retrieve_hybrid(
                    query=q,
                    corp_name=cname,
                    corp_code=ccode,
                    target_year=q_target_years,
                    doc_group=q_doc_group,
                    doc_subtype=q_doc_subtype,
                    section_hint=q_sec_hint,
                    consolidation_hint=q_cons_hint,
                    top_k=top_k,
                    max_chunks=per_query_chunks
                )
                for chunk in q_chunks:
                    cid = chunk.get("chunk_id")
                    if cid and cid not in seen_chunk_ids:
                        seen_chunk_ids.add(cid)
                        collected_chunks.append(chunk)

        # 다중 쿼리 및 다중 기업에 맞춘 동적 최종 청크 상한 설정
        num_corps = len(corp_names) if corp_names else 1
        if len(all_queries) > 1:
            max_final = max(4, num_corps * 2)
        else:
            max_final = max(max_chunks, num_corps * 2)
        chunks = collected_chunks[:max_final]

        if not chunks:
            return {
                "source": "empty",
                "sub_queries": sub_queries if len(sub_queries) > 1 else [],
                "retrieved_context": "(검색된 공시 문서 없음)",
                "chunks": []
            }

        # Slow-Path 세부 공시 유형 불일치 가드 (단일 질의 시에만 엄격 가드 적용)
        inferred_doc_group, inferred_doc_subtype, inferred_section_hint, inferred_consolidation_hint = self._infer_metadata_hints(query, entities)
        if len(all_queries) == 1:
            if inferred_doc_subtype == "단일판매공급계약해지" and not any(c.get("doc_subtype") == "단일판매공급계약해지" for c in chunks):
                return {
                    "source": "doc_subtype_mismatch",
                    "sub_queries": [],
                    "retrieved_context": "(검색된 공시 문서 없음 - 해당 기업의 단일판매·공급계약 해지 공시가 확인되지 않음)",
                    "chunks": []
                }

            if inferred_doc_group and not any(c.get("doc_group") == inferred_doc_group for c in chunks):
                label = DOC_GROUP_LABELS.get(inferred_doc_group, inferred_doc_group)
                return {
                    "source": "doc_group_mismatch",
                    "sub_queries": [],
                    "retrieved_context": f"(검색된 공시 문서 없음 - {label} 유형과 관련된 공시가 확인되지 않음)",
                    "chunks": []
                }

        # 검색된 1,200자 정예 원본 표/본문 청크들을 컨텍스트 문자열로 조립
        # mask_pii: Slow-Path 원문 청크는 "특별관계자 개요"/"업무상 연락처" 등 표를 그대로 담고
        # 있어 개인 생년월일·전화번호·이메일이 섞여 있을 수 있다 - LLM에게 넘기기 전에 가린다.
        context_parts = []
        for c in chunks:
            dt_str = str(c.get("rcept_dt", ""))
            dt_fmt = f"{dt_str[:4]}.{dt_str[4:6]}.{dt_str[6:]}" if len(dt_str) == 8 else dt_str
            header = f"[근거: {c.get('corp_name', '')} {c.get('doc_subtype', '')} ({dt_fmt}) | 목차: {c.get('section_path', '')}]"
            body = mask_pii(c.get("full_text", ""))
            context_parts.append(f"{header}\n{body}")

        full_context = "\n\n---\n\n".join(context_parts)

        # A5류 "계약 이후 해지된 계약이 존재하는가" 같은 존재확인형 질의 대응: 위의
        # doc_subtype_mismatch 하드가드는 len(all_queries)==1일 때만 걸리는데, 이런 질문은
        # LLM Query Planner가 여러 서브질의로 분해해버려서(len(all_queries)>1) 그 가드가
        # 통째로 스킵되고, "해지형 공시가 실제로 있는지"를 확인 없이 LLM의 짐작에 맡기게
        # 됐었다. 분해 여부와 상관없이 이 사실 자체는 항상 명시적으로 못박아 준다 - DART는
        # 계약 해지를 별도의 공시 유형(단일판매공급계약해지)으로 분류하므로, 그 유형의 공시가
        # 검색 결과에 전혀 없다는 것 자체가 "해지 사실 없음"의 근거가 된다.
        if inferred_doc_subtype == "단일판매공급계약해지":
            has_termination_doc = any(c.get("doc_subtype") == "단일판매공급계약해지" for c in chunks)
            if has_termination_doc:
                termination_notice = "[해지형 공시 확인: 단일판매·공급계약해지 유형의 공시가 검색됨 - 아래 근거 참고]\n"
            else:
                termination_notice = (
                    "[해지형 공시 확인: 검색 결과에 단일판매·공급계약해지 유형의 공시가 존재하지 않음. "
                    "DART는 계약 해지를 별도의 공시 유형으로 분류하므로, 이 유형의 공시가 없다는 것은 "
                    "해당 계약이 해지되지 않았다는 근거로 볼 수 있음. 아래의 다른 내용(우발부채 등)과 "
                    "혼동하여 해지 여부를 추측하지 말고, 이 확인 결과를 그대로 답변에 반영할 것.]\n"
                )
            full_context = termination_notice + full_context

        # 연결/별도 기준 안내 백스톱
        if inferred_consolidation_hint == "연결" and any(c.get("consolidation_basis") == "별도" for c in chunks):
            full_context = (
                "[재무제표 기준 안내: 아래 검색된 표 중 일부 또는 전체는 연결이 아닌 별도(개별)재무제표 기준입니다. "
                "질문에 연결/별도 명시가 없었다면 반드시 답변에 \"(별도재무제표 기준)\"이라고 명시하고, "
                "연결 기준 수치가 별도로 확인되지 않는 한 별도 수치를 연결 수치인 것처럼 서술하지 마십시오.]\n"
                + full_context
            )

        # 연도 범위 안내 마커: 청크 본문 텍스트에서 아무 4자리 숫자나 긁어오면(예: "2021년말
        # 연결재무제표 자기자본에 반영" 같은 각주 속 참조 연도) 실제로 그 공시가 다루는
        # 연도가 아닌 걸 "유효 연도"로 잘못 고지해서, 진짜로 존재하는 연도(예: 2024년 정정
        # 공시)까지 "코퍼스에 없음"으로 오판하게 만드는 사고가 실측으로 확인됐다. 본문을
        # 뒤지지 말고 각 청크 자신의 접수일자(rcept_dt) 메타데이터에서 연도를 뽑는다 -
        # 이게 그 청크가 실제로 어느 연도의 공시인지를 나타내는 유일하게 신뢰할 수 있는 값이다.
        if entities.get("year_relation") != "exact":
            found_years = set()
            for c in chunks:
                dt_str = str(c.get("rcept_dt", ""))
                if len(dt_str) >= 4 and dt_str[:4].isdigit():
                    found_years.add(int(dt_str[:4]))
            found_years = sorted(found_years)
            if found_years:
                full_context = _year_scope_notice(found_years) + "\n" + full_context

        return {
            "source": "planner_hybrid_rag" if len(sub_queries) > 1 else "hybrid_rag",
            "sub_queries": sub_queries if len(sub_queries) > 1 else [],
            "retrieved_context": full_context,
            "chunks": chunks
        }

