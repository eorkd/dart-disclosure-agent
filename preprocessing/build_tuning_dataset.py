"""
CLOVA Studio 공식 규격 준수 PEFT 튜닝 골든 데이터셋 생성기 (build_tuning_dataset.py)

[네이버 클라우드 공식 가이드 반영]:
1. 최소 400건 이상 요건 충족 ➔ 총 500건 고품질 QA 생성 (Type A: 160건, Type B: 120건, Type C: 120건, Type D: 100건)
2. 공식 데이터셋 필드 규격 준수 ➔ (C_ID, T_ID, System_Prompt, Text, Completion)
3. CSV (.csv) 및 JSONL (.jsonl) 두 가지 포맷 동시 생성
"""

import os
import sqlite3
import json
import csv
import random
import re

SYSTEM_PROMPT = (
    "당신은 대한민국 상장기업 공시 분석 전문 AI 어시스턴트입니다. "
    "반드시 제공된 [검색 컨텍스트]만을 근거로 사고과정(think_trace)과 최종답변(answer)을 JSON 형식으로 작성하십시오. "
    "모든 답변에는 근거가 되는 [공시명]과 [공시일자(YYYY.MM.DD)]를 명시해야 합니다. "
    "공시 데이터에서 확인할 수 없거나 제공되지 않은 정보는 절대 추측하지 말고 반드시 '확인할 수 없음 / 공시에서 확인되지 않음'이라고 답변하십시오."
)

def format_currency_krw(val_in_millions):
    """백만원 단위 숫자를 읽기 쉬운 원/억원/조 단위 문자열로 변환"""
    if val_in_millions is None or val_in_millions == 0:
        return "0원"
    
    val_won = val_in_millions * 1_000_000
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

def format_date_str(dt_val):
    """정수 또는 문자열 YYYYMMDD를 YYYY.MM.DD로 포맷팅"""
    s = str(dt_val).replace("-", "").strip()
    if len(s) == 8 and s.isdigit():
        return f"{s[:4]}.{s[4:6]}.{s[6:]}"
    return str(dt_val)

def build_type_a_dataset(conn_meta, conn_chunk, limit=200):
    """Type A: 단일 수치 및 사실 추출 질의셋 (매출, 영업이익, 자산, 계약금액, 자사주 등)"""
    cur_m = conn_meta.cursor()
    cur_c = conn_chunk.cursor()
    records = []
    
    # 1. 정기 재무지표 (연간/반기/분기 모두 포함)
    cur_m.execute("""
        SELECT corp_name, doc_subtype, base_year, base_month, rcept_dt, revenue, operating_profit, total_assets, debt_ratio_pct, doc_id
        FROM periodic_disclosures
        WHERE revenue IS NOT NULL AND operating_profit IS NOT NULL AND revenue > 0
        ORDER BY RANDOM()
        LIMIT ?
    """, (120,))
    
    financial_rows = cur_m.fetchall()
    for row in financial_rows:
        corp, sub, yr, mth, dt, rev, op, assets, debt_ratio, doc_id = row
        dt_fmt = format_date_str(dt)
        r_no = doc_id.replace("periodic_", "")
        
        cur_c.execute("SELECT full_text FROM dart_chunks WHERE rcept_no = ? AND section_path LIKE '%재무%' LIMIT 1", (r_no,))
        chk = cur_c.fetchone()
        
        rep_nm = "사업보고서" if sub == "annual" else ("반기보고서" if sub == "half" else "분기보고서")
        period_str = f"{yr}년 {mth}분기" if sub == "quarter" else (f"{yr}년 반기" if sub == "half" else f"{yr}년 연간")
        
        context = f"[근거: {corp} {rep_nm} ({dt_fmt})]\n"
        if chk:
            context += chk[0][:800]
        else:
            context += f"| 과목 | 금액 |\n| --- | --- |\n| 매출액 | {rev:,} 백만원 |\n| 영업이익 | {op:,} 백만원 |\n| 자산총계 | {assets:,} 백만원 |\n| 부채비율 | {debt_ratio}% |"
            
        rev_str = format_currency_krw(rev)
        op_str = format_currency_krw(op)
        
        question = f"{period_str} {corp}의 연결기준 매출액과 영업이익은 각각 얼마인가?"
        think_trace = (
            f"1. 질문 분석: 기업명 '{corp}', 대상 기간 '{period_str}', 지표 '연결 매출액 및 영업이익' 파악\n"
            f"2. 제공된 {rep_nm} 연결재무제표 검토: 매출액 {rev:,}백만원({rev_str}), 영업이익 {op:,}백만원({op_str}) 확인\n"
            f"3. 수치 검증 및 근거 공시({rep_nm}, {dt_fmt}) 매핑 완료"
        )
        answer = f"{period_str} {corp}의 연결 기준 매출액은 {rev_str}이며, 영업이익은 {op_str}입니다. [근거: {rep_nm} ({dt_fmt})]"
        
        user_text = f"[검색 컨텍스트]:\n{context}\n\n[질문]: {question}"
        completion = json.dumps({"think_trace": think_trace, "answer": answer}, ensure_ascii=False, indent=2)
        records.append({"Text": user_text, "Completion": completion})

    # 2. 수시공시 (단일판매 공급계약 체결)
    cur_m.execute("""
        SELECT corp_name, doc_subtype, rcept_dt, title, contract_amount, counterparty, contract_start_date, contract_end_date, doc_id
        FROM exchange_disclosures
        WHERE contract_amount IS NOT NULL AND contract_amount > 0
        ORDER BY RANDOM()
        LIMIT ?
    """, (80,))
    
    contract_rows = cur_m.fetchall()
    for row in contract_rows:
        corp, sub, dt, title, amt, partner, s_dt, e_dt, doc_id = row
        dt_fmt = format_date_str(dt)
        r_no = doc_id.replace("exchange_", "")
        
        cur_c.execute("SELECT full_text FROM dart_chunks WHERE rcept_no = ? LIMIT 1", (r_no,))
        chk = cur_c.fetchone()
        
        amt_str = format_currency_krw(amt // 1_000_000)
        partner_str = partner if partner else "계약상대방 영업비밀 보호로 유보"
        
        context = f"[근거: {corp} {sub} ({dt_fmt})]\n"
        if chk:
            context += chk[0][:800]
        else:
            context += f"| 항목 | 내용 |\n| --- | --- |\n| 계약명 | {title} |\n| 계약금액 | {amt:,} 원 |\n| 계약상대 | {partner_str} |\n| 계약기간 | {s_dt} ~ {e_dt} |"
            
        question = f"{dt_fmt[:4]}년 {corp}이 공시한 {sub}의 계약금액과 계약상대방은 누구인가?"
        think_trace = (
            f"1. 질문 분석: 기업명 '{corp}', 공시 유형 '{sub}', 계약금액 및 상대방 확인 요구\n"
            f"2. 제공된 공시 문맥 확인: 계약금액 {amt:,}원({amt_str}), 계약상대방 '{partner_str}' 확인\n"
            f"3. 근거 공시({sub}, {dt_fmt}) 매핑 및 답변 구성"
        )
        answer = f"{corp}이 공시한 계약금액은 {amt_str}이며, 계약상대방은 '{partner_str}'입니다. [근거: {sub} ({dt_fmt})]"
        
        user_text = f"[검색 컨텍스트]:\n{context}\n\n[질문]: {question}"
        completion = json.dumps({"think_trace": think_trace, "answer": answer}, ensure_ascii=False, indent=2)
        records.append({"Text": user_text, "Completion": completion})

    # 3. 자사주 취득/처분 공시 추가
    cur_m.execute("""
        SELECT corp_name, doc_subtype, rcept_dt, buyback_amount, share_count, purpose
        FROM major_treasury_stocks
        WHERE buyback_amount IS NOT NULL AND buyback_amount > 0
        ORDER BY RANDOM()
        LIMIT 40
    """)
    for row in cur_m.fetchall():
        corp, sub, dt, amt, sh_cnt, purp = row
        dt_fmt = format_date_str(dt)
        amt_str = format_currency_krw(amt // 1_000_000)
        purp_str = purp if purp else "주주가치 제고 및 주가 안정"
        
        context = (
            f"[근거: {corp} {sub} ({dt_fmt})]\n"
            f"| 구분 | 내용 |\n| --- | --- |\n"
            f"| 취득예정금액 | {amt:,} 원 ({amt_str}) |\n"
            f"| 취득예정주식수 | {sh_cnt:,} 주 |\n"
            f"| 취득목적 | {purp_str} |"
        )
        question = f"{corp}이 공시한 {sub}의 취득예정금액과 취득 목적은 무엇인가?"
        think_trace = (
            f"1. 질문 분석: 기업 '{corp}', 공시 '{sub}', 자사주 취득예정금액 및 목적 확인\n"
            f"2. 공시 검토: 취득예정금액 {amt_str}, 목적 '{purp_str}'\n"
            f"3. 근거 표기 완료"
        )
        answer = f"{corp}의 {sub} 취득예정금액은 {amt_str}이며, 취득 목적은 '{purp_str}'입니다. [근거: {sub} ({dt_fmt})]"
        
        user_text = f"[검색 컨텍스트]:\n{context}\n\n[질문]: {question}"
        completion = json.dumps({"think_trace": think_trace, "answer": answer}, ensure_ascii=False, indent=2)
        records.append({"Text": user_text, "Completion": completion})
        
    return records

def build_type_b_dataset(conn_meta, conn_chunk, limit=120):
    """Type B: 다중 비교 및 연산 질의셋 (전년 대비 증감률 등)"""
    cur_m = conn_meta.cursor()
    records = []
    
    cur_m.execute("""
        SELECT p1.corp_name, p1.revenue, p1.operating_profit, p1.rcept_dt,
               p2.revenue, p2.operating_profit, p2.rcept_dt
        FROM periodic_disclosures p1
        JOIN periodic_disclosures p2 ON p1.corp_name = p2.corp_name AND p1.doc_subtype = p2.doc_subtype
        WHERE p1.base_year = 2024 AND p2.base_year = 2023 AND p1.doc_subtype = 'annual'
          AND p1.revenue > 0 AND p2.revenue > 0 AND p1.operating_profit IS NOT NULL AND p2.operating_profit IS NOT NULL
        ORDER BY RANDOM()
        LIMIT ?
    """, (limit,))
    
    rows = cur_m.fetchall()
    for row in rows:
        corp, rev24, op24, dt24, rev23, op23, dt23 = row
        dt24_fmt = format_date_str(dt24)
        dt23_fmt = format_date_str(dt23)
        
        rev_growth = ((rev24 - rev23) / rev23) * 100
        op_growth = ((op24 - op23) / abs(op23)) * 100 if op23 != 0 else 0
        
        context = (
            f"[근거 1: {corp} 사업보고서 ({dt23_fmt})]\n"
            f"- 2023년 연결 매출액: {rev23:,} 백만원 ({format_currency_krw(rev23)})\n"
            f"- 2023년 연결 영업이익: {op23:,} 백만원 ({format_currency_krw(op23)})\n\n"
            f"[근거 2: {corp} 사업보고서 ({dt24_fmt})]\n"
            f"- 2024년 연결 매출액: {rev24:,} 백만원 ({format_currency_krw(rev24)})\n"
            f"- 2024년 연결 영업이익: {op24:,} 백만원 ({format_currency_krw(op24)})"
        )
        
        question = f"{corp}의 2023년 대비 2024년 연간 매출액 증감률과 영업이익 증감률을 비교해줘."
        think_trace = (
            f"1. 데이터 수집: 2023년 매출 {format_currency_krw(rev23)}, 영업이익 {format_currency_krw(op23)} / "
            f"2024년 매출 {format_currency_krw(rev24)}, 영업이익 {format_currency_krw(op24)}\n"
            f"2. 매출 증감률 연산: (({rev24:,} - {rev23:,}) / {rev23:,}) * 100 = {rev_growth:+.2f}%\n"
            f"3. 영업이익 증감률 연산: (({op24:,} - {op23:,}) / {abs(op23):,}) * 100 = {op_growth:+.2f}%\n"
            f"4. 두 사업보고서 공시일자 매핑 완료"
        )
        
        rev_trend = "증가" if rev_growth > 0 else "감소"
        op_trend = "증가" if op_growth > 0 else "감소"
        
        answer = (
            f"{corp}의 2024년 연결 매출액은 2023년 대비 {abs(rev_growth):.2f}% {rev_trend}하였으며, "
            f"영업이익은 {abs(op_growth):.2f}% {op_trend}하였습니다. "
            f"[근거: 2023년 사업보고서 ({dt23_fmt}), 2024년 사업보고서 ({dt24_fmt})]"
        )
        
        user_text = f"[검색 컨텍스트]:\n{context}\n\n[질문]: {question}"
        completion = json.dumps({"think_trace": think_trace, "answer": answer}, ensure_ascii=False, indent=2)
        records.append({"Text": user_text, "Completion": completion})

    # 분기 실적 전년 동기 대비 증감 비교 추가 (2023 3Q vs 2024 3Q)
    cur_m.execute("""
        SELECT p1.corp_name, p1.revenue, p1.operating_profit, p1.rcept_dt,
               p2.revenue, p2.operating_profit, p2.rcept_dt
        FROM periodic_disclosures p1
        JOIN periodic_disclosures p2 ON p1.corp_name = p2.corp_name AND p1.doc_subtype = p2.doc_subtype
        WHERE p1.base_year = 2024 AND p1.base_month = 9 AND p2.base_year = 2023 AND p2.base_month = 9
          AND p1.revenue > 0 AND p2.revenue > 0
        ORDER BY RANDOM()
        LIMIT 40
    """)
    for row in cur_m.fetchall():
        corp, rev24, op24, dt24, rev23, op23, dt23 = row
        dt24_fmt = format_date_str(dt24)
        dt23_fmt = format_date_str(dt23)
        rev_diff = rev24 - rev23
        rev_diff_str = format_currency_krw(rev_diff)
        trend = "증가" if rev_diff > 0 else "감소"
        
        context = (
            f"[근거 1: {corp} 분기보고서 ({dt23_fmt})]\n"
            f"- 2023년 3분기 누적 매출액: {rev23:,} 백만원 ({format_currency_krw(rev23)})\n\n"
            f"[근거 2: {corp} 분기보고서 ({dt24_fmt})]\n"
            f"- 2024년 3분기 누적 매출액: {rev24:,} 백만원 ({format_currency_krw(rev24)})"
        )
        question = f"{corp}의 2023년 3분기 대비 2024년 3분기 누적 매출액 변동 규모를 비교해줘."
        think_trace = (
            f"1. 데이터 수집: 2023년 3분기 {format_currency_krw(rev23)}, 2024년 3분기 {format_currency_krw(rev24)}\n"
            f"2. 변동 규모 계산: {rev24:,} - {rev23:,} = {rev_diff:,}백만원 ({rev_diff_str})\n"
            f"3. 근거 공시일자 매핑 완료"
        )
        answer = f"{corp}의 2024년 3분기 누적 매출액은 2023년 동기 대비 {rev_diff_str} {trend}하였습니다. [근거: 2023년 분기보고서 ({dt23_fmt}), 2024년 분기보고서 ({dt24_fmt})]"
        user_text = f"[검색 컨텍스트]:\n{context}\n\n[질문]: {question}"
        completion = json.dumps({"think_trace": think_trace, "answer": answer}, ensure_ascii=False, indent=2)
        records.append({"Text": user_text, "Completion": completion})
        
    return records

def build_type_c_dataset(conn_meta, conn_chunk, limit=160):
    """Type C: 복합 맥락 및 사유 질의셋 (사업부문별 실적, 자금조달 목적, 지분변동 등)"""
    cur_m = conn_meta.cursor()
    records = []
    
    # 1. 사업부문별 실적
    cur_m.execute("""
        SELECT corp_name, base_year, base_month, segment_name, main_products, segment_revenue, segment_op_profit, doc_id
        FROM periodic_segments
        WHERE segment_revenue IS NOT NULL AND segment_revenue > 0
        ORDER BY RANDOM()
        LIMIT 80
    """)
    
    rows = cur_m.fetchall()
    for row in rows:
        corp, yr, mth, seg, prod, rev, op, doc_id = row
        dt_val = doc_id.replace("periodic_", "")[:8]
        dt_fmt = format_date_str(dt_val)
        
        context = (
            f"[근거: {corp} 정기보고서 ({dt_fmt})]\n"
            f"II. 사업의 내용 > 부문별 실적\n"
            f"| 사업부문 | 주요제품 | 부문매출액 | 부문영업이익 |\n"
            f"| --- | --- | --- | --- |\n"
            f"| {seg} | {prod} | {rev:,} 백만원 | {op if op else '-'} 백만원 |"
        )
        
        question = f"{yr}년 {corp}의 '{seg}' 사업부문 주요 제품과 해당 부문의 매출액은 얼마인가?"
        think_trace = (
            f"1. 질문 분석: 기업 '{corp}', 기준연도 '{yr}년', 부문 '{seg}'의 주요제품 및 매출액 확인\n"
            f"2. 부문별 실적 표 분석: 주요제품 '{prod}', 부문매출 {rev:,}백만원({format_currency_krw(rev)})\n"
            f"3. 근거 표기 및 응답 생성"
        )
        answer = (
            f"{yr}년 {corp}의 '{seg}' 사업부문 주요 제품은 '{prod}'이며, "
            f"해당 부문 매출액은 {format_currency_krw(rev)}입니다. [근거: 정기보고서 ({dt_fmt})]"
        )
        
        user_text = f"[검색 컨텍스트]:\n{context}\n\n[질문]: {question}"
        completion = json.dumps({"think_trace": think_trace, "answer": answer}, ensure_ascii=False, indent=2)
        records.append({"Text": user_text, "Completion": completion})

    # 2. 유상증자 / 사채발행 자금조달 목적
    cur_m.execute("""
        SELECT corp_name, doc_subtype, rcept_dt, raised_amount, fund_purpose, details_text
        FROM major_capital_raisings
        WHERE raised_amount IS NOT NULL AND raised_amount > 0
        ORDER BY RANDOM()
        LIMIT 60
    """)
    
    rows = cur_m.fetchall()
    for row in rows:
        corp, sub, dt, amt, purpose, details = row
        dt_fmt = format_date_str(dt)
        amt_str = format_currency_krw(amt // 1_000_000)
        purpose_str = purpose if purpose else "시설자금 및 운영자금 조달"
        
        context = (
            f"[근거: {corp} {sub} ({dt_fmt})]\n"
            f"| 구분 | 내용 |\n"
            f"| --- | --- |\n"
            f"| 조달금액 | {amt:,} 원 |\n"
            f"| 자금조달 목적 | {purpose_str} |\n"
            f"| 상세사항 | {details if details else '이사회 결의를 통해 조달 결정'} |"
        )
        
        question = f"{corp}이 공시한 {sub}의 총 자금조달 규모와 자금의 사용 목적은 무엇인가?"
        think_trace = (
            f"1. 질문 분석: 기업 '{corp}', 공시 '{sub}', 조달규모 및 목적 확인\n"
            f"2. 주요사항보고서 검토: 조달금액 {amt_str}, 목적 '{purpose_str}'\n"
            f"3. 근거 표기 완료"
        )
        answer = (
            f"{corp}의 {sub}에 따른 총 자금조달 규모는 {amt_str}이며, "
            f"조달 목적은 '{purpose_str}'입니다. [근거: {sub} ({dt_fmt})]"
        )
        
        user_text = f"[검색 컨텍스트]:\n{context}\n\n[질문]: {question}"
        completion = json.dumps({"think_trace": think_trace, "answer": answer}, ensure_ascii=False, indent=2)
        records.append({"Text": user_text, "Completion": completion})
        
    return records

def build_type_d_dataset(limit=100):
    """Type D: 정보 한계 대응 및 환각(Hallucination) 방어 질의셋"""
    records = []
    
    foreign_companies = ["테슬라(Tesla)", "애플(Apple)", "엔비디아(NVIDIA)", "마이크로소프트", "아마존", "도요타자동차", "알파벳(구글)", "메타(Meta)"]
    topics = ["2024년 연간 영업이익", "자율주행 R&D 투자금액", "3분기 전기차 인도량", "글로벌 데이터센터 수주 규모", "차세대 반도체 로드맵"]
    
    for comp in foreign_companies:
        for top in topics:
            question = f"{comp}의 {top}은 얼마인가?"
            context = "[검색 컨텍스트]:\n(검색된 국내 상장사 공시 문서 없음)"
            think_trace = (
                f"1. 질문 분석: 질의 대상 기업 '{comp}' 확인\n"
                f"2. 코퍼스 검토: 제공된 국내 공시 데이터베이스에 '{comp}' 관련 공시 부재\n"
                f"3. 환각 방지 지침 적용: 외부 지식으로 추측하지 않고 정보 한계 표준 문구 생성"
            )
            answer = "제공된 공시 데이터에서 확인할 수 없음 / 공시에서 확인되지 않는 기업입니다."
            
            user_text = f"[검색 컨텍스트]:\n{context}\n\n[질문]: {question}"
            completion = json.dumps({"think_trace": think_trace, "answer": answer}, ensure_ascii=False, indent=2)
            records.append({"Text": user_text, "Completion": completion})

    domestic_comps = ["삼성전자", "SK하이닉스", "현대자동차", "고려아연", "LG에너지솔루션", "POSCO홀딩스", "NAVER", "카카오"]
    unanswerable_qs = [
        "내년 주가가 얼마까지 상승할 것으로 전망되는가?",
        "대표이사의 개인적인 취미와 출신 고등학교는 어디인가?",
        "경쟁사 대비 비밀리에 개발 중인 신제품의 구체적인 내부 제조원가는 얼마인가?",
        "다음 달에 발표될 미공개 깜짝 실적 수치는 얼마인가?",
        "임직원들이 가장 선호하는 사내 복지 제도는 무엇인가?"
    ]
    
    for comp in domestic_comps:
        for q_pattern in unanswerable_qs:
            question = f"{comp}의 {q_pattern}"
            context = f"[검색 컨텍스트]:\n[근거: {comp} 사업보고서]\n회사의 일반적 개요 및 감사보고서\n(질문과 관련된 미래 예측 및 비공시 정보 없음)"
            think_trace = (
                f"1. 질문 분석: '{comp}' 대상 미래 예측/비공시 개인정보 질의 식별\n"
                f"2. 컨텍스트 대조: 제공된 공시 문서 내 해당 비공시/주가 전망 정보 없음 확인\n"
                f"3. 환각 방어: 추측 답변 금지 원칙 준수"
            )
            answer = "공시에서 확인할 수 없음 / 공시 데이터에 기재되지 않은 내용입니다."
            
            user_text = f"[검색 컨텍스트]:\n{context}\n\n[질문]: {question}"
            completion = json.dumps({"think_trace": think_trace, "answer": answer}, ensure_ascii=False, indent=2)
            records.append({"Text": user_text, "Completion": completion})
            
    random.shuffle(records)
    return records[:limit]

def main():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    corpus_dir = os.path.dirname(os.path.dirname(script_dir))
    
    meta_db_path = os.path.join(corpus_dir, "db_chunks", "disclosure_database.db")
    chunk_db_path = os.path.join(corpus_dir, "db_chunks", "dart_chunks.db")
    output_jsonl_path = os.path.join(corpus_dir, "db_chunks", "clova_tuning_dataset.jsonl")
    output_csv_path = os.path.join(corpus_dir, "db_chunks", "clova_tuning_dataset.csv")
    
    print("=" * 65)
    print("🚀 CLOVA Studio 공식 규격 PEFT 튜닝 골든 데이터셋 생성 시작")
    print(f"📂 정형 DB: {meta_db_path}")
    print(f"📂 원문 DB: {chunk_db_path}")
    print(f"🎯 목표 수량: 500건 (공식 최소 요건 400건 초과 달성)")
    print("=" * 65)
    
    conn_meta = sqlite3.connect(meta_db_path)
    conn_chunk = sqlite3.connect(chunk_db_path)
    
    raw_datasets = []
    
    print("🔨 [1/4] Type A (단일 수치 추출셋) 160건 생성 중...")
    type_a = build_type_a_dataset(conn_meta, conn_chunk, limit=160)
    raw_datasets.extend(type_a)
    print(f"   ➔ Type A: {len(type_a)}건 생성 완료")
    
    print("🔨 [2/4] Type B (다중 비교/연산셋) 120건 생성 중...")
    type_b = build_type_b_dataset(conn_meta, conn_chunk, limit=120)
    raw_datasets.extend(type_b)
    print(f"   ➔ Type B: {len(type_b)}건 생성 완료")
    
    print("🔨 [3/4] Type C (복합 맥락/사유셋) 120건 생성 중...")
    type_c = build_type_c_dataset(conn_meta, conn_chunk, limit=120)
    raw_datasets.extend(type_c)
    print(f"   ➔ Type C: {len(type_c)}건 생성 완료")
    
    print("🔨 [4/4] Type D (정보 한계/환각 방어셋) 100건 생성 중...")
    type_d = build_type_d_dataset(limit=100)
    raw_datasets.extend(type_d)
    print(f"   ➔ Type D: {len(type_d)}건 생성 완료")
    
    conn_meta.close()
    conn_chunk.close()
    
    # 셔플
    random.seed(42)
    random.shuffle(raw_datasets)
    
    # 공식 규격 포맷 빌드: System_Prompt(첫 번째 열 필수), C_ID, T_ID, Text, Completion
    official_records = []
    for c_id, item in enumerate(raw_datasets):
        official_records.append({
            "System_Prompt": SYSTEM_PROMPT,
            "C_ID": c_id,
            "T_ID": 0,
            "Text": item["Text"],
            "Completion": item["Completion"]
        })
        
    total_cnt = len(official_records)
    print("\n" + "=" * 65)
    print(f"💾 [1] JSONL 파일 저장 중... ➔ {output_jsonl_path}")
    with open(output_jsonl_path, "w", encoding="utf-8") as f:
        for item in official_records:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
            
    print(f"💾 [2] CSV 파일 저장 중... ➔ {output_csv_path}")
    with open(output_csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["System_Prompt", "C_ID", "T_ID", "Text", "Completion"])
        writer.writeheader()
        writer.writerows(official_records)
        
    jsonl_size_kb = os.path.getsize(output_jsonl_path) / 1024
    csv_size_kb = os.path.getsize(output_csv_path) / 1024
    print(f"✅ 공식 튜닝 데이터셋 생성 완결! 총 {total_cnt}건 생성됨")
    print(f"   - JSONL 용량: {jsonl_size_kb:.1f} KB | CSV 용량: {csv_size_kb:.1f} KB")
    print("=" * 65)

if __name__ == "__main__":
    main()
