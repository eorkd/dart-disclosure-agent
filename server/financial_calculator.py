"""
공시 전용 만능 파이썬 정밀 금융 계산기 (financial_calculator.py)

[기능]:
1. [Tier 1] 12대 표준 금융 공식 라이브러리 (오차 0.00%)
   - 1. 증감률, 증감액 및 손익전환(흑전/적전/적축/적지) 판정
   - 2. 기업 간 비교 (격차, 배수, 순위)
   - 3. 부문/제품별 매출 비중 (Share %)
   - 4. 수익성 지표 (영업이익률, 순이익률, 매출총이익률)
   - 5. 안정성 지표 (부채비율, 유동비율, 순차입금, 순차입금비율)
   - 6. 지분율 변동폭(%p) 및 신주발행 지분 희석률
   - 7. 다중 공시 항목 합산(Sum) 및 산술 평균(Avg)
   - 8. 연평균 복합 성장률 (CAGR)
   - 9. 1인당 생산성 (1인당 매출, 1인당 평균 급여)
   - 10. R&D / Capex 매출 대비 집약도(%)
   - 11. 배당 지표 (배당성향 %, 배당수익률 %)
   - 12. 계약 이행률(%) 및 잔여 계약금액
2. [Tier 2] 범용 안전 동적 수식 계산기 (SafeMathEvaluator)
   - AST 기반 안전한 사칙연산/거듭제곱/괄호 수식 연산기 (오차 0.00%)
3. 원/억원/조/천주 단위 지능형 한국어 환산기
"""

import ast
import operator
import math
from typing import Dict, Any, Optional, Tuple, List, Union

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
    hundred_m = rem % 100_000_000
    
    if trillion > 0 and billion > 0:
        return f"{sign}{trillion:,}조 {billion:,}억 원"
    elif trillion > 0:
        return f"{sign}{trillion:,}조 원"
    elif billion > 0:
        return f"{sign}{billion:,}억 원"
    else:
        return f"{sign}{abs_won:,}원"

def format_won_raw(val_won: Optional[float]) -> str:
    """원 단위 정수/실수를 읽기 쉬운 원/억원/조 단위 문자열로 변환"""
    if val_won is None or val_won == 0:
        return "0원"
    return format_currency_krw(val_won / 1_000_000)

class SafeMathEvaluator:
    """
    AST(Abstract Syntax Tree) 기반 안전한 파이썬 산술 수식 평가기
    - eval()의 보안 위험(RCE) 없이 순수 수학 연산만 안전하고 정확하게 계산
    """
    _ALLOWED_OPERATORS = {
        ast.Add: operator.add,
        ast.Sub: operator.sub,
        ast.Mult: operator.mul,
        ast.Div: operator.truediv,
        ast.Pow: operator.pow,
        ast.USub: operator.neg,
        ast.UAdd: operator.pos,
    }

    @classmethod
    def evaluate(cls, expression: str) -> Optional[float]:
        try:
            # 쉼표 제거 및 공백 정제
            clean_expr = expression.replace(",", "").strip()
            node = ast.parse(clean_expr, mode='eval')
            return float(cls._eval_node(node.body))
        except Exception:
            return None

    @classmethod
    def _eval_node(cls, node):
        if isinstance(node, ast.Constant):  # Python 3.8+
            return node.value
        elif isinstance(node, ast.BinOp):
            op_type = type(node.op)
            if op_type in cls._ALLOWED_OPERATORS:
                left = cls._eval_node(node.left)
                right = cls._eval_node(node.right)
                return cls._ALLOWED_OPERATORS[op_type](left, right)
        elif isinstance(node, ast.UnaryOp):
            op_type = type(node.op)
            if op_type in cls._ALLOWED_OPERATORS:
                operand = cls._eval_node(node.operand)
                return cls._ALLOWED_OPERATORS[op_type](operand)
        raise ValueError(f"지원되지 않는 연산 표현식: {ast.dump(node)}")

class FinancialCalculator:
    """
    12대 표준 금융 공식 라이브러리
    """

    # 1. 증감률 & 손익 상태 판정 (흑전/적전/적지/적축)
    @staticmethod
    def calculate_growth_with_status(base_val: float, target_val: float) -> Dict[str, Any]:
        diff = target_val - base_val
        
        # 손익 전환 판정
        status = "변동없음"
        if base_val < 0 and target_val > 0:
            status = "흑자전환"
            pct = None
        elif base_val > 0 and target_val < 0:
            status = "적자전환"
            pct = None
        elif base_val < 0 and target_val < 0:
            status = "적자지속(적자축소)" if abs(target_val) < abs(base_val) else "적자지속(적자확대)"
            pct = round(((target_val - base_val) / abs(base_val)) * 100.0, 2)
        else:
            pct = round((diff / abs(base_val)) * 100.0, 2) if base_val != 0 else 0.0
            status = "증가" if diff > 0 else ("감소" if diff < 0 else "변동없음")
            
        return {
            "diff": diff,
            "pct": pct,
            "status": status,
            "diff_str": format_currency_krw(abs(diff)),
            "pct_str": f"{pct:+.2f}%" if pct is not None else status
        }

    # 2. 기업 간 비교 (격차, 배수, 순위)
    @staticmethod
    def compare_companies(corp1: str, val1: float, corp2: str, val2: float, metric_name: str = "수치") -> str:
        gap = abs(val1 - val2)
        gap_str = format_currency_krw(gap)
        
        if val1 > val2:
            leader, trailer = corp1, corp2
            lead_val, trail_val = val1, val2
        else:
            leader, trailer = corp2, corp1
            lead_val, trail_val = val2, val1
            
        ratio = round(lead_val / trail_val, 2) if trail_val > 0 else None
        ratio_str = f" (약 {ratio}배)" if ratio else ""
        
        return (
            f"[기업 간 정밀 비교 결과]\n"
            f"- {metric_name} 우위 기업: {leader} ({format_currency_krw(lead_val)})\n"
            f"- {metric_name} 비교 기업: {trailer} ({format_currency_krw(trail_val)})\n"
            f"- 두 기업 간 격차: {gap_str} (격차 공식: |{lead_val:,} - {trail_val:,}| = {gap:,} 백만원){ratio_str}\n"
            f"※ [지침]: {leader}의 {metric_name}가 {trailer}보다 {gap_str} 더 크다고 명시하십시오."
        )

    # 3. 부문/제품별 비중 (Share %)
    @staticmethod
    def calculate_share(segment_val: float, total_val: float, seg_name: str = "부문") -> str:
        if total_val == 0:
            share_pct = 0.0
        else:
            share_pct = round((segment_val / total_val) * 100.0, 2)
            
        return (
            f"[부문별 비중 연산 결과]\n"
            f"- 전체 실적: {format_currency_krw(total_val)}\n"
            f"- {seg_name} 실적: {format_currency_krw(segment_val)}\n"
            f"- 차지하는 비중: {share_pct:.2f}% [공식: ({segment_val:,} / {total_val:,}) * 100 = {share_pct:.2f}%]\n"
            f"※ [지침]: {seg_name}의 비중은 {share_pct:.2f}%로 명시하십시오."
        )

    # 4. 수익성 비율 (영업이익률, 순이익률, 매출총이익률)
    @staticmethod
    def calculate_margin(profit: float, revenue: float, margin_name: str = "영업이익률") -> str:
        margin_pct = round((profit / revenue) * 100.0, 2) if revenue != 0 else 0.0
        return (
            f"[{margin_name} 정밀 계산 결과]\n"
            f"- 매출액: {format_currency_krw(revenue)}\n"
            f"- 해당 손익: {format_currency_krw(profit)}\n"
            f"- {margin_name}: {margin_pct:.2f}% [공식: ({profit:,} / {revenue:,}) * 100 = {margin_pct:.2f}%]"
        )

    # 5. 안정성 비율 & 순차입금 (Net Debt)
    @staticmethod
    def calculate_stability(total_assets: float, total_liab: float, total_equity: float, 
                            total_debt: Optional[float] = None, cash_equiv: Optional[float] = None) -> str:
        debt_ratio = round((total_liab / total_equity) * 100.0, 2) if total_equity != 0 else 0.0
        equity_ratio = round((total_equity / total_assets) * 100.0, 2) if total_assets != 0 else 0.0
        
        res = [
            f"[재무 안정성 지표 정밀 계산]",
            f"- 부채총계: {format_currency_krw(total_liab)} / 자본총계: {format_currency_krw(total_equity)}",
            f"- 부채비율: {debt_ratio:.2f}% [공식: ({total_liab:,} / {total_equity:,}) * 100]",
            f"- 자기자본비율: {equity_ratio:.2f}% [공식: ({total_equity:,} / {total_assets:,}) * 100]"
        ]
        
        if total_debt is not None and cash_equiv is not None:
            net_debt = total_debt - cash_equiv
            net_debt_ratio = round((net_debt / total_equity) * 100.0, 2) if total_equity != 0 else 0.0
            res.append(f"- 순차입금(차입금 - 현금성자산): {format_currency_krw(net_debt)}")
            res.append(f"- 순차입금비율: {net_debt_ratio:.2f}%")
            
        return "\n".join(res)

    # 6. 지분율 변동폭 (%p) 및 신주발행 희석률
    @staticmethod
    def calculate_shareholding_delta(base_ratio: float, new_ratio: float, reporter: str = "보고자") -> str:
        diff_p = round(new_ratio - base_ratio, 2)
        trend = "증가" if diff_p > 0 else ("감소" if diff_p < 0 else "변동없음")
        return (
            f"[지분율 변동 정밀 계산]\n"
            f"- {reporter} 기존 지분율: {base_ratio:.2f}%\n"
            f"- {reporter} 변동 후 지분율: {new_ratio:.2f}%\n"
            f"- 지분율 변동폭: {abs(diff_p):.2f}%p {trend} [공식: {new_ratio:.2f}% - {base_ratio:.2f}% = {diff_p:+.2f}%p]"
        )

    # 7. 다중 항목 합산 (Sum) 및 평균 (Avg)
    @staticmethod
    def aggregate_items(items: List[Tuple[str, float]], unit_won: bool = False) -> str:
        total = sum(v for _, v in items)
        avg = total / len(items) if items else 0.0
        
        fmt_func = format_won_raw if unit_won else format_currency_krw
        
        lines = ["[다중 항목 정밀 합산 결과]"]
        for name, val in items:
            lines.append(f"- {name}: {fmt_func(val)}")
        lines.append(f"- ★ 총 합계금액: {fmt_func(total)} (항목 {len(items)}건 합산)")
        lines.append(f"- 건당 평균금액: {fmt_func(avg)}")
        return "\n".join(lines)

    # 8. 연평균 복합 성장률 (CAGR)
    @staticmethod
    def calculate_cagr(start_val: float, end_val: float, years_n: int) -> str:
        if start_val <= 0 or end_val <= 0 or years_n <= 0:
            return "연평균 성장률(CAGR) 산정 불가 (수치 음수/0)"
            
        cagr = ((end_val / start_val) ** (1.0 / years_n) - 1.0) * 100.0
        return (
            f"[연평균 복합 성장률 (CAGR) 계산 결과]\n"
            f"- 기초 수치 (Year 0): {format_currency_krw(start_val)}\n"
            f"- 기말 수치 (Year {years_n}): {format_currency_krw(end_val)}\n"
            f"- 기간: {years_n}년간\n"
            f"- 연평균 성장률 (CAGR): {cagr:+.2f}% [공식: (({end_val:,} / {start_val:,}) ^ (1/{years_n}) - 1) * 100]"
        )

    # 9. 1인당 생산성 및 급여
    @staticmethod
    def calculate_per_capita(total_metric: float, num_employees: int, metric_name: str = "매출액") -> str:
        if num_employees <= 0:
            return "직원수 정보 부재로 1인당 지표 산정 불가"
            
        per_capita_won = (total_metric * 1_000_000) / num_employees
        per_capita_str = format_won_raw(per_capita_won)
        return (
            f"[1인당 {metric_name} 생산성 지표]\n"
            f"- 총 {metric_name}: {format_currency_krw(total_metric)}\n"
            f"- 총 임직원 수: {num_employees:,} 명\n"
            f"- 직원 1인당 {metric_name}: 약 {per_capita_str} (인당 {per_capita_won:,.0f} 원)"
        )

    # 10. R&D 집약도 (%)
    @staticmethod
    def calculate_rnd_intensity(rnd_cost: float, revenue: float) -> str:
        rnd_ratio = round((rnd_cost / revenue) * 100.0, 2) if revenue != 0 else 0.0
        return (
            f"[매출액 대비 R&D(연구개발비) 집약도]\n"
            f"- 연간 매출액: {format_currency_krw(revenue)}\n"
            f"- 연구개발비 총액: {format_currency_krw(rnd_cost)}\n"
            f"- 매출액 대비 R&D 비중: {rnd_ratio:.2f}% [공식: ({rnd_cost:,} / {revenue:,}) * 100]"
        )

    # 11. 배당 지표 (배당성향 %)
    @staticmethod
    def calculate_dividend_payout(total_dividend: float, net_income: float) -> str:
        if net_income <= 0:
            payout_str = "당기순손실(적자)로 배당성향 산정 불가"
        else:
            payout = round((total_dividend / net_income) * 100.0, 2)
            payout_str = f"{payout:.2f}% [공식: ({total_dividend:,} / {net_income:,}) * 100]"
            
        return (
            f"[배당성향 정밀 계산 결과]\n"
            f"- 당기순이익: {format_currency_krw(net_income)}\n"
            f"- 배당금 총액: {format_currency_krw(total_dividend)}\n"
            f"- 배당성향: {payout_str}"
        )

    # 12. 계약 이행률 및 잔여액
    @staticmethod
    def calculate_contract_fulfillment(total_amount: float, fulfilled_amount: float) -> str:
        rem_won = total_amount - fulfilled_amount
        ratio = round((fulfilled_amount / total_amount) * 100.0, 2) if total_amount != 0 else 0.0
        return (
            f"[계약 이행률 및 잔여 계약액 정밀 연산]\n"
            f"- 총 계약금액: {format_won_raw(total_amount)}\n"
            f"- 기이행금액(기성고): {format_won_raw(fulfilled_amount)}\n"
            f"- 현재 이행률: {ratio:.2f}%\n"
            f"- 잔여 계약금액: {format_won_raw(rem_won)} ({rem_won:,} 원)"
        )

    # 통합 비교 포맷터
    @staticmethod
    def format_multi_period_comparison(corp_name: str, p1_data: Dict[str, Any], p2_data: Dict[str, Any]) -> str:
        yr1, rev1, op1, dt1 = p1_data["year"], p1_data["revenue"], p1_data["op"], p1_data["dt"]
        yr2, rev2, op2, dt2 = p2_data["year"], p2_data["revenue"], p2_data["op"], p2_data["dt"]
        
        rev_res = FinancialCalculator.calculate_growth_with_status(rev1, rev2)
        op_res = FinancialCalculator.calculate_growth_with_status(op1, op2)
        
        rev1_str = format_currency_krw(rev1)
        rev2_str = format_currency_krw(rev2)
        op1_str = format_currency_krw(op1)
        op2_str = format_currency_krw(op2)
        
        report_str = (
            f"[파이썬 정밀 연산 결과 (수학 공식 검증 완료)]\n"
            f"- 대상 기업: {corp_name}\n"
            f"- {yr1}년 실적 [근거: {corp_name} {p1_data.get('rep_name', '사업보고서')} ({dt1}) | 목차: III. 재무에 관한 사항 > 요약 재무정보]: 매출 {rev1_str}, 영업이익 {op1_str}\n"
            f"- {yr2}년 실적 [근거: {corp_name} {p2_data.get('rep_name', '사업보고서')} ({dt2}) | 목차: III. 재무에 관한 사항 > 요약 재무정보]: 매출 {rev2_str}, 영업이익 {op2_str}\n"
            f"- 매출액 변동: {rev_res['diff_str']} {rev_res['status']} ({rev_res['pct_str']})\n"
            f"- 영업이익 변동: {op_res['diff_str']} {op_res['status']} ({op_res['pct_str']})\n"
            f"\n※ [지침]: 최종 답변 작성 시 반드시 위 파이썬 계산 수치(매출 {rev_res['pct_str']}, 영업이익 {op_res['pct_str']})를 인용하고, 참고한 모든 근거 공시와 목차를 나열하십시오."
        )
        return report_str

    @staticmethod
    def format_multi_corp_comparison(corp1_data: Dict[str, Any], corp2_data: Dict[str, Any], year: Optional[int] = None) -> str:
        """
        2개 기업 실적 1:1 비교 포맷터
        """
        c1, c2 = corp1_data["corp_name"], corp2_data["corp_name"]
        dt1, dt2 = corp1_data.get("dt", ""), corp2_data.get("dt", "")
        rep1, rep2 = corp1_data.get("rep_name", "사업보고서"), corp2_data.get("rep_name", "사업보고서")
        
        rev1, rev2 = corp1_data.get("revenue"), corp2_data.get("revenue")
        op1, op2 = corp1_data.get("op"), corp2_data.get("op")
        
        rev1_str = format_currency_krw(rev1) if rev1 is not None else "-"
        rev2_str = format_currency_krw(rev2) if rev2 is not None else "-"
        op1_str = format_currency_krw(op1) if op1 is not None else "-"
        op2_str = format_currency_krw(op2) if op2 is not None else "-"
        
        yr_str = f"{year}년 " if year else ""
        
        comparison_lines = []
        if rev1 is not None and rev2 is not None:
            rev_diff = abs(rev1 - rev2)
            rev_lead = c1 if rev1 > rev2 else c2
            comparison_lines.append(f"- 매출액 비교: {rev_lead} 우위 (격차: {format_currency_krw(rev_diff)})")
            
        if op1 is not None and op2 is not None:
            op_diff = abs(op1 - op2)
            op_lead = c1 if op1 > op2 else c2
            comparison_lines.append(f"- 영업이익 비교: {op_lead} 우위 (격차: {format_currency_krw(op_diff)})")
            
        comp_summary = "\n".join(comparison_lines)
        
        rev1_disp = f"{rev1:,}" if rev1 is not None else "-"
        rev2_disp = f"{rev2:,}" if rev2 is not None else "-"
        op1_disp = f"{op1:,}" if op1 is not None else "-"
        op2_disp = f"{op2:,}" if op2 is not None else "-"
        rev_gap_str = format_currency_krw(abs(rev1 - rev2)) if rev1 is not None and rev2 is not None else "-"
        op_gap_str = format_currency_krw(abs(op1 - op2)) if op1 is not None and op2 is not None else "-"

        table_str = (
            f"[근거: {c1} {rep1} ({dt1}) | 목차: III. 재무에 관한 사항 > 요약 재무정보, {c2} {rep2} ({dt2}) | 목차: III. 재무에 관한 사항 > 요약 재무정보]\n"
            f"[파이썬 정밀 연산 기반 {yr_str}기업 간 실적 비교]\n"
            f"| 구분 | {c1} ({yr_str}실적) | {c2} ({yr_str}실적) | 격차 (차이) |\n"
            f"| --- | --- | --- | --- |\n"
            f"| 매출액 | {rev1_disp} ({rev1_str}) | {rev2_disp} ({rev2_str}) | {rev_gap_str} |\n"
            f"| 영업이익 | {op1_disp} ({op1_str}) | {op2_disp} ({op2_str}) | {op_gap_str} |\n\n"
            f"[정밀 비교 분석]\n{comp_summary}\n"
            f"\n※ [지침]: 최종 답변 작성 시 반드시 두 기업의 수치와 격차를 모두 인용하고, 양사의 근거 공시를 모두 명시하십시오."
        )
        return table_str

    @staticmethod
    def format_n_corp_comparison(corps_data: List[Dict[str, Any]], year: Optional[int] = None) -> str:
        """
        N개(3개 이상 포함) 다중 기업 실적 종합 비교 포맷터
        """
        if not corps_data:
            return ""
        if len(corps_data) == 2:
            return FinancialCalculator.format_multi_corp_comparison(corps_data[0], corps_data[1], year=year)

        yr_str = f"{year}년 " if year else ""
        c_names = [c["corp_name"] for c in corps_data]
        c_names_str = ", ".join(c_names)

        citations = []
        table_rows = []
        for c in corps_data:
            cname = c["corp_name"]
            rep = c.get("rep_name", "사업보고서")
            dt = c.get("dt", "")
            citations.append(f"{cname} {rep} ({dt}) | 목차: III. 재무에 관한 사항 > 요약 재무정보")

            rev = c.get("revenue")
            op = c.get("op")
            rev_str = format_currency_krw(rev) if rev is not None else "-"
            op_str = format_currency_krw(op) if op is not None else "-"
            rev_disp = f"{rev:,}" if rev is not None else "-"
            op_disp = f"{op:,}" if op is not None else "-"

            table_rows.append(f"| {cname} | {rev_disp} | {rev_str} | {op_disp} | {op_str} |")

        # 매출액 및 영업이익 순위 산출
        valid_rev = [(c["corp_name"], c["revenue"]) for c in corps_data if c.get("revenue") is not None]
        valid_rev.sort(key=lambda x: x[1], reverse=True)
        rev_rank_str = " > ".join(f"{i+1}위 {name} ({format_currency_krw(val)})" for i, (name, val) in enumerate(valid_rev))

        valid_op = [(c["corp_name"], c["op"]) for c in corps_data if c.get("op") is not None]
        valid_op.sort(key=lambda x: x[1], reverse=True)
        op_rank_str = " > ".join(f"{i+1}위 {name} ({format_currency_krw(val)})" for i, (name, val) in enumerate(valid_op))

        citations_str = ", ".join(citations)
        table_body = "\n".join(table_rows)

        report_str = (
            f"[근거: {citations_str}]\n"
            f"[파이썬 정밀 연산 기반 {yr_str}다중 기업({c_names_str}) 실적 비교]\n"
            f"| 기업명 | {yr_str}매출액 (백만원) | 한글 환산 매출액 | {yr_str}영업이익 (백만원) | 한글 환산 영업이익 |\n"
            f"| --- | --- | --- | --- | --- |\n"
            f"{table_body}\n\n"
            f"[정밀 비교 분석]\n"
            f"- 매출액 순위: {rev_rank_str}\n"
            f"- 영업이익 순위: {op_rank_str}\n"
            f"\n※ [지침]: 최종 답변 작성 시 반드시 위 모든 기업({c_names_str})의 수치(매출액, 영업이익)를 각 기업별로 빠짐없이 인용하고, 모든 근거 공시와 목차를 나열하십시오."
        )
        return report_str

    @staticmethod
    def format_multi_year_trend(corp_name: str, multi_year_data: List[Dict[str, Any]]) -> str:
        """
        3개년 이상 다개년 실적 추이 포맷터
        """
        sorted_data = sorted(multi_year_data, key=lambda x: x["year"])
        
        sources = [f"{corp_name} {d.get('rep_name', '사업보고서')} ({d.get('dt', '')}) | 목차: III. 재무에 관한 사항 > 요약 재무정보" for d in sorted_data]
        src_tag = f"[근거: {', '.join(sources)}]"
        
        table_header = "| 과목 | " + " | ".join([f"{d['year']}년 실적" for d in sorted_data]) + " |"
        table_divider = "| --- | " + " | ".join(["---" for _ in sorted_data]) + " |"
        
        rev_row = "| 매출액 | " + " | ".join([f"{d['revenue']:,} ({format_currency_krw(d['revenue'])})" if d.get('revenue') is not None else "-" for d in sorted_data]) + " |"
        op_row = "| 영업이익 | " + " | ".join([f"{d['op']:,} ({format_currency_krw(d['op'])})" if d.get('op') is not None else "-" for d in sorted_data]) + " |"
        
        cagr_info = ""
        if len(sorted_data) >= 2:
            first, last = sorted_data[0], sorted_data[-1]
            y_diff = last["year"] - first["year"]
            if y_diff > 0 and first.get("revenue") and last.get("revenue"):
                cagr_res = FinancialCalculator.calculate_cagr(first["revenue"], last["revenue"], y_diff)
                cagr_info = f"\n\n{cagr_res}"
                
        report_str = (
            f"{src_tag}\n"
            f"[파이썬 정밀 연산 기반 {corp_name} 다개년 실적 추이]\n"
            f"{table_header}\n"
            f"{table_divider}\n"
            f"{rev_row}\n"
            f"{op_row}"
            f"{cagr_info}\n"
            f"\n※ [지침]: 최종 답변 작성 시 연도별 실적 추이와 인용된 모든 연도의 근거 공시를 빠짐없이 명시하십시오."
        )
        return report_str

