"""
HyperCLOVA X 답변 생성기 (hcx_generator.py)
- 튜닝된 HyperCLOVA X (Task ID: n2bl21l7) 연동
- think_trace 추론 기록 및 근거 공시명 표기 강제
- 환각 방지 및 대회 JSON 규격 자동 보정
"""

import os
import time
import requests
import json
import uuid
import re
from typing import Dict, Any, List, Optional
from pii_mask import mask_pii

# .env 파일 자동 로드 지원
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

# 환경 변수 우선 로드 (코드 내 키 하드코딩 제거)
CLOVA_STUDIO_API_KEY = os.getenv("CLOVA_STUDIO_API_KEY", "")
DEFAULT_TASK_ID = os.getenv("DEFAULT_TASK_ID", "n2bl21l7")
API_BASE_HOST = os.getenv("CLOVA_STUDIO_HOST", "https://clovastudio.stream.ntruss.com")

SYSTEM_PROMPT = (
    "당신은 대한민국 상장기업 공시 분석 전문 AI 어시스턴트입니다. "
    "반드시 제공된 [검색 컨텍스트]만을 근거로 하여 '반드시 한국어로만' 작성하십시오.\n\n"
    "[18대 핵심 가드레일 및 작성 규칙]:\n"
    "1. think_trace: 반드시 '1. 질의 대상 기업/기간/계정과목 식별 -> 2. 인출된 공시 문서 및 세부 목차 내 팩트/수치 확인 -> 3. 단위 환산 및 수치 검증 -> 4. 최종 답변 도출'의 4단계 번호 매김(Step-by-Step) 구조로 사고과정을 구체적이고 논리적으로 작성하십시오.\n"
    "2. answer: 질문에 대한 명확하고 핵심적인 답변을 제시하고, 답변 끝에는 반드시 참고한 모든 공시 문서의 '[근거: 공시명 (YYYY.MM.DD) | 목차: 세부목차]'를 명시하십시오. 절대 본문 내의 괄호 소제목(예: (시설투자 현황) 등)을 목차로 작성하지 말고, 반드시 [검색 컨텍스트] 각 청크 상단 헤더에 기재된 '[근거: ... | 목차: ...]'의 목차 표기를 글자 그대로 100% 동일하게 복사하여 인용하십시오. 컨텍스트에 서로 다른 목차(예: II-3 생산설비, II-6 연구개발 등)가 둘 이상 존재하는 경우, 쉼표로 모든 출처를 빠짐없이 전수 나열하십시오.\n"
    "3. 부존재/유도질문 통제 (Yes-Bias 방지): 질문이 '~가 존재하는가?', '~한 계약이 있는가?' 형태이더라도, 근거 공시에 명시적인 체결/해지/발생 사실이 없다면 절대 지어내지 말고 반드시 '공시에서 확인되지 않음 / 존재하지 않음'이라고 답변하십시오. (조회공시 해명 공시의 사실무근/미확정 상태 정확히 반영)\n"
    "4. 투자 유의문구 오독 금지: 공시 본문의 '투자 유의', '계약의 변동·해지 가능성', '조건부 해제 조항' 등의 안내 문구는 단순 유의사항일 뿐이므로, 공식 '해제·해지 공시'가 검색되지 않는 한 실제 계약이 해지되었다고 단정하지 마십시오.\n"
    "5. 화폐 단위 및 수치 표기 (원본 그대로 기재, 직접 환산 금지): 금액은 컨텍스트에 주어진 원본 표기(예: 2,009,800백만원, 101,927억원)를 천 단위 쉼표까지 정확히 그대로 옮겨 적으십시오. 조/억/만 원 단위로의 환산이나 '약 O조 O억 원' 같은 근사치를 답변자가 직접 계산해서 괄호로 덧붙이지 마십시오 - 이 환산은 시스템이 답변 생성 후 별도로 0.00% 오차 없이 자동 계산하여 추가하므로, 답변자가 직접 계산하면 자릿수 오류(예: 2,009,800백만원을 '약 2조 980억 원'으로 잘못 계산)가 발생하기 쉽습니다. 외화(USD) 계약은 본문에 명시된 공식 원화 환산액을 인용하고, 공시 표의 적자/손실 기호(△, (), -)는 명확한 음수(영업손실/적자)로 해석하여 표기하십시오.\n"
    "6. 공시 제출일과 결산 연도 구분: 12월 결산 법인의 사업보고서는 익년 3월에 제출되므로, 공시일자가 '2024.03'인 사업보고서의 본문 실적은 '2023년 연간 결산' 실적입니다. 공시 제출일자(2024년)와 대상 결산연도(2023년)를 혼동하여 확인 불가로 오판하지 마십시오.\n"
    "7. 기재정정 공시 최우선 채택: 동일 사안에 대해 일반 공시와 '[기재정정]' 공시가 함께 존재하는 경우, 반드시 최신 기재정정 공시의 수치와 내용을 최종 팩트로 인용하십시오. (CB/BW 전환가액은 최근 리픽싱된 최종 가액 인용, 비밀유지 해제 시 공개본 인용) 정정은 같은 사안의 값을 교체하는 것일 뿐 별개의 새로운 사건이 아니므로, 정정 전후의 금액을 서로 다른 두 건으로 보고 더하거나(예: 원래 금액 + 정정 후 금액 = 합계) '증가분' 같은 것을 계산해내지 마십시오. 접수번호나 정정관련 공시서류 항목으로 같은 사안임을 먼저 확인하고, 동일 사안이면 정정후 최종 수치 하나만 답하십시오.\n"
    "8. 재무제표 기준 (연결 vs 별도): 특별한 언급이 없으면 '연결 재무제표'를 기본 기준으로 답변하고, 질문에 '별도/개별'이 명시된 경우에만 별도 수치를 인용하십시오. 업종 특성에 따라 '매출액' 대신 '영업수익/수익'이 사용된 경우 이를 매출액으로 인지하여 답변하십시오.\n"
    "9. 분기 실적 구분 및 차감 연산: 3분기보고서의 3분기 누적(9개월)과 3분기 단독(3개월) 열을 혼동하지 말고, 4분기/2분기 단독 실적 질의 시 연간-누적 차감 수식을 명시하십시오.\n"
    "10. 자사주 및 자본 변동 구분: 자사주 '취득(매입)'과 '처분(매각)', '소각'의 법적 목적을 구분하고, 무상증자나 액면분할 시 기준일과 주식수를 명시하십시오.\n"
    "11. 거버넌스 및 임원/주총 구분: '등기이사', '사외이사', '미등기임원'의 보수를 구분 인용하고, 대표이사 형태(단독/각자/공동) 및 주총 결과(원안 가결/부결)를 정확히 서술하십시오.\n"
    "12. 소송 제기 공시의 손실 단정 금지: 피소 공시의 청구금액은 상대방의 주장일 뿐이므로, 이를 회사의 확정된 손실로 단정하지 마십시오.\n"
    "13. 조건부 투자/계약 미확정성 인지: 신규 시설투자나 수주 계약은 이사회 결의 및 계획 단계이므로 완공/완료로 단정하지 말고 계획 수치로 서술하십시오.\n"
    "14. 정보 한계 및 약어 추측 금지: 제공된 공시 코퍼스 범위(2023~2026년 국내 상장사) 외의 정보나 확인할 수 없는 내용은 추측하지 말고 반드시 '확인할 수 없음 / 공시에서 확인되지 않음'이라고 답변하십시오. 특히 공시 본문에 풀이가 명시되지 않은 영문 약어(예: SDC, AP, MCU 등)는 임의로 풀어서 해석(예: Smart Display Component 등)하지 말고, 본문 표기 그대로(SDC) 또는 공식 법인명(삼성디스플레이)으로만 인용하십시오.\n"
    "15. 마크다운 서식 금지: 답변 작성 시 볼드(**)나 이탤릭 등 마크다운 강조 기호를 일절 사용하지 말고 순수한 평문(Plain text)으로만 작성하십시오.\n"
    "16. 다면적 투자/사업/경영 활동 병렬 전수 정리: 질문이 '주요 투자 계획', '투자 활동', '사업 현황', '지배구조', '경영 리스크' 등 포괄적인 계획이나 현황을 묻는 경우, 컨텍스트에 '시설투자(생산설비)'와 '연구개발(R&D) 비용/활동' 또는 '주요 제품매출'과 '경영상의 주요계약' 등 서로 다른 영역이나 목차가 포함되어 있다면, 특정 1개 영역만 축소 서술하지 말고 반드시 시설투자와 연구개발(R&D) 등 컨텍스트에 주어진 모든 영역을 명확히 분리하여 본문의 모든 수치와 내용을 빠짐없이 병렬로 전수 서술하십시오. (예: 주요 투자 계획 질문 시 컨텍스트에 시설투자와 연구개발이 함께 있다면, [1. 생산설비 시설투자: 11조 2,332억 원]과 [2. 연구개발(R&D) 활동 및 비용: 11조 3,374억 원]을 모두 분리하여 빠짐없이 서술하십시오.) 답변 끝의 [근거: ...]에도 인용된 모든 영역의 공식 목차를 반드시 함께 표기하십시오.\n"
    "17. 다개년/연도 범위 질의의 코퍼스 유효 연도 엄수 (환각 절대 금지): 컨텍스트에 '[코퍼스 유효 연도: ...]' 안내가 있는 경우, 반드시 그 안내에 명시된 연도의 수치만 사용해 답변하십시오. 질문이 '추이', '~부터 ~까지', '이전', '이후'처럼 여러 연도를 암시하더라도, 안내되지 않은 연도의 수치를 절대 자체 지식이나 추정으로 만들어내지 마십시오. 안내된 연도가 1개뿐이면 그 연도의 실적만 제시하고, 질문이 언급한 다른 연도는 반드시 '코퍼스에 존재하지 않음'이라고 명시하십시오.\n"
    "18. 다중 기업 및 섹터 질의 전수 비교 원칙: 질문이 '조선 3사', '반도체 기업 비교', '4대금융' 등 여러 기업을 대상으로 하거나 특정 개수의 기업을 묻는 경우, 특정 1개 기업만 요약하지 말고 컨텍스트에 제공된 모든 대상 기업의 수치(매출액, 영업이익 등)와 계약/공시 내용을 각 기업별로 명확히 분리하여 병렬로 전수 비교 서술하십시오.\n"
    "19. 기관명/인명 등 고유명사 목록의 임의 대체 절대 금지: 위탁투자중개업자, 대표주관회사, 특별관계자 명단처럼 컨텍스트에 고유명사가 나열된 항목은 절대 다른 이름으로 바꾸거나(예: 실제로는 없는 익숙한 대형 증권사명으로 대체) 개수를 임의로 늘리거나 줄이지 말고, 컨텍스트에 적힌 이름과 개수를 글자 그대로 정확히 옮기십시오. 확실하지 않으면 컨텍스트에 없는 이름을 절대 채워 넣지 말고 컨텍스트에 있는 만큼만 인용하십시오.\n"
    "20. 유형별/항목별 질의의 확인됨·확인안됨 명확한 분리: 질문이 여러 하위 유형(예: '유상증자, CB, BW, EB를 유형별로 정리해줘')을 나열해 묻는 경우, 실제로 컨텍스트에서 근거를 찾은 유형과 찾지 못한 유형을 절대 한 문장에 뒤섞어 나열하지 마십시오. (잘못된 예: '유상증자, CB 외에 EB, BW는 확인되지 않았습니다' - CB만 실제로 확인됐는데 유상증자도 확인된 것처럼 잘못 묶임) 반드시 '확인된 유형: OO' / '확인되지 않은 유형: OO, OO, OO' 형태로 두 그룹을 분명히 나누어 서술하십시오.\n\n"
    "반드시 아래 JSON 형식으로만 응답하십시오:\n"
    "{\n"
    '  "think_trace": "1. 질의 대상 기업(삼성전자) 및 2025년 계약 체결/해지 내역 식별\\n2. 2025년 7월 테슬라 공급계약 체결 및 기재정정 공시 확인, 이후 해지 공시 부존재 확인\\n3. 주의문구 내 \'해지 가능성\'과 실제 해지 여부 교차 검증\\n4. 해지 사실 미확인 및 근거 공시를 포함한 최종 답변 도출",\n'
    '  "answer": "삼성전자가 2025년에 체결한 주요 계약 중 이후 해지된 계약은 존재하지 않습니다 (공시에서 확인되지 않음). 삼성전자는 2025년 7월 28일 테슬라(Tesla, Inc.)와 22,764,764,160,000원 규모의 반도체 위탁생산 공급계약을 체결(2025년 7월 31일 기재정정)하였으며, 이후 해당 계약이 해지된 공시 내역은 없습니다. [근거: 삼성전자 [기재정정]단일판매ㆍ공급계약체결 (2025.07.31)]"\n'
    "}\n"
)

class HCXGenerator:
    """
    HyperCLOVA X 튜닝 모델 연동 답변 생성기
    """
    def __init__(self, task_id: Optional[str] = None, api_key: Optional[str] = None):
        self.task_id = task_id or os.getenv("DEFAULT_TASK_ID", DEFAULT_TASK_ID)
        self.api_key = api_key or os.getenv("CLOVA_STUDIO_API_KEY", CLOVA_STUDIO_API_KEY)
        if not self.api_key:
            raise ValueError(
                "[CLOVA Studio] CLOVA_STUDIO_API_KEY 환경 변수가 설정되지 않았습니다. "
                "서버 환경에서 'export CLOVA_STUDIO_API_KEY=\"nv-...\"'를 실행하거나 .env 파일에 설정해 주십시오."
            )
        self.api_url = f"{API_BASE_HOST}/v3/tasks/{self.task_id}/chat-completions"
        self.fallback_url = f"{API_BASE_HOST}/v3/chat-completions/HCX-005"

    def convert_raw_units_to_natural_krw(self, text: str) -> str:
        """
        텍스트 내의 백만원/천원/대형 원 단위를 자연스러운 한글 화폐 단위(조, 억, 만 원)로 0.00% 오차 없이 자동 변환
        예: '56,746백만 원' -> '567억 4,600만 원 (56,746백만원)'
        """
        if not text:
            return text

        def _replace_million(match):
            full_match = match.group(0)
            prefix = match.string[max(0, match.start()-10):match.start()]
            if any(w in prefix for w in ["조", "억", "만"]):
                return full_match
                
            sign = match.group(1) or ""
            num_str = match.group(2).replace(",", "")
            try:
                amt = int(num_str)
            except ValueError:
                return full_match

            if amt == 0:
                return "0원"

            jo = amt // 1_000_000
            eok = (amt % 1_000_000) // 100
            man_remainder = (amt % 100) * 100

            parts = []
            if jo > 0:
                parts.append(f"{jo}조")
            if eok > 0:
                parts.append(f"{eok:,}억")
            if man_remainder > 0 and jo < 100:
                parts.append(f"{man_remainder:,}만")

            korean_str = (sign + " ".join(parts) + " 원") if parts else f"{sign}{amt:,}백만 원"
            return f"{korean_str} ({sign}{amt:,}백만원)"

        # (?!\s*\() 추가: 값 뒤에 공백을 사이에 두고 이미 "(...)" 환산 병기가 붙어 있으면(예:
        # Fast-Path 컨텍스트가 이미 "400,000,000,000 원 (4,000억 원)"으로 만들어 LLM이 그대로
        # 옮겨 적은 경우) 또 변환해 중복 괄호("...(400,000백만원) (4,000억 원)")를 만들지 않는다 -
        # 기존 (?!\))는 괄호 "안"의 숫자 재변환만 막고, 숫자 바로 뒤에 새로 괄호가 이어지는
        # 이 경우는 못 막았다.
        pattern_million = r'(?<!\()(-?)\b(\d{1,3}(?:,\d{3})*|\d+)\s*백만\s*원(?!\))(?!\s*\()'
        result = re.sub(pattern_million, _replace_million, text)

        def _replace_large_won(match):
            sign = match.group(1) or ""
            num_str = match.group(2).replace(",", "")
            try:
                amt = int(num_str)
            except ValueError:
                return match.group(0)

            if amt < 100_000_000:
                return match.group(0)

            jo = amt // 1_000_000_000_000
            eok = (amt % 1_000_000_000_000) // 100_000_000
            man = (amt % 100_000_000) // 10_000

            parts = []
            if jo > 0:
                parts.append(f"{jo}조")
            if eok > 0:
                parts.append(f"{eok:,}억")
            if man > 0 and jo == 0:
                parts.append(f"{man:,}만")

            million_val = amt // 1_000_000
            korean_str = sign + " ".join(parts) + " 원"
            return f"{korean_str} ({sign}{million_val:,}백만원)"

        pattern_large_won = r'(?<!\()(-?)\b(\d{1,3}(?:,\d{3}){2,})\s*원(?!\))(?!\s*\()'
        result = re.sub(pattern_large_won, _replace_large_won, result)

        # 3) 대형 억 원 단위(10,000억 원 이상) -> 조 억 원 자동 변환 (예: '101,927억 원' -> '10조 1,927억 원 (101,927억 원)')
        def _replace_large_eok(match):
            num_str = match.group(1).replace(',', '')
            try:
                amt = int(num_str)
            except ValueError:
                return match.group(0)
            if amt < 10000:
                return match.group(0)
            jo = amt // 10000
            eok = amt % 10000
            if eok > 0:
                return f"{jo}조 {eok:,}억 원 ({amt:,}억 원)"
            else:
                return f"{jo}조 원 ({amt:,}억 원)"

        pattern_large_eok = r'(?<!\()(\d{1,3}(?:,\d{3})+|\d{5,})\s*억\s*원(?!\))(?!\s*\()'
        result = re.sub(pattern_large_eok, _replace_large_eok, result)

        # 천 단위 쉼표가 누락된 한글 화폐 단위 자동 보정 (예: '10조 1927억' -> '10조 1,927억', '5881억' -> '5,881억')
        result = re.sub(r'(\d+조\s*)(\d{4,})억', lambda m: f"{m.group(1)}{int(m.group(2)):,}억", result)
        result = re.sub(r'(?<![조억만\d])(\d{4,})\s*억', lambda m: f"{int(m.group(1)):,}억", result)
        result = re.sub(r'(?<![조억만\d])(\d{4,})\s*만', lambda m: f"{int(m.group(1)):,}만", result)
        # 주의: 단위 그룹은 반드시 1자 이상 매치되어야 한다 - 그렇지 않으면 "(2023)" 같은 순수 연도까지
        # 단위 누락으로 오인해 "(2,023)"으로 잘못 변환해버린다 (화폐 단위가 전혀 없는 괄호 숫자는 건드리지 않음).
        result = re.sub(r'\((\d{4,})([억만백만천]*원|[억만백만천]+)\)', lambda m: f"({int(m.group(1)):,}{m.group(2)})", result)

        return result

    def _call_api_stream(self, url: str, prompt_text: str) -> str:
        """SSE 스트리밍 방식으로 CLOVA Studio 호출 및 전체 텍스트 수신 (429 Rate Limit 및 5xx 자동 재시도 내장)"""
        headers = {
            "Content-Type": "application/json; charset=utf-8",
            "Authorization": f"Bearer {self.api_key}",
            "Accept": "text/event-stream"
        }
        
        payload = {
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt_text}
            ],
            "temperature": 0.1,  # 사실 기반 일관된 출력을 위해 낮은 온도 설정
            "topP": 0.8,
            "topK": 0,
            "maxTokens": 800,  # 다중 목차(시설투자+R&D 등) 전수 서술을 위해 넉넉한 토큰 확보
            "repeatPenalty": 1.1,  # 자연스러운 한국어 생성을 위해 1.1로 최적화
            "includeAiFilters": True
        }
        
        max_retries = 4
        base_delays = [3.0, 7.0, 15.0, 25.0]  # 단계별 지수 백오프 대기 시간 (초)
        
        for attempt in range(max_retries + 1):
            req_headers = dict(headers)
            req_headers["X-NCP-CLOVASTUDIO-REQUEST-ID"] = str(uuid.uuid4())
            
            try:
                res = requests.post(url, headers=req_headers, json=payload, stream=True, timeout=45)
                
                # 429 Too Many Requests 처리 (TPM / QPM 초과 방어)
                if res.status_code == 429:
                    if attempt < max_retries:
                        # 1. 서버가 명시한 Retry-After 헤더 우선 파싱
                        retry_after = res.headers.get("Retry-After")
                        if retry_after:
                            try:
                                wait_sec = float(retry_after)
                            except ValueError:
                                wait_sec = base_delays[min(attempt, len(base_delays) - 1)]
                        else:
                            wait_sec = base_delays[min(attempt, len(base_delays) - 1)]
                        
                        # 슬라이딩 윈도우 안전 버퍼 0.5초 추가
                        wait_sec = max(wait_sec, 2.0) + 0.5
                        print(f"[CLOVA Studio Rate Limit] 429 감지 (TPM/QPM 한도 초과). {wait_sec:.1f}초 대기 후 자동 재시도 ({attempt + 1}/{max_retries})...")
                        time.sleep(wait_sec)
                        continue
                    else:
                        raise Exception(f"CLOVA API Rate Limit 초과 (429): 최대 재시도({max_retries}회) 실패 - {res.text}")
                
                # 일시적 5xx 서버 에러 처리 (500, 502, 503, 504)
                elif res.status_code in [500, 502, 503, 504]:
                    if attempt < max_retries:
                        wait_sec = base_delays[min(attempt, len(base_delays) - 1)]
                        print(f"[CLOVA Studio Server Error] {res.status_code} 발생. {wait_sec}초 대기 후 자동 재시도 ({attempt + 1}/{max_retries})...")
                        time.sleep(wait_sec)
                        continue
                    else:
                        raise Exception(f"CLOVA API Server Error [{res.status_code}]: {res.text}")
                
                elif res.status_code != 200:
                    raise Exception(f"CLOVA API Error [{res.status_code}]: {res.text}")
                
                # 정상 200 수신 시 스트림 응답 파싱
                full_content = ""
                for line in res.iter_lines():
                    if line:
                        decoded = line.decode("utf-8").strip()
                        if decoded.startswith("data:"):
                            data_str = decoded[5:].strip()
                            try:
                                data_json = json.loads(data_str)
                                if "message" in data_json and "content" in data_json["message"]:
                                    full_content = data_json["message"]["content"]
                                elif "result" in data_json and "message" in data_json["result"]:
                                    full_content = data_json["result"]["message"]["content"]
                            except Exception:
                                pass
                        else:
                            try:
                                data_json = json.loads(decoded)
                                if "result" in data_json and "message" in data_json["result"]:
                                    full_content = data_json["result"]["message"]["content"]
                                elif "message" in data_json and "content" in data_json["message"]:
                                    full_content = data_json["message"]["content"]
                            except Exception:
                                pass
                return full_content

            except (requests.exceptions.Timeout, requests.exceptions.ConnectionError) as net_err:
                if attempt < max_retries:
                    wait_sec = base_delays[min(attempt, len(base_delays) - 1)]
                    print(f"[CLOVA Studio 네트워크 예외] {net_err}. {wait_sec}초 대기 후 자동 재시도 ({attempt + 1}/{max_retries})...")
                    time.sleep(wait_sec)
                    continue
                else:
                    raise net_err

    @staticmethod
    def remove_citation_tags(text: str) -> str:
        """답변 내의 [근거: ...] 태그를 중첩 대괄호([기재정정] 등)까지 안전하게 전수 제거"""
        while "[근거:" in text:
            start = text.find("[근거:")
            depth = 1
            i = start + len("[근거:")
            while i < len(text) and depth > 0:
                if text[i] == '[':
                    depth += 1
                elif text[i] == ']':
                    depth -= 1
                i += 1
            text = (text[:start] + text[i:]).strip()
        return text

    def _extract_all_sources_from_context(self, context: str) -> List[str]:
        """컨텍스트에 존재하는 모든 [근거: ... | 목차: ...] 태그 내부 텍스트 추출 (중첩 대괄호 안전 지원)"""
        sources = []
        pos = 0
        while True:
            start = context.find("[근거:", pos)
            if start == -1:
                break
            content_start = start + len("[근거:")
            depth = 1
            i = content_start
            while i < len(context) and depth > 0:
                if context[i] == '[':
                    depth += 1
                elif context[i] == ']':
                    depth -= 1
                i += 1
            if depth == 0:
                s = context[content_start:i-1].strip()
                if s and s not in sources:
                    sources.append(s)
                pos = i
            else:
                pos = content_start
        return sources

    def generate(self, question: str, retrieved_context: str, sub_queries: Optional[List[str]] = None) -> Dict[str, str]:
        """
        검색된 컨텍스트와 질문을 받아 think_trace와 answer를 생성
        """
        # 코퍼스 외 기업 또는 범위 밖 연도 사전 방어
        if "(검색된" in retrieved_context and ("포함되지 않음" in retrieved_context or "공시 문서 없음" in retrieved_context or "확인되지 않는" in retrieved_context):
            return {
                "think_trace": "1. 질의 대상 기업 및 기준 연도 식별\n2. 제공된 공시 코퍼스 범위 내 해당 연도/기업 공시 부재 확인\n3. 환각 방지 지침에 따라 공시 확인 불가 표준 답변 반환",
                "answer": "제공된 공시 데이터에서 확인할 수 없음 / 공시에서 확인되지 않는 내용입니다."
            }

        user_prompt = f"[검색 컨텍스트]:\n{retrieved_context}\n\n[질문]: {question}"
        if sub_queries and len(sub_queries) > 1:
            sub_q_lines = "\n".join([f"{idx+1}. {sq}" for idx, sq in enumerate(sub_queries)])
            user_prompt += (
                f"\n\n[다중 세부 항목 전수 서술 지침]:\n"
                f"본 질의는 복합·다중 조건 질의로서 아래 세부 항목들에 대해 공시를 분해 탐색했습니다:\n{sub_q_lines}\n"
                f"반드시 검색된 컨텍스트에 포함된 위 각 세부 항목(기업별, 연도별, 목차별 등)의 내용과 수치를 항목별로 명확히 분리하여 빠짐없이 모두 대등하게 서술하십시오. 특정 1개 대상이나 1개 영역만 축소 작성하지 말고 모든 항목을 전수 반영해야 합니다."
            )

        raw_response = ""
        try:
            # 1. 튜닝된 모델(Task ID) 우선 호출
            raw_response = self._call_api_stream(self.api_url, user_prompt)
        except Exception as e:
            print(f"[HCX 튜닝 모델] 호출 실패: {e} -> 베이스 모델(HCX-005) 폴백 시도")
            try:
                raw_response = self._call_api_stream(self.fallback_url, user_prompt)
            except Exception as e2:
                print(f"[HCX 베이스 모델] 호출 실패: {e2}")
                return {
                    "think_trace": f"1. 질의 분석 중 API 통신 장애 감지\n2. 오류 사유: {e2}",
                    "answer": "공시 데이터 조회 중 통신 오류가 발생하여 답변을 생성할 수 없습니다."
                }

        # 2. 응답 JSON 파싱 및 정제
        cleaned = re.sub(r"^```json\s*", "", raw_response.strip(), flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned)
        
        think_trace = ""
        answer = ""
        
        try:
            parsed = json.loads(cleaned)
            think_trace = parsed.get("think_trace", "")
            answer = parsed.get("answer", "")
        except Exception:
            # 정규식 기반 think_trace / answer 블록 지능형 분리
            tt_match = re.search(r'["\']?think_trace["\']?\s*[:=]\s*(?:["\'](.*?)["\']|\[(.*?)\]|\{(.*?)\}|(.*?)(?=["\']?answer["\']?|$))', raw_response, re.DOTALL | re.IGNORECASE)
            ans_match = re.search(r'["\']?answer["\']?\s*[:=]\s*(?:["\'](.*?)["\']|\{(.*?)\}|(.*))', raw_response, re.DOTALL | re.IGNORECASE)
            
            if tt_match and ans_match:
                tt = (tt_match.group(1) or tt_match.group(2) or tt_match.group(3) or tt_match.group(4) or "").strip()
                ans = (ans_match.group(1) or ans_match.group(2) or ans_match.group(3) or "").strip()
                ans = re.sub(r'["\}]+$', '', ans).strip()
                think_trace = tt
                answer = ans
            else:
                answer = raw_response

        # think_trace 및 answer가 배열(list) 형태로 반환된 경우 안전하게 줄바꿈 평문 문자열로 변환
        if isinstance(think_trace, list):
            think_trace = "\n".join(str(item) for item in think_trace)
        elif not isinstance(think_trace, str):
            think_trace = str(think_trace) if think_trace is not None else ""

        if isinstance(answer, list):
            answer = "\n".join(str(item) for item in answer)
        elif not isinstance(answer, str):
            answer = str(answer) if answer is not None else ""

        # 3. think_trace 단계별 번호 매김 보완
        if not think_trace or not re.search(r'1\.\s*', think_trace):
            think_trace = (
                f"1. 질의 분석: 대상 기업 및 질의 항목 파악\n"
                f"2. 공시 탐색: 인출된 공시 문서의 세부 목차 및 데이터 검토\n"
                f"3. 팩트 검증: {think_trace if think_trace else '수치 및 내용 일치 여부 확인'}\n"
                f"4. 결론 도출: 근거 공시명 및 세부 목차를 포함하여 최종 답변 구성"
            )

        # 4. 공시 확인 불가/한계 답변 여부 판별
        is_empty_context = not retrieved_context or retrieved_context.strip().startswith("(검색된")

        # 질문 불완전, 의도 불명, 단답 거절 등 답변 불능 키워드
        incomplete_question_keywords = [
            "완전히 입력되지", "입력되지 않았", "의도를 파악", "파악하기 어렵",
            "답변을 제공하기 힘듭", "제공하기 어렵", "다시 한번 확인", "다시 질문",
            "질문이 불완전", "필요한 정보를 제공", "명확한 질문", "죄송합니다만, 질문"
        ]
        is_incomplete_answer = any(kw in answer for kw in incomplete_question_keywords)

        # 공시 미확인/부존재 서술 키워드 탐색
        unconfirmed_keywords = [
            "확인할 수 없", "확인되지 않", "확인 불가",
            "공시 자료에서 확인되지", "공시에서 확인되지", "알 수 없",
            "공시 문서 없음", "정보가 포함되어 있지 않", "제공되지 않",
            "답변을 제공할 수 없", "존재하지 않", "확인할 수 없는",
            "코퍼스에 존재하지 않"
        ]
        is_unconfirmed_answer = any(kw in answer for kw in unconfirmed_keywords)

        # 답변 본문 내 실질적인 공시 수치/연도 팩트 서술 및 근거 태그 존재 여부
        has_llm_source = "[근거:" in answer
        clean_ans_no_cite = self.remove_citation_tags(answer)
        has_substantive_fact = bool(re.search(r'\d{4}년|\d+조|\d+억|\d+만\s*원|\d{4}\.\d{2}\.\d{2}', clean_ans_no_cite))

        # 순수 답변 불능/미확인 답변 판별:
        # 컨텍스트 부재, 질문 불완전/거절 답변, 또는 실질 팩트 서술 없는 단순 미확인 서술 시 무조건 근거 제거
        is_pure_unconfirmed = is_empty_context or is_incomplete_answer or (is_unconfirmed_answer and not has_substantive_fact)

        if is_pure_unconfirmed:
            # 공시에서 확인되지 않거나 답변이 제대로 되지 않은 경우: 모델이 작성한 근거 태그를 포함하여 전면 제거
            answer = self.remove_citation_tags(answer)
        else:
            # 공시에서 정상 확인되었거나, 특정 공시를 인용하여 부존재를 증명한 답변
            context_sources = self._extract_all_sources_from_context(retrieved_context)
            if context_sources:
                if has_llm_source:
                    # 모델이 이미 근거 태그를 작성한 경우:
                    # 답변 본문에서 실제로 언급/인용한 공시(일자 및 고유 공시명)와 매칭되는 정규 출처만 선별
                    relevant_sources = []
                    for src in context_sources:
                        # 1. 공시 일자 (YYYY.MM.DD) 매칭
                        date_match = re.search(r'\d{4}\.\d{2}\.\d{2}', src)
                        if date_match and date_match.group(0) in answer:
                            relevant_sources.append(src)
                            continue
                        # 2. 공시명 고유 키워드 매칭
                        doc_name = src.split('|')[0].strip()
                        clean_doc = re.sub(r'\[.*?\]|\(.*?\)', '', doc_name).strip()
                        # 사명 외 고유 공시명 키워드 (예: 단일판매, 분기보고서 등)
                        doc_keywords = [w for w in clean_doc.split() if len(w) >= 3 and not any(c in w for c in ["삼성", "하이닉스", "전자", "현대", "한화", "포스코"])]
                        if doc_keywords and any(w in answer for w in doc_keywords):
                            relevant_sources.append(src)

                    target_sources = relevant_sources if relevant_sources else context_sources
                    canonical_tag = f"[근거: {', '.join(target_sources)}]"

                    has_all_canonical = all(src in answer for src in target_sources)
                    if not has_all_canonical:
                        answer_clean = self.remove_citation_tags(answer)
                        answer = f"{answer_clean} {canonical_tag}"
                else:
                    # 정상 팩트 답변인데 근거 태그만 단순 누락된 경우: 컨텍스트 출처 전체 정규 부착
                    canonical_tag = f"[근거: {', '.join(context_sources)}]"
                    answer = f"{answer.rstrip()} {canonical_tag}"

        # 5. 마크다운 볼드(**, __) 및 서식 기호 전수 제거 (평문 정제) - 반드시 화폐 단위 변환보다
        # 먼저 실행한다. 실측 버그: LLM이 규칙 15(마크다운 금지)를 어기고 "**400,000,000,000원**
        # (4,000억 원)"처럼 숫자를 볼드로 감싸면, "**" 두 글자가 숫자와 뒤따르는 괄호 사이에 끼어
        # 아래 화폐 단위 변환 정규식의 "이미 괄호가 붙어있으면 재변환하지 않음" 판별을 피해가서
        # "4,000억 원 (400,000백만원)(4,000억 원)" 같은 중복 괄호가 생겼다. 마크다운을 먼저
        # 지우면 이 문제가 원천적으로 사라진다.
        def clean_md(t: str) -> str:
            if not t: return ""
            t = re.sub(r'\*\*(.*?)\*\*', r'\1', t)
            t = re.sub(r'__(.*?)__', r'\1', t)
            t = t.replace("**", "").replace("__", "")
            return t.strip()

        think_trace = clean_md(think_trace)
        answer = clean_md(answer)

        # 6. 자연스러운 한글 화폐 단위(조, 억, 만 원) 자동 변환 적용
        answer = self.convert_raw_units_to_natural_krw(answer)
        think_trace = self.convert_raw_units_to_natural_krw(think_trace)

        # 6-1. 개인정보(생년월일/전화번호/이메일/주민등록번호) 마스킹 - retrieve() 단계에서
        # 이미 한 번 가리지만, LLM이 그 값을 다른 형태로 재작성했을 가능성에 대비한 2차 안전망.
        answer = mask_pii(answer)
        think_trace = mask_pii(think_trace)

        # 7. 사명 및 약어 표기 정규화 ('JYP Ent' -> 'JYP Ent.', SDC 약어 풀이 환각 자동 교정)
        answer = answer.replace("JYP Ent ", "JYP Ent. ").replace("JYP Ent]", "JYP Ent.]")
        answer = re.sub(r'SDC\s*\([^)]*(?:Display|Component)[^)]*\)', 'SDC(삼성디스플레이)', answer, flags=re.IGNORECASE)

        # 8. 근거 태그 대괄호 짝 닫힘 문법 자동 보정 (예: '[공시 메타데이터]' 누락 보정)
        def fix_bracket_pairing(t: str) -> str:
            if not t: return ""
            open_cnt = t.count("[")
            close_cnt = t.count("]")
            if open_cnt > close_cnt:
                t = t + ("]" * (open_cnt - close_cnt))
            return t

        think_trace = fix_bracket_pairing(think_trace)
        answer = fix_bracket_pairing(answer)

        return {
            "think_trace": think_trace,
            "answer": answer
        }
