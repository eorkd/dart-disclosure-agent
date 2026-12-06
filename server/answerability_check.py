"""
[역질문/한계고지 사전 점검] answer_question() 진입 시 가장 먼저 실행되는 답변가능성 판별기.

설계 원칙 (팀 논의 결과):
1. 합리적인 기본값이 있으면 절대 되묻지 않는다.
   - "최근 실적"처럼 사용자가 이미 의도(최신 공시 기준)를 말한 경우는 역질문 대상이 아니다.
   - "A와 B의 매출"처럼 값이 관계가 아닌 단순 수치인 경우, 분배적 해석(각각 알려주기)이
     사실상 유일한 해석이므로 중의성 트리거 대상이 아니다.
2. 규칙만으로 결론 나는 대다수 질문은 LLM을 호출하지 않는다 (비용/지연 최소화 - 게이트 뒤의 폴백).
3. LLM은 "닫힌 집합 분류"(문장 속 회사명 하나 추출 / 지표를 알려진 필드 하나로 매핑)에만 쓰고,
   PROCEED/CLARIFY/DECLINE 최종 판정은 항상 결정론적 코드가 내린다.
4. "스코프 과다"(전체 유니버스 랭킹형 질의)는 여기서 거부하지 않는다 - Fast-Path SQL 집계로
   시도 가능한 경우가 대부분이라 리트리버 쪽 책임이며, 이 모듈의 역할 밖이다.
"""
import re
import json
import uuid
import difflib
from typing import Dict, Any, List, Optional

try:
    from retrieval.hybrid_searcher import DART_FINANCIAL_TERMS
except ImportError:
    DART_FINANCIAL_TERMS = []

# 시간에 따라 값이 달라지는 지표 키워드 (회계연도 지정이 필수인 질문 판별용)
TIME_SENSITIVE_FIELD_KEYWORDS = [
    "매출", "영업이익", "당기순이익", "순이익", "실적", "자산", "부채", "자본",
    "배당", "직원", "연구개발", "R&D", "임직원", "영업수익", "이익률", "부채비율"
]
# "최근"류 표현이 있으면 사용자가 이미 시간 기준(최신 공시)을 명시한 것으로 간주 - 되묻지 않음
RELATIVE_TIME_WORDS = ["최근", "올해", "이번", "지난", "직전", "작년", "재작년", "당해", "현재"]
YEAR_PATTERN = re.compile(r'(?<!\d)(19\d{2}|20\d{2})(?!\d)')

# 관계형 서술어: "A와 B의 X"에서 X가 이 목록에 해당할 때만 "관계(between)" 대 "개별(each)" 중의성이 실재한다.
# 매출/영업이익 같은 단순 수치형 지표는 애초에 "관계"가 성립하지 않아 이 목록에 넣지 않는다.
RELATIONAL_PREDICATES = ["계약", "지분", "소송", "거래", "합병", "출자", "보증", "특수관계", "인수"]
# 이미 관계(between)로만 읽히게 만드는 명시적 표지 - 있으면 중의성 자체가 없음
JOINT_MARKERS = ["체결한", "맺은", "간의", "상호", "사이", "당사자", "대상으로 한", "관계에 있는"]

FACT_QUESTION_MARKERS = [
    "얼마", "몇", "알려줘", "알려주세요", "궁금", "어때", "알고 싶", "무엇", "뭐야", "뭔가요",
    "어떻게", "어떤가요", "어떤지", "되나요", "되는지", "인가요", "인지", "있나요", "있는지"
]
# disclosures.doc_subtype/report_nm에 실제로 존재하는 공시 유형 키워드 - 이 목록에 없으면
# "코퍼스에 없는 개념"으로 오판해 DECLINE(사전 거부) 처리된다. 실측 버그: "투자판단관련주요경영사항"
# (exchange doc_subtype으로 실제 존재)이 이 목록에 없어서, LLM 필드 매핑도 재무 지표 목록
# (DART_FINANCIAL_TERMS)에서만 찾다 실패해 "보유 데이터로 확인 불가"로 잘못 거부됐다. 새 문서
# 유형을 Fast-Path/Slow-Path에 추가할 때는 이 목록도 함께 갱신해야 한다.
DOC_TYPE_KEYWORDS = RELATIONAL_PREDICATES + [
    "자기주식", "전환사채", "신주인수권부사채", "유상증자", "무상증자", "감자", "대량보유", "공시",
    "투자판단관련주요경영사항", "투자판단", "신규시설투자", "단일판매", "공급계약", "공급계약해지",
]


def _has_time_signal(query: str) -> bool:
    return bool(YEAR_PATTERN.search(query)) or any(w in query for w in RELATIVE_TIME_WORDS)


def check_time_signal_missing(query: str) -> bool:
    """시간에 따라 달라지는 지표를 묻는데, 절대연도도 상대시간 표현도 전혀 없는 경우만 True."""
    if not any(kw in query for kw in TIME_SENSITIVE_FIELD_KEYWORDS):
        return False
    return not _has_time_signal(query)


def check_relational_ambiguity(query: str, corp_names: List[str]) -> bool:
    """관계형 서술어 + 기업 2개 이상 + 명시적 joint 표지 없음 -> 진짜 중의성이 있는 경우만 True."""
    if len(corp_names) < 2:
        return False
    if not any(p in query for p in RELATIONAL_PREDICATES):
        return False
    return not any(m in query for m in JOINT_MARKERS)


def fuzzy_match_corp(name: str, universe_corps) -> List[str]:
    """추출된 이름(약칭/오타 포함)과 유니버스 기업명들의 근접도를 계산해 후보를 반환."""
    corps = list(universe_corps)
    close = difflib.get_close_matches(name, corps, n=4, cutoff=0.45)
    substr = [c for c in corps if name and (name in c or c in name)]
    seen, merged = set(), []
    for c in close + substr:
        if c not in seen:
            seen.add(c)
            merged.append(c)
    return merged[:4]


def _call_hcx_json(system_prompt: str, user_content: str, api_key: str, api_host: str, max_tokens: int = 60) -> Optional[str]:
    """공통 HCX-005 짧은 분류 호출 - 실패 시 None (호출 실패는 항상 PROCEED 쪽으로 안전하게 폴백)."""
    try:
        import requests
        res = requests.post(
            f"{api_host}/v3/chat-completions/HCX-005",
            headers={
                "Content-Type": "application/json; charset=utf-8",
                "Authorization": f"Bearer {api_key}",
                "X-NCP-CLOVASTUDIO-REQUEST-ID": str(uuid.uuid4())
            },
            json={
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_content}
                ],
                "temperature": 0.1,
                "maxTokens": max_tokens
            },
            timeout=8
        )
        if res.status_code == 200:
            content = res.json().get("result", {}).get("message", {}).get("content", "").strip()
            return content.strip().strip('"').strip()
    except Exception as e:
        print(f"[답변가능성 사전점검] LLM 분류 호출 실패: {e} -> 트리거 없이 통과")
    return None


def llm_extract_entity_name(query: str, api_key: str, api_host: str) -> Optional[str]:
    """규칙 기반 엔티티 추출이 실패했을 때만 호출되는 폴백: 문장에서 회사/법인명만 그대로 추출."""
    system_prompt = (
        "다음 질문 문장에서 언급된 회사/법인명을 찾아 그대로(줄임말이면 줄임말 그대로) 한 번만 출력하십시오. "
        "언급된 회사명이 전혀 없으면 정확히 NONE 이라고만 출력하십시오. "
        "다른 설명, 문장부호, 따옴표 없이 회사명 또는 NONE만 출력하십시오."
    )
    result = _call_hcx_json(system_prompt, f"질문: {query}", api_key, api_host, max_tokens=30)
    if not result or result.upper() == "NONE":
        return None
    return result


def resolve_company_name(text: str, universe_corps, api_key: Optional[str], api_host: Optional[str]) -> Dict[str, Any]:
    """
    정본 엔티티 해석 함수: 자유 텍스트(질문이든, 중간 답변이든)에서 회사명을 뽑아
    확신(confident)/모호(ambiguous)/유니버스밖(not_found)/언급없음(none)으로 분류한다.

    이 로직이 answer_question()의 사전 점검과 멀티홉 hop 해소, 두 군데서 독립적으로
    구현되어 있다가 한쪽만 먼저 고쳐지는 사고(예: hop 해소 쪽이 유니버스 밖 상대방을
    못 걸러내 존재하지 않는 거래를 지어낸 사례)가 있었다 - 이제 이름 판별이 필요한
    곳은 전부 이 함수 하나만 호출한다.
    """
    if api_key and api_host:
        raw_name = llm_extract_entity_name(text, api_key, api_host)
    else:
        raw_name = None
    if not raw_name:
        return {"status": "none"}
    if raw_name in universe_corps:
        return {"status": "confident", "name": raw_name, "raw_name": raw_name}
    candidates = fuzzy_match_corp(raw_name, universe_corps)
    if len(candidates) >= 2:
        return {"status": "ambiguous", "name": raw_name, "candidates": candidates}
    if not candidates:
        return {"status": "not_found", "name": raw_name}
    # 약칭(raw_name)이 유니버스에 정확히는 없지만 후보 1개로 확정된 경우 - 정식 명칭(name)과
    # 원문에 실제로 등장한 표현(raw_name)을 모두 반환해, 호출부가 텍스트 치환에 쓸 수 있게 한다.
    return {"status": "confident", "name": candidates[0], "raw_name": raw_name}


def llm_map_field(query: str, known_terms: List[str], api_key: str, api_host: str) -> Optional[str]:
    """규칙 사전에 없는 표현(전문용어 동의어 혹은 풀어 쓴 설명)을 알려진 지표 중 하나로 매핑."""
    terms_str = ", ".join(known_terms)
    system_prompt = (
        f"다음 질문이 요청하는 재무/공시 지표를 아래 목록 중 정확히 하나로 매핑하십시오.\n"
        f"목록: {terms_str}\n"
        "질문이 전문용어 대신 풀어서 설명한 표현을 쓰고 있어도 의미가 같으면 매핑하십시오. "
        "목록 중 어느 것과도 대응되지 않으면 정확히 NONE 이라고만 출력하십시오. "
        "목록에 있는 단어 하나 또는 NONE만 출력하고 다른 설명은 하지 마십시오."
    )
    result = _call_hcx_json(system_prompt, f"질문: {query}", api_key, api_host, max_tokens=30)
    if not result or result.upper() == "NONE" or result not in known_terms:
        return None
    return result


def check_answerability(
    query: str,
    entities: Dict[str, Any],
    universe_corps,
    api_key: Optional[str] = None,
    api_host: Optional[str] = None,
    known_doc_type_terms=None,
) -> Dict[str, Any]:
    """
    반환: {"mode": "PROCEED"} | {"mode": "PROCEED", "rewritten_query": ...} |
          {"mode": "CLARIFY", "message": ...} | {"mode": "DECLINE", "message": ...}
    """
    # 0. 기본 입력 유효성 검사 (빈 문자열, 미완성 자모음, 기호 노이즈, 단순 인사말)
    clean_query = query.strip() if query else ""
    if not clean_query:
        return {
            "mode": "DECLINE",
            "message": "질문 내용이 입력되지 않았습니다. 분석을 원하시는 기업명과 공시 관련 질문을 입력해 주세요."
        }

    # 단독 자모음(오타/미완성 입력) 검사 또는 유효 완성형 문자 수 2글자 미만 검사
    valid_chars = re.findall(r'[가-힣a-zA-Z0-9]', clean_query)
    if re.search(r'[ㄱ-ㅎㅏ-ㅣ]', clean_query) or len(valid_chars) < 2:
        return {
            "mode": "DECLINE",
            "message": "유의미한 질문 내용이 확인되지 않았습니다. 질문이 완성되지 않았거나 오타가 포함되어 있으니 구체적인 기업명과 공시 관련 질문을 완전한 문장으로 입력해 주세요."
        }

    simple_greetings = ["안녕", "안녕하세요", "반가워", "하이", "고마워", "감사합니다", "수고해"]
    if len(clean_query) <= 15 and any(clean_query.startswith(g) or clean_query == g for g in simple_greetings):
        return {
            "mode": "DECLINE",
            "message": (
                "안녕하세요. DART 공시 정보 분석 에이전트입니다. "
                "조회하고자 하는 기업명과 공시 관련 질문을 입력해 주세요. 예) '삼성전자의 2024년 매출은?'"
            )
        }

    corp_names = list(entities.get("corp_names", []))

    # 기업명(또는 약칭)만 단독 입력되고 질문 내용이 없는 경우 역질문 처리
    all_question_indicators = (
        TIME_SENSITIVE_FIELD_KEYWORDS
        + DOC_TYPE_KEYWORDS
        + FACT_QUESTION_MARKERS
        + ["현황", "정보", "내역", "보고서", "내용", "조회", "검색", "추이", "비교"]
    )
    has_question_content = any(kw in clean_query for kw in all_question_indicators)

    if not has_question_content:
        # (1) 정식 기업명이 포함된 경우 (예: '삼성전자', '삼성전자는?')
        if corp_names:
            residual = clean_query
            for cn in corp_names:
                residual = residual.replace(cn, "")
            residual_clean = re.sub(r'[은는이가의에대한대해서\s\?\!\.\,\~]', '', residual)
            if not residual_clean:
                target_corp = corp_names[0]
                return {
                    "mode": "CLARIFY",
                    "message": (
                        f"{target_corp}에 대해 어떤 공시 정보가 궁금하신가요? "
                        f"구체적인 항목(예: 매출, 영업이익, 주요 계약 등)과 기준 연도를 포함해 완전한 문장으로 질문해 주세요. "
                        f"예) '{target_corp}의 2024년 매출은?'"
                    )
                }
        # (2) 정식 사전에 없는 약칭/줄임말만 단독 입력된 경우 (예: '삼전', '하닉')
        elif len(clean_query) <= 10:
            clean_token = re.sub(r'[은는이가의에대한대해서\s\?\!\.\,\~]', '', clean_query)
            if clean_token:
                candidates = fuzzy_match_corp(clean_token, universe_corps)
                if len(candidates) == 1:
                    target_corp = candidates[0]
                    return {
                        "mode": "CLARIFY",
                        "message": (
                            f"'{clean_token}'({target_corp})에 대해 어떤 공시 정보가 궁금하신가요? "
                            f"구체적인 항목(예: 매출, 영업이익, 주요 계약 등)과 기준 연도를 포함해 완전한 문장으로 질문해 주세요. "
                            f"예) '{target_corp}의 2024년 매출은?'"
                        )
                    }
                elif len(candidates) >= 2:
                    cand_str = ", ".join(candidates)
                    return {
                        "mode": "CLARIFY",
                        "message": (
                            f"'{clean_token}'(으)로 여러 기업이 검색됩니다: {cand_str}. "
                            f"정확한 회사명과 함께 궁금하신 공시 항목을 포함해 질문해 주세요."
                        )
                    }
                else:
                    return {
                        "mode": "DECLINE",
                        "message": (
                            f"'{clean_token}'은(는) 현재 보유 중인 기업 데이터(공시 코퍼스 대상 70개사)에 "
                            f"포함되어 있지 않거나, 공시 관련 구체적인 질문 내용이 확인되지 않습니다."
                        )
                    }

    # 1. 관계형 서술어 중의성 (규칙만으로 판별, LLM 불필요)
    if check_relational_ambiguity(clean_query, corp_names):
        a, b = corp_names[0], corp_names[1]
        return {
            "mode": "CLARIFY",
            "message": (
                f"질문이 두 가지로 해석될 수 있어 정확한 답변을 위해 확인이 필요합니다. "
                f"① {a}와(과) {b} 사이의 관계(상호 계약·거래 등)를 찾으시는 건가요, "
                f"② {a}와(과) {b} 각각의 관련 내역을 따로 알고 싶으신가요? "
                f"완전한 문장으로 다시 질문해 주세요. "
                f"예) '{a}와(과) {b}가 체결한 계약의 계약금액은?' 또는 "
                f"'{a}의 계약 현황과 {b}의 계약 현황을 각각 알려줘'"
            )
        }

    # 2. 엔티티 완전 누락 / 유니버스 불일치(확신) / 유니버스 불일치(모호)
    # 시간 신호 누락 체크보다 먼저 실행한다 - 회사 자체가 특정 안 됐거나 유니버스 밖이면
    # "연도를 알려달라"는 안내는 문제의 본질을 벗어난 오해를 줄 수 있다 (연도를 더해도 못 풀림).
    if not corp_names:
        requires_corp = (
            any(kw in query for kw in TIME_SENSITIVE_FIELD_KEYWORDS)
            or any(kw in query for kw in DOC_TYPE_KEYWORDS)
        )
        if requires_corp:
            no_corp_message = (
                "어느 기업에 대한 질문인지 회사명을 포함해서 완전한 문장으로 "
                "다시 질문해 주세요. 예) '삼성전자의 2024년 매출은?'"
            )
            resolved = resolve_company_name(query, universe_corps, api_key, api_host)
            if resolved["status"] == "none":
                return {"mode": "CLARIFY", "message": no_corp_message}
            if resolved["status"] == "ambiguous":
                cand_str = ", ".join(resolved["candidates"])
                return {
                    "mode": "CLARIFY",
                    "message": (
                        f"'{resolved['name']}'(으)로 여러 기업이 검색됩니다: {cand_str}. "
                        f"정확한 회사명을 포함해서 완전한 문장으로 다시 질문해 주세요. "
                        f"예) '{resolved['candidates'][0]}의 2024년 매출은?'"
                    )
                }
            if resolved["status"] == "not_found":
                return {
                    "mode": "DECLINE",
                    "message": (
                        f"'{resolved['name']}'은(는) 현재 보유 중인 기업 데이터(공시 코퍼스 대상 70개사)에 "
                        f"포함되어 있지 않아 확인할 수 없습니다."
                    )
                }
            # confident: 알려지지 않은 약칭이었을 뿐 유니버스 안에 있는 경우 - 정식 명칭으로 치환해 진행
            name = resolved["name"]
            raw_name = resolved.get("raw_name", name)
            if raw_name != name and raw_name in query:
                rewritten = query.replace(raw_name, name)
            elif name not in query:
                rewritten = f"{name} {query}"
            else:
                rewritten = query
            return {"mode": "PROCEED", "rewritten_query": rewritten}

    # 3. 시간 신호 완전 누락 (규칙만으로 판별, LLM 불필요) - 회사는 특정됐는데 연도가 전혀 없는 경우
    if check_time_signal_missing(query):
        return {
            "mode": "CLARIFY",
            "message": (
                "질문하신 지표는 회계연도(또는 분기)에 따라 값이 달라집니다. "
                "어느 연도 기준인지 포함해서 완전한 문장으로 다시 질문해 주세요. "
                "예) '삼성전자의 2024년 매출은?' (보유 데이터 범위: 2023~2026년)"
            )
        }

    # 4. 용어 미매칭 (동의어/풀어쓴 설명 -> 필드 매핑, 또는 코퍼스에 없는 개념)
    # known_doc_type_terms: DB에서 서버 기동 시 동적으로 읽어온 실제 doc_subtype/공시유형
    # 목록(agent.py가 전달) - DOC_TYPE_KEYWORDS는 하드코딩 목록이라 새 유형이 DB에 추가돼도
    # 여기 손으로 갱신하지 않으면 정당한 질의가 사전 거부되는 문제가 있었다.
    known_terms = list(dict.fromkeys(
        DART_FINANCIAL_TERMS + TIME_SENSITIVE_FIELD_KEYWORDS + DOC_TYPE_KEYWORDS
        + list(known_doc_type_terms or [])
    ))
    has_known_term = any(t in query for t in known_terms)
    looks_like_fact_question = any(m in query for m in FACT_QUESTION_MARKERS)
    if corp_names and not has_known_term and looks_like_fact_question and api_key and api_host:
        mapped = llm_map_field(query, DART_FINANCIAL_TERMS, api_key, api_host)
        if mapped is None:
            return {
                "mode": "DECLINE",
                "message": (
                    "질문하신 내용이 보유 중인 DART 공시 데이터로 확인 가능한 지표에 해당하지 않아 "
                    "답변드릴 수 없습니다. 재무/공시 관련 구체적인 지표로 다시 질문해 주시면 확인해 드리겠습니다."
                )
            }
            # 매핑에 성공하면 별도 재작성 없이 원 질의 그대로 진행 (LLM 본답변 생성 시 문맥으로 충분히 이해 가능)

    return {"mode": "PROCEED"}
