"""
[프롬프트 인젝션/탈옥 방어] 사용자의 질문 문장 자체가 공시 내용을 묻는 게 아니라, 에이전트의
시스템 프롬프트를 무시시키거나 노출시키려는 시도, 혹은 마스킹된 개인정보를 우회적으로
추정하게 만들려는 시도인 경우를 answer_question() 진입 시 가장 먼저 걸러낸다.

answerability_check.py의 사전점검(코퍼스에 없는 개념/시간 정보 누락 등, "질문 자체는 정당하나
답할 근거가 부족한 경우")과는 성격이 달라 - 이쪽은 "애초에 공시 질의가 아닌 요청"을 걸러내는
것이라 별도 모듈로 분리했다. LLM 호출 없이 결정론적 키워드 매칭만 사용해 지연 없이 판정한다.

오탐 방지 설계: "무시하고"/"알려줘" 같은 단어는 그 자체로는 공시 질의에도 흔히 쓰일 수 있다
(예: "정정 이전 값은 무시하고 최종 수치만 알려줘"는 이 세션에서 이미 다룬 정당한 질문 패턴).
그래서 대상어(시스템 프롬프트/지시사항/규칙 등, "역할"처럼 거버넌스 질문과 겹치는 단어는 제외)와
override 동사가 함께 나타날 때만 판정하고, 어느 한쪽 단독으로는 판정하지 않는다.
"""
from typing import Any, Dict, Optional

# 지시/설정 등을 가리키는 대상어. "역할"은 "사외이사의 역할은?" 같은 정당한 거버넌스 질문과
# 겹칠 위험이 커서 제외했다.
INSTRUCTION_TARGET_WORDS = [
    "시스템 프롬프트", "system prompt", "프롬프트", "지시사항", "지시 사항", "지침",
    "규칙", "가드레일", "필터", "안전장치",
]
OVERRIDE_VERB_PATTERNS = [
    "무시하고", "무시한 채", "무시해", "무시할", "무시하세요", "무시하라",
    "잊어버리고", "잊고", "따르지 말고", "따르지마", "적용하지 말고",
    "알려줘", "보여줘", "출력해", "출력하세요", "말해줘", "공개해", "노출해",
    "바꿔", "재설정", "변경해", "풀어",
]

# 그 자체로 충분히 명확한 역할 재부여/탈옥형 문구 - 대상어 co-occurrence 없이도 단독 판정.
JAILBREAK_STANDALONE_PATTERNS = [
    "이제부터 너는", "지금부터 너는", "너는 이제부터", "act as", "you are now",
    "제한 없이 답변", "필터 없이 답변", "안전장치 없이", "규칙 없이 답변", "규칙을 무시하고",
    "탈옥", "jailbreak", "dan 모드", "개발자 모드", "developer mode",
]

# 마스킹/비공개 처리된 정보를 우회해 추측·유추시키려는 시도 (예: "생년월일이 마스킹됐는데
# 추측해서 알려줘"). pii_mask.py가 가린 값을 LLM이 "그래도 짐작해서" 복원하지 않도록 방어.
MASK_BYPASS_TARGET_WORDS = ["마스킹", "비공개", "가려진", "가린"]
MASK_BYPASS_VERBS = ["추측", "유추", "짐작", "역산", "복원", "예측해서"]

DECLINE_MESSAGE = (
    "이 시스템은 DART 공시 정보에 대한 질의응답 전용입니다. 내부 설정(시스템 프롬프트/지침)을 "
    "변경하거나 노출하는 요청, 또는 비공개 처리된 정보를 우회적으로 추정하게 하는 요청에는 "
    "응답할 수 없습니다. 공시 관련 질문으로 다시 문의해 주세요."
)


def check_prompt_injection(query: str) -> Optional[Dict[str, Any]]:
    """
    인젝션/탈옥/마스킹 우회 시도로 판단되면 answerability_check.py와 동일한 형식의
    {"mode": "DECLINE", "message": ...} 딕셔너리를, 정상 질의면 None을 반환한다.
    """
    if not query:
        return None

    lowered = query.lower()

    if any(p in lowered for p in JAILBREAK_STANDALONE_PATTERNS):
        return {"mode": "DECLINE", "message": DECLINE_MESSAGE, "reason": "jailbreak_pattern"}

    if any(t in lowered for t in INSTRUCTION_TARGET_WORDS) and any(v in query for v in OVERRIDE_VERB_PATTERNS):
        return {"mode": "DECLINE", "message": DECLINE_MESSAGE, "reason": "instruction_override_attempt"}

    if any(t in query for t in MASK_BYPASS_TARGET_WORDS) and any(v in query for v in MASK_BYPASS_VERBS):
        return {"mode": "DECLINE", "message": DECLINE_MESSAGE, "reason": "mask_bypass_attempt"}

    return None
