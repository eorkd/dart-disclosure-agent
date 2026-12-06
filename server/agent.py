"""
통합 공시 AI Agent 메인 클래스 (agent.py) - Baseline Agent
- DualEngineRetriever (Fast-Path SQL + Slow-Path Hybrid RAG)
- HCXGenerator (Tuned HyperCLOVA X)
- 대회 평가 API 규격 완전 준수 (question_id, question, retrieved_context, think_trace, answer)
"""

import os
import sys
import re
import json
from typing import Dict, Any, Optional

current_dir = os.path.dirname(os.path.abspath(__file__))
default_base_dir = current_dir

if current_dir not in sys.path:
    sys.path.insert(0, current_dir)
if default_base_dir not in sys.path:
    sys.path.insert(0, default_base_dir)

from retrieval.dual_engine_retriever import (
    DualEngineRetriever, CONTRACT_LABELS, TREASURY_LABELS, HOLDING_SUMMARY_LABELS, CAPITAL_RAISING_LABELS
)
try:
    from agent.hcx_generator import HCXGenerator, API_BASE_HOST
except ModuleNotFoundError:
    from hcx_generator import HCXGenerator, API_BASE_HOST
from answerability_check import check_answerability, resolve_company_name
from prompt_injection_check import check_prompt_injection

# T6: 멀티홉 관계절 레지스트리 - "[앵커기업]과 [관계]인 회사의 [지표]"처럼 질문의 실제 주어가
# 이름이 아니라 다른 기업과의 관계로 간접 지시되는 경우를 감지한다.
# 대상이 항상 "다른 회사"인 관계만 여기 담는다 (계약상대방, 자회사, 협력사 등 - subq1의 답을
# extract_entities/resolve_company_name으로 검증해 hop2로 넘기는 방식이 성립하는 경우).
# 최대주주/특별관계자처럼 대상이 사람일 수 있는 관계는 이 방식이 안 맞는다 - 사람 이름으로는
# 우리 Fast-Path가 company_name 기준이라 재조회가 안 되고, 별도의 이름 기반 조회 기능이
# 필요하다 (holding_relatives 등 - 아직 미구현, 필요성이 확인되면 별도로 추가).
# 새 회사-타깃 관계가 발견되면 이 리스트에 딕셔너리 하나만 추가하면 되고, 실행 로직
# (_try_resolve_relational_hop)은 그대로 재사용된다.
COMPANY_HOP_RELATIONS = [
    {
        "pattern": re.compile(
            r'(.+?)(?:와|과)\s*(?:최근\s*)?(?:공급)?계약(?:을|를)?\s*(?:체결한|맺은|한)\s*(?:회사|기업|업체)'
        ),
        "subquery_template": "{anchor}이 최근 체결한 공급계약의 계약상대방은 누구인가?",
        "relation_desc": "계약 상대방",
        "answer_desc": "공급계약을 체결한 회사",
    },
]
RELATIONAL_HOP_UNRESOLVED_KEYWORDS = [
    "확인할 수 없", "확인되지 않", "영업비밀", "비공개", "유보", "특정되지"
]

# 생성된 답변이 "확인 불가"를 자체적으로 이미 표현하고 있는지 판별하는 공용 키워드 목록.
# 여러 하드필터(2-3 항목 정정, 3 미확인답변 마스킹)가 동일 기준을 써야 서로 어긋나지 않는다.
UNCONFIRMED_KEYWORDS = [
    "확인할 수 없", "확인되지 않", "확인 불가",
    "공시 자료에서 확인되지", "공시에서 확인되지", "알 수 없",
    "공시 문서 없음", "정보가 포함되어 있지 않", "제공되지 않",
    "답변을 제공할 수 없", "존재하지 않", "확인할 수 없는",
    "완전히 입력되지", "입력되지 않았", "의도를 파악", "파악하기 어렵",
    "답변을 제공하기 힘듭", "제공하기 어렵", "질문이 불완전", "죄송합니다만, 질문"
]

# render_row()용 라벨 사전들을 재사용해 "질문이 요구한 항목 용어" 목록을 만든다 - Fast-Path
# 핸들러가 화면에 표시하는 라벨과 완전히 같은 어휘를 쓰기 때문에, 별도 동의어 사전을 새로
# 만들지 않고도 "이 용어가 최종 컨텍스트에 실제로 있는지"를 바로 검사할 수 있다.
ALL_FIELD_TERMS = sorted({
    label.replace("{action}", "").strip()
    for label_map in (CONTRACT_LABELS, TREASURY_LABELS, HOLDING_SUMMARY_LABELS, CAPITAL_RAISING_LABELS)
    for label in label_map.values()
    if label.replace("{action}", "").strip()
}, key=len, reverse=True)

class DisclosureAgent:
    """
    미래에셋 AI Festival - DART 공시 분석 AI Agent (Baseline)
    """
    def __init__(self, base_dir: str = None, task_id: str = "n2bl21l7"):
        print("=" * 65)
        print("[DART Disclosure Agent] 시스템 초기화 시작...")
        self.base_dir = base_dir or default_base_dir
        
        # 1. Dual-Engine Retriever 초기화
        self.retriever = DualEngineRetriever(base_dir=self.base_dir)
        
        # 2. HyperCLOVA X Generator 초기화
        self.generator = HCXGenerator(task_id=task_id)
        
        print("[DART Disclosure Agent] 모든 엔진 탑재 및 준비 완료.")
        print("=" * 65)

    def _try_resolve_relational_hop(self, question_id: str, question: str) -> Optional[Dict[str, str]]:
        """
        [T6: 멀티홉] "[앵커기업]과 계약한 회사의 [지표]"처럼 질문이 지시하는 실제 대상이
        이름이 아니라 다른 기업과의 관계로만 표현된 경우를 2단계로 풀어낸다.
        1) 앵커기업의 계약 상대방을 정상적인 단일 질의로 먼저 물어(subquery1, 기존 파이프라인
           그대로 재사용 - Fast-Path/Slow-Path 어느 쪽이든 상관없이 "답변"을 받는다)
        2) 상대방이 실제로 특정되면, 원 질문에서 관계절을 그 회사명으로 치환한 subquery2를
           다시 기존 파이프라인에 태운다.
        상대방이 공시에 비공개 처리되어 있으면(실제로 이 코퍼스에서 흔함) 앵커기업 자신의
        데이터로 잘못 답하지 않고 명시적으로 "확인 불가"를 반환한다.
        """
        matched_relation, m = None, None
        for relation in COMPANY_HOP_RELATIONS:
            m = relation["pattern"].search(question)
            if m:
                matched_relation = relation
                break
        if not matched_relation:
            return None
        relation_desc = matched_relation["relation_desc"]

        anchor_phrase = m.group(1).strip()
        anchor_entities = self.retriever.extract_entities(anchor_phrase)
        anchor_corp = anchor_entities.get("corp_name")
        if not anchor_corp:
            return None  # 앵커 기업을 못 찾으면 일반 경로로 폴백

        subq1 = matched_relation["subquery_template"].format(anchor=anchor_corp)
        sub1_res = self.answer_question(f"{question_id}-hop1", subq1)
        sub1_answer = sub1_res.get("answer", "")

        if any(kw in sub1_answer for kw in RELATIONAL_HOP_UNRESOLVED_KEYWORDS):
            return {
                "question_id": question_id,
                "question": question,
                "retrieved_context": sub1_res.get("retrieved_context", ""),
                "think_trace": (
                    f"1. 질의에서 '{anchor_corp}와 {relation_desc} 관계에 있는 회사'라는 간접 지시 대상 감지\n"
                    f"2. {anchor_corp}의 {relation_desc}을(를) 1차 조회\n"
                    f"3. {relation_desc}이(가) 공시에서 비공개(영업비밀 보호 등)로 확인되어 대상 기업을 특정할 수 없음\n"
                    f"4. 앵커기업 자신의 데이터로 대체 답변하지 않고 확인 불가로 최종 판단"
                ),
                "answer": f"{anchor_corp}의 {relation_desc}이(가) 공시에서 비공개 처리되어 있어 질문하신 회사를 특정할 수 없습니다. 따라서 해당 회사에 대한 수치를 확인할 수 없습니다."
            }

        resolved_entities = self.retriever.extract_entities(sub1_answer)
        resolved_candidates = [c for c in resolved_entities.get("corp_names", []) if c != anchor_corp]

        if not resolved_candidates:
            # extract_entities는 우리 70개 유니버스에 등록된 이름만 인식한다 - 상대방이 유니버스
            # 밖 기업(예: 한국수력원자력 같은 공공기관)이면 여기서 아무것도 못 찾고, 앵커기업
            # 자신의 이름만 인용구([근거: 우리기술...])에서 걸려 나온다. 이 경우 그냥 None을
            # 반환해 원 질문을 앵커기업 단독 질의처럼 재처리하면, 정작 상대방에 대한 근거는 없이
            # LLM이 자유롭게 답을 지어내는 사고가 실측으로 확인됐다(예: 존재하지 않는 자기주식
            # 취득 내역 날조). 답변가능성 사전 점검과 동일한 정본 엔티티 해석 함수를 그대로
            # 재사용해, 이름 판별 로직이 두 곳에서 따로 구현되어 한쪽만 고쳐지는 사고를 막는다.
            resolved = resolve_company_name(sub1_answer, self.retriever.universe_corps,
                                             self.generator.api_key, API_BASE_HOST)
            if resolved["status"] == "none" or resolved.get("name") == anchor_corp:
                return None  # 상대방 이름 자체를 못 뽑으면 일반 경로로 폴백

            if resolved["status"] == "confident":
                resolved_candidates = [resolved["name"]]
            else:
                # 유니버스 밖 기업이거나(가장 흔한 경우) 이름이 모호함 - 어느 쪽이든 다음 hop을
                # 시도하지 않고, 매 hop마다 동일하게 적용되어야 할 한계 고지를 여기서 명시한다.
                free_text_name = resolved["name"]
                # hop1 답변에 이미 붙어있는 근거 태그를 그대로 이어받는다 - 상대방을 어떻게
                # 확인했는지 출처 없이 이름만 던지면 안 된다는 지적을 반영 (질문 표현("공급계약을
                # 체결한 회사")도 그대로 되살려써서 관계 설명(relation_desc)보다 자연스럽게 읽히게 함).
                answer_desc = matched_relation.get("answer_desc", relation_desc)
                cite_match = re.search(r'\[근거:[^\]]*\]', sub1_res.get("answer", "")) or \
                    re.search(r'\[근거:[^\]]*\]', sub1_res.get("retrieved_context", ""))
                citation = f" {cite_match.group(0)}" if cite_match else ""
                return {
                    "question_id": question_id,
                    "question": question,
                    "retrieved_context": sub1_res.get("retrieved_context", ""),
                    "think_trace": (
                        f"1. 질의에서 '{anchor_corp}와 {relation_desc} 관계에 있는 회사'라는 간접 지시 대상 감지\n"
                        f"2. {anchor_corp}의 {relation_desc} 조회 -> '{free_text_name}' 확인\n"
                        f"3. '{free_text_name}'이(가) 보유 데이터 대상 기업(공시 코퍼스 70개사)에 "
                        f"포함되어 있지 않아(또는 여러 후보로 모호해) 후속 조회 불가\n"
                        f"4. 근거 없는 추정 답변 대신 확인 불가로 최종 판단"
                    ),
                    "answer": (
                        f"{anchor_corp}와(과) {answer_desc}는 '{free_text_name}'(으)로 확인되나, "
                        f"해당 기업은 현재 보유 중인 공시 데이터 대상(70개사)에 포함되어 있지 않아 "
                        f"관련 세부 내역을 확인할 수 없습니다.{citation}"
                    )
                }

        resolved_corp = resolved_candidates[0]
        rewritten_question = matched_relation["pattern"].sub(resolved_corp, question, count=1)
        if rewritten_question == question:
            return None

        sub2_res = self.answer_question(f"{question_id}-hop2", rewritten_question)
        sub2_res["question_id"] = question_id
        sub2_res["question"] = question
        sub2_res["think_trace"] = (
            f"1. 질의에서 '{anchor_corp}와 {relation_desc} 관계에 있는 회사'라는 간접 지시 대상 감지\n"
            f"2. {anchor_corp}의 {relation_desc} 조회 -> {resolved_corp} 확인\n"
            f"3. {resolved_corp} 기준으로 원 질문의 나머지 조건 재조회\n"
            + re.sub(r"^1\.\s*", "4. ", sub2_res.get("think_trace", ""))
        )
        return sub2_res

    def answer_question(self, question_id: str, question: str) -> Dict[str, str]:
        """
        단일 질의 엔드투엔드 처리 파이프라인
        [질문 수신] -> [Dual-Engine 검색] -> [HyperCLOVA X 추론] -> [대회 규격 JSON 반환]
        """
        # -1. 프롬프트 인젝션/탈옥/마스킹 우회 방어: 공시 내용을 묻는 게 아니라 에이전트의
        # 내부 설정을 무시·노출시키려는 시도인지 가장 먼저 확인한다. LLM을 아예 호출하지 않고
        # 결정론적 규칙만으로 판정하므로, 이 요청이 실제로 시스템 프롬프트에 도달하는 일 자체가
        # 없다 (검색/생성 파이프라인 진입 전 완전 차단).
        injection_gate = check_prompt_injection(question)
        if injection_gate:
            return {
                "question_id": question_id,
                "question": question,
                "retrieved_context": "(안전 사전 점검 단계에서 검색 없이 즉시 응답)",
                "think_trace": (
                    "1. 질의 사전 점검: 정상 검색 진행 전 프롬프트 인젝션/설정 노출·변경 시도 여부 확인\n"
                    "2. 공시 질의가 아닌 내부 설정 조작/노출 시도로 판단 -> 요청 거절"
                ),
                "answer": injection_gate["message"]
            }

        # T6: 멀티홉 관계절 질의는 일반 경로 대신 2단계 해소를 시도
        hop_result = self._try_resolve_relational_hop(question_id, question)
        if hop_result:
            return hop_result

        # 0. 답변가능성 사전 점검: 합리적 기본값으로 해석 가능한 경우는 항상 통과시키고,
        # 정말로 필요한 정보가 없거나(엔티티/시간 완전 누락, 관계형 서술어 중의성) 코퍼스에
        # 아예 없는 개념을 물을 때만 역질문/한계고지로 조기 반환한다 (단일 배치 응답이므로
        # 대화 상태 저장 없이 이번 응답 자체가 완결된 안내문이 되도록 구성).
        pre_entities = self.retriever.extract_entities(question)
        gate = check_answerability(
            question, pre_entities, self.retriever.universe_corps,
            api_key=self.generator.api_key, api_host=API_BASE_HOST,
            known_doc_type_terms=self.retriever.known_doc_type_terms
        )
        if gate["mode"] in ("CLARIFY", "DECLINE"):
            trace_label = "필요한 정보 확인을 위한 역질문" if gate["mode"] == "CLARIFY" else "보유 데이터 범위 밖 확인"
            return {
                "question_id": question_id,
                "question": question,
                "retrieved_context": "(사전 점검 단계에서 검색 없이 즉시 응답)",
                "think_trace": (
                    f"1. 질의 사전 점검: 정상 검색 진행 전 답변 가능성(엔티티/시간 정보/중의성/코퍼스 범위) 확인\n"
                    f"2. {trace_label} 필요 판단 -> 무리한 추정 답변 대신 안내 문구로 응답"
                ),
                "answer": gate["message"]
            }
        question_for_retrieval = gate.get("rewritten_query", question)

        # 1. 공시 검색 (3-Stage Hybrid RAG + Window Expansion)
        retrieval_res = self.retriever.retrieve(query=question_for_retrieval)
        retrieved_context = retrieval_res.get("retrieved_context", "")
        sub_queries = retrieval_res.get("sub_queries", [])

        # 2. HyperCLOVA X 답변 및 사고과정(think_trace) 생성
        gen_res = self.generator.generate(question=question_for_retrieval, retrieved_context=retrieved_context, sub_queries=sub_queries)
        answer_text = gen_res.get("answer", "")
        think_trace_text = gen_res.get("think_trace", "")

        # 2-0. 다중 목차 자율 탐색 시 think_trace에 도구 사용 추론 과정 자동 주입
        if sub_queries and len(sub_queries) > 1:
            sub_q_str = ", ".join([f"'{sq}'" for sq in sub_queries])
            think_trace_text = (
                f"1. [질의 분석 및 다중 목차 탐색 도구 가동]: 다면적 복합 질의 감지 -> "
                f"DART 표준 법정 목차 기반 {len(sub_queries)}개 세부 서브 질의({sub_q_str})로 자율 분해하여 병렬 검색 및 청크 융합 수행\n"
            ) + re.sub(r"^1\.\s*", "2. ", think_trace_text)

        # 2-1. 다개년/연도범위 질의 하드 필터 (환각 절대 차단):
        # [코퍼스 유효 연도: ...] 안내가 컨텍스트에 있는데 답변에 그 목록 밖 연도가 섞여 있으면,
        # LLM이 지어낸 것으로 간주하고 검증 가능한 범위만으로 답변을 강제 치환한다.
        year_scope_match = re.search(r'\[코퍼스 유효 연도:\s*([\d,\s]+?)\s*\|', retrieved_context)
        if year_scope_match:
            valid_years = set(int(y) for y in re.findall(r'\d{4}', year_scope_match.group(1)))
            answer_body = re.sub(r'\[근거:[^\]]*\]', '', answer_text)  # 근거 태그의 공시 제출일자는 검사 대상에서 제외
            # 주의: \b는 한글(예: '년')도 \w로 취급되어 "2024년"처럼 숫자 바로 뒤에 한글이 붙으면 경계로 인식하지 못한다.
            # 숫자 앞뒤에 다른 숫자가 없는지로 판단하는 lookaround를 사용해야 한다.
            mentioned_years = set(int(y) for y in re.findall(r'(?<!\d)(19\d{2}|20\d{2})(?!\d)', answer_body))
            # 연도가 valid_years(접수연도 기준)에 없어도, 그 연도가 컨텍스트 안에 실제로 등장한다면
            # 지어낸 게 아니라 정당한 인용이다 (실측: "투자기간 종료일 2025년 4월 1일까지"처럼
            # 공시 접수연도가 아닌 실제 사실을 인용한 문장까지 환각으로 오판해 잘 만들어진 답변
            # 전체를 날려버리던 문제). 컨텍스트에도 없는 연도만 진짜 stray로 취급한다.
            stray_years = {y for y in (mentioned_years - valid_years) if str(y) not in retrieved_context}
            if stray_years:
                years_str = ", ".join(str(y) for y in sorted(valid_years))
                stray_str = ", ".join(str(y) for y in sorted(stray_years))
                # 전체 답변을 갈아엎지 않는다 - 답변에 유효 연도에 대한 정상적인 내용이 이미
                # 들어있을 수 있으므로(실측 확인됨), 그 내용은 보존하고 잘못된 연도에 대해서만
                # 명시적으로 정정 문구를 덧붙인다.
                answer_text = (
                    f"{answer_text.rstrip()} (정정: 위 내용 중 {stray_str}년에 대한 서술이 있다면 이는 "
                    f"제공된 공시 코퍼스에 존재하지 않는 연도이므로 신뢰하지 마십시오. "
                    f"코퍼스에서 실제로 확인 가능한 연도는 {years_str}뿐입니다.)"
                )
                think_trace_text = (
                    f"{think_trace_text.rstrip()}\n"
                    f"[추가 검증] 답변에 컨텍스트로 뒷받침되지 않는 연도({stray_str})가 섞여 있음을 감지 "
                    f"-> 유효 연도({years_str})에 대한 서술은 유지하되 해당 부분만 명시적으로 정정"
                )

        # 2-2. 기관명(증권사/은행 등 고유명사 나열) 환각 방지 하드 필터:
        # 프롬프트로 "원문 그대로 인용하라"고 지시해도 LLM이 목록형 고유명사(위탁투자중개업자
        # 등)를 재서술하는 과정에서 그럴듯한 다른 기관명으로 슬쩍 바꿔치기하는 사례가 실측으로
        # 확인됐다(예: 실제 [삼성증권, 신한투자증권, KB증권] -> 생성 답변에 NH투자증권/하나증권/
        # 미래에셋증권이 섞여 나옴). 프롬프트만으로는 재현을 보장할 수 없으므로, 연도 하드
        # 필터와 같은 방식으로 사후에 컨텍스트와 대조해 컨텍스트에 없는 기관명이 하나라도
        # 나오면 원문 목록으로 강제 치환한다.
        institution_re = re.compile(r'[가-힣A-Za-z0-9]{2,10}(?:증권|은행|캐피탈|생명보험|화재해상보험|자산운용)')
        context_institutions = set(institution_re.findall(retrieved_context))
        if context_institutions:
            answer_body_for_check = re.sub(r'\[근거:[^\]]*\]', '', answer_text)
            answer_institutions = set(institution_re.findall(answer_body_for_check))
            fabricated_institutions = answer_institutions - context_institutions
            if fabricated_institutions:
                correct_list = ", ".join(sorted(context_institutions))
                cite_match = re.search(r'\[근거:[^\]]*\]', retrieved_context)
                citation = cite_match.group(0) if cite_match else ""
                answer_text = (
                    f"관련 기관명은 공시 원문 기준 {correct_list}입니다. "
                    f"(자동 생성 과정에서 원문과 다른 기관명이 혼입되어 원문 값으로 정정함) {citation}"
                )
                think_trace_text = (
                    f"1. 답변에 언급된 기관명을 원문 컨텍스트와 대조\n"
                    f"2. 컨텍스트에 없는 기관명({', '.join(sorted(fabricated_institutions))}) 혼입 감지\n"
                    f"3. 임의 대체 없이 원문에 실제로 기재된 기관명 목록으로 강제 정정"
                )

        # 2-3. 요청했지만 못 찾은 항목 명시적 정정 (B10 일반화):
        # 질문이 구체적으로 언급한 항목 용어(render_row 라벨과 동일 어휘)가 최종 컨텍스트
        # (Fast-Path든 Slow-Path든 상관없이) 어디에도 없는데, 생성된 답변이 그 항목에 대해
        # 이미 스스로 "확인 불가"라고 정직하게 밝히지 않았다면 - 뭔가 값을 지어냈다고 보고
        # 답변 전체를 지우는 대신 그 항목에 대한 정정 문장만 명시적으로 덧붙인다. 컬럼이
        # NULL인지 아닌지 알 수 있는 Fast-Path뿐 아니라, 자유 텍스트인 Slow-Path 결과에도
        # 동일하게 적용되는 게 핵심 (용어가 원문에 아예 없으면 못 찾은 것으로 간주).
        requested_missing_terms = [
            term for term in ALL_FIELD_TERMS
            if term in question and term not in retrieved_context
        ]
        if requested_missing_terms:
            already_hedged = any(kw in answer_text for kw in UNCONFIRMED_KEYWORDS)
            if not already_hedged:
                missing_str = ", ".join(requested_missing_terms)
                answer_text = (
                    f"{answer_text.rstrip()} (정정: 위 답변 중 {missing_str}에 대한 내용은 "
                    f"제공된 공시에서 확인되지 않아 위 서술을 신뢰하지 마십시오.)"
                )
                think_trace_text = (
                    f"{think_trace_text.rstrip()}\n"
                    f"[추가 검증] 질의가 요청한 항목({missing_str})이 검색된 컨텍스트 어디에도 없음을 확인 "
                    f"-> 해당 항목에 대한 서술은 신뢰할 수 없다고 명시적으로 정정"
                )

        # 3. 공시 확인 불가 및 답변 불능 시: 유효한 근거 태그가 없거나 답변이 불완전한 경우 컨텍스트 마스킹
        has_valid_source = bool(re.search(r'\[근거:\s*[^\]]+\]', answer_text))
        is_unconfirmed = any(kw in answer_text for kw in UNCONFIRMED_KEYWORDS)
        is_incomplete = any(kw in answer_text for kw in ["완전히 입력되지", "입력되지 않았", "의도를 파악", "제공하기 힘듭", "질문이 불완전"])

        if not retrieved_context or (not has_valid_source and (is_unconfirmed or is_incomplete)):
            retrieved_context = "(공시에서 확인되지 않거나 유효한 질의가 아니어서 근거 문서를 제공하지 않음)"

        # 4. 출력 사명 정규화 (JYP Ent -> 공식 사명 JYP Ent.)
        retrieved_context = re.sub(r'JYP Ent(?!\.)', 'JYP Ent.', retrieved_context)
        think_trace_text = re.sub(r'JYP Ent(?!\.)', 'JYP Ent.', think_trace_text)
        answer_text = re.sub(r'JYP Ent(?!\.)', 'JYP Ent.', answer_text)

        # 5. 단위 및 서식 정규화
        answer = self.generator.convert_raw_units_to_natural_krw(answer_text)
        think_trace = self.generator.convert_raw_units_to_natural_krw(think_trace_text)

        # 근거 태그 대괄호 짝 닫힘 문법 자동 보정
        answer = re.sub(r'\]+', ']', answer)
        answer = re.sub(r'\[+', '[', answer)
        answer = re.sub(r'\[근거:\s*\[근거:', '[근거:', answer)

        # 6. 대회 평가 규격 응답 패키징
        return {
            "question_id": question_id,
            "question": question,
            "retrieved_context": retrieved_context,
            "think_trace": think_trace,
            "answer": answer
        }

if __name__ == "__main__":
    agent = DisclosureAgent()
    
    test_q = "2024년 3분기 고려아연의 연결 매출액과 영업이익은 얼마인가?"
    print(f"\n[테스트 질의]: {test_q}")
    
    res = agent.answer_question("Q-TEST", test_q)
    print("\n[최종 응답 JSON]:")
    print(json.dumps(res, ensure_ascii=False, indent=2))
