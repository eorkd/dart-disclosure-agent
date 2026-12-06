"""
대회 제출용 평가 API 서버 (server.py)
- FastAPI 기반 고성능 비동기 서빙
- 엔드포인트: GET /answer?question_id={id}&question={질의원문}
- 대회 공식 JSON 응답 규격 100% 준수
"""

import os
import sys
import time
import uvicorn
from fastapi import FastAPI, Query, HTTPException, Response
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import json

# 모듈 경로 추가
current_dir = os.path.dirname(os.path.abspath(__file__))
if os.path.exists(os.path.join(current_dir, "db_chunks")):
    default_base_dir = current_dir
else:
    default_base_dir = os.path.dirname(current_dir)

if current_dir not in sys.path:
    sys.path.insert(0, current_dir)
if default_base_dir not in sys.path:
    sys.path.insert(0, default_base_dir)

try:
    from agent.agent import DisclosureAgent
except ModuleNotFoundError:
    from agent import DisclosureAgent

# FastAPI 인스턴스 초기화
app = FastAPI(
    title="미래에셋증권 AI Festival - DART 공시 Agent API",
    description="HyperCLOVA X 기반 3-Tier Dual-Engine 공시 질의응답 서빙 서버",
    version="1.0.0"
)

# CORS 미들웨어 추가
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 공식 응답 스키마
class AnswerResponse(BaseModel):
    question_id: str = Field(..., description="평가 질의 ID")
    question: str = Field(..., description="평가 질의 원문")
    retrieved_context: str = Field(..., description="답변 생성에 참고한 검색 문서")
    think_trace: str = Field(..., description="사고, 추론, 도구 사용 과정")
    answer: str = Field(..., description="최종 생성 답변")

# 전역 에이전트 인스턴스 (서버 시작 시 1회 로드)
agent_instance = None

@app.on_event("startup")
def startup_event():
    global agent_instance
    print("[FastAPI Server] 공시 Agent 엔진 로딩 시작...")
    agent_instance = DisclosureAgent(base_dir=default_base_dir, task_id="n2bl21l7")
    print("[FastAPI Server] 공시 Agent 서빙 준비 완료.")

@app.get("/health")
def health_check():
    """서버 헬스 체크 엔드포인트"""
    return {"status": "ok", "agent_loaded": agent_instance is not None}

@app.get("/answer")
def get_answer(
    question_id: str = Query(..., description="질의 ID (예: Q-001)"),
    question: str = Query(..., description="평가 질의 원문")
):
    """
    대회 공식 평가 엔드포인트
    GET /answer?question_id={id}&question={질의원문}
    """
    if not agent_instance:
        raise HTTPException(status_code=503, detail="Agent is not yet initialized")
        
    start_time = time.time()
    try:
        response_data = agent_instance.answer_question(question_id=question_id, question=question)
        latency = time.time() - start_time
        
        print("\n" + "═" * 70)
        print(f"📌 [처리 완료 | 소요시간: {latency:.2f}초] {question_id}: {question}")
        print("─" * 70)
        print(f"💬 [최종 생성 답변 (Answer)]:\n{response_data['answer']}")
        print("═" * 70 + "\n")
        
        # 줄바꿈과 들여쓰기를 포함한 Pretty JSON 직렬화
        pretty_json = json.dumps(response_data, ensure_ascii=False, indent=2) + "\n"
        return Response(content=pretty_json, media_type="application/json; charset=utf-8")
        
    except Exception as e:
        print(f"[에러 발생] ID: {question_id} | 오류: {e}")
        error_data = {
            "question_id": question_id,
            "question": question,
            "retrieved_context": "(처리 중 오류 발생)",
            "think_trace": f"예외 발생: {str(e)}",
            "answer": "공시 데이터를 분석하는 중 오류가 발생하였습니다."
        }
        pretty_error_json = json.dumps(error_data, ensure_ascii=False, indent=2) + "\n"
        return Response(content=pretty_error_json, media_type="application/json; charset=utf-8", status_code=500)

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000, reload=False)
