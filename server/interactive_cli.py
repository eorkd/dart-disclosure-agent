import sys
import os
import json

current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.insert(0, current_dir)

from agent import DisclosureAgent

def main():
    print("=" * 65)
    print("DART 공시 AI Agent 대화형 터미널 CLI")
    print("종료하려면 'exit' 또는 'q'를 입력하세요.")
    print("=" * 65)
    agent = DisclosureAgent()
    q_id = 1
    while True:
        try:
            query = input("\n[질문 입력] > ").strip()
            if not query:
                continue
            if query.lower() in ["exit", "quit", "q"]:
                print("CLI를 종료합니다.")
                break
            
            print("\n[공시 검색 및 HyperCLOVA X 추론 진행 중...]")
            res = agent.answer_question(f"Q-{q_id:03d}", query)
            q_id += 1
            
            print("\n" + "=" * 65)
            print(f"💬 [최종 생성 답변 (Answer)]:\n{res['answer']}")
            print("-" * 65)
            print(f"🧠 [사고 과정 (Think Trace)]:\n{res['think_trace']}")
            print("-" * 65)
            ctx_preview = res['retrieved_context']
            if len(ctx_preview) > 500:
                ctx_preview = ctx_preview[:500] + "\n...(중략)..."
            print(f"📄 [검색된 근거 컨텍스트 (Retrieved Context)]:\n{ctx_preview}")
            print("=" * 65)
        except KeyboardInterrupt:
            print("\nCLI를 종료합니다.")
            break
        except Exception as e:
            print(f"오류 발생: {e}")

if __name__ == "__main__":
    main()
