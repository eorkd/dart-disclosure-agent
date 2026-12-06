import os
"""
CLOVA Studio PEFT 튜닝 원클릭 실행 및 실시간 모니터링 스크립트 (run_clova_tuning.py)

[기능]:
1. 네이버 클라우드 튜닝 API (POST /tuning/v2/tasks)를 호출하여 PEFT 튜닝 작업을 즉시 가동합니다.
2. 작업 ID(Task ID)를 받아 실시간으로 학습 상태(Loss, 진행률, Epoch)를 모니터링합니다.
3. 학습 완료 시 발급된 커스텀 모델 정보를 출력합니다.

[사용 방법]:
1. 아래 환경 설정(API 키, 버킷 이름)을 입력합니다.
2. 터미널에서 실행: python run_clova_tuning.py
"""

import requests
import json
import time
import sys

# ==============================================================================
# ⚙️ [사용자 설정] 네이버 클라우드 계정 정보 및 스토리지 설정
# ==============================================================================
# 1. CLOVA Studio API 키 (CLOVA Studio > API 키 메뉴)
CLOVA_STUDIO_API_KEY = os.environ.get("CLOVA_STUDIO_API_KEY", "YOUR_CLOVA_STUDIO_API_KEY")

# 2. NCP 포털 API 인증키 (마이페이지 > 계정관리 > 인증키 관리)
NCP_ACCESS_KEY = os.environ.get("NCP_ACCESS_KEY", "YOUR_NCP_ACCESS_KEY")
NCP_SECRET_KEY = os.environ.get("NCP_SECRET_KEY", "YOUR_NCP_SECRET_KEY")

# 3. Object Storage 설정
BUCKET_NAME = "teareeng"                            # 버킷 이름
DATASET_FILE_PATH = "clova_tuning_dataset.jsonl"    # JSONL 권장 (파싱 에러 0%)

# 4. 튜닝 하이퍼파라미터
TASK_NAME = "dart_agent_peft_v1"                   # 작업 이름
BASE_MODEL = "HCX-005"                             # 기본 모델 (HCX-005 또는 HCX-003)
TRAIN_EPOCHS = 4                                   # 학습 횟수 (4회 권장)
LEARNING_RATE = "1e-5"                             # 학습률 (1.0E-5)
# ==============================================================================

import uuid

API_BASE_URL = "https://clovastudio.stream.ntruss.com"

def start_tuning_task():
    """튜닝 작업 생성 요청 (POST /tuning/v2/tasks)"""
    url = f"{API_BASE_URL}/tuning/v2/tasks"
    req_id = str(uuid.uuid4())
    
    headers = {
        "Content-Type": "application/json; charset=utf-8",
        "Authorization": f"Bearer {CLOVA_STUDIO_API_KEY}",
        "X-NCP-CLOVASTUDIO-REQUEST-ID": req_id
    }
    
    payload = {
        "name": TASK_NAME,
        "model": BASE_MODEL,
        "tuningType": "PEFT",
        "trainEpochs": TRAIN_EPOCHS,
        "learningRate": LEARNING_RATE,
        "trainingDatasetBucket": BUCKET_NAME,
        "trainingDatasetFilePath": DATASET_FILE_PATH,
        "trainingDatasetAccessKey": NCP_ACCESS_KEY,
        "trainingDatasetSecretKey": NCP_SECRET_KEY,
        "validationSplitRatio": 0.0,
        "loraR": 8,
        "loraAlpha": 64
    }
    
    print("=" * 65)
    print("🚀 [Step 1] CLOVA Studio PEFT 튜닝 작업 생성 요청 중...")
    print(f"📦 베이스 모델: {BASE_MODEL} | 튜닝 유형: PEFT | 에포크: {TRAIN_EPOCHS}")
    print(f"📂 버킷 경로: s3://{BUCKET_NAME}/{DATASET_FILE_PATH}")
    print(f"🌐 호스트: {API_BASE_URL}")
    print("=" * 65)
    
    try:
        res = requests.post(url, headers=headers, json=payload, timeout=30)
        res_data = res.json()
        
        if res.status_code != 200 or res_data.get("status", {}).get("code") != "20000":
            print(f"❌ 튜닝 생성 실패! HTTP {res.status_code}")
            print(json.dumps(res_data, ensure_ascii=False, indent=2))
            return None
            
        task_id = res_data["result"]["id"]
        status = res_data["result"]["status"]
        print(f"✅ 튜닝 작업 생성 성공! [Task ID: {task_id}] (현재 상태: {status})")
        return task_id
        
    except Exception as e:
        print(f"❌ 요청 중 오류 발생: {e}")
        return None

def monitor_tuning_task(task_id):
    """튜닝 진행 상황 실시간 모니터링 (GET /tuning/v2/tasks/{id})"""
    url = f"{API_BASE_URL}/tuning/v2/tasks/{task_id}"
    req_id = str(uuid.uuid4())
    
    headers = {
        "Content-Type": "application/json; charset=utf-8",
        "Authorization": f"Bearer {CLOVA_STUDIO_API_KEY}",
        "X-NCP-CLOVASTUDIO-REQUEST-ID": req_id
    }
    
    print("\n" + "=" * 65)
    print("⏳ [Step 2] 실시간 학습 상태 모니터링 시작 (30초 간격 폴링)")
    print("=" * 65)
    
    start_time = time.time()
    
    while True:
        try:
            res = requests.get(url, headers=headers, timeout=20)
            if res.status_code != 200:
                print(f"⚠️ 상태 조회 일시 오류 [{res.status_code}]: 다시 시도 중...")
                time.sleep(10)
                continue
                
            task_info = res.json().get("result", {})
            status = task_info.get("status", "UNKNOWN")
            status_info = task_info.get("statusInfo", {})
            
            curr_epoch = status_info.get("currEpoch", "-")
            total_epochs = status_info.get("totalTrainEpochs", TRAIN_EPOCHS)
            curr_step = status_info.get("currStep", "-")
            total_steps = status_info.get("totalTrainSteps", "-")
            train_loss = status_info.get("trainLoss", "-")
            
            elapsed_min = (time.time() - start_time) / 60
            
            print(f"⏱️ [{elapsed_min:.1f}분 경과] 상태: [{status}] | Epoch: {curr_epoch}/{total_epochs} | Step: {curr_step}/{total_steps} | Loss: {train_loss}")
            
            if status == "SUCCEEDED":
                print("\n" + "=" * 65)
                print("🎉 PEFT 튜닝이 성공적으로 완료되었습니다!")
                print(f"🆔 Task ID: {task_id}")
                print(f"📌 생성된 모델 이름: {task_info.get('name')}")
                print("👉 CLOVA Studio > 플레이그라운드에서 방금 튜닝된 모델을 바로 테스트해보세요!")
                print("=" * 65)
                break
                
            elif status in ["FAILED", "CANCELED"]:
                print("\n" + "=" * 65)
                print(f"❌ 튜닝 작업 실패/취소됨: {status}")
                print(f"사유: {status_info.get('failureReason', '알 수 없음')}")
                print("=" * 65)
                break
                
        except Exception as e:
            print(f"⚠️ 모니터링 통신 오류: {e}")
            
        time.sleep(30)

def main():
    if CLOVA_STUDIO_API_KEY == "YOUR_CLOVA_STUDIO_API_KEY" or NCP_ACCESS_KEY == "YOUR_NCP_ACCESS_KEY":
        print("=" * 65)
        print("⚠️ [설정 필요] 스크립트 상단의 API 키와 버킷 이름을 먼저 입력해 주세요!")
        print("  1. CLOVA_STUDIO_API_KEY: 클로바 스튜디오 API 키")
        print("  2. NCP_ACCESS_KEY / SECRET_KEY: 네이버 클라우드 인증키")
        print("  3. BUCKET_NAME: 데이터셋을 업로드한 Object Storage 버킷 이름")
        print("=" * 65)
        sys.exit(1)
        
    task_id = start_tuning_task()
    if task_id:
        monitor_tuning_task(task_id)

if __name__ == "__main__":
    main()
