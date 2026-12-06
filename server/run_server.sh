#!/bin/bash
# DART Disclosure Agent - Production API Server Runner

PORT=8000
HOST="0.0.0.0"
LOG_FILE="server.log"

# .env 파일이 존재할 경우 환경변수 자동 로드
if [ -f .env ]; then
    echo "[INFO] .env 파일 감지: 환경변수를 로드합니다."
    set -a
    source .env
    set +a
fi

# CLOVA_STUDIO_API_KEY 환경변수 검증
if [ -z "$CLOVA_STUDIO_API_KEY" ]; then
    echo "[ERROR] CLOVA_STUDIO_API_KEY 환경변수가 설정되지 않았습니다."
    echo "  -> 실행 전 'export CLOVA_STUDIO_API_KEY=\"nv-...\"'를 실행하거나,"
    echo "  -> server 디렉토리 내에 .env 파일을 생성해 주십시오."
    exit 1
fi

echo "=================================================================="
echo "[INFO] [DART Disclosure Agent] 서버 가동 준비 중..."
echo "=================================================================="

# 기존 구동 중인 8000 포트 프로세스 정리
PID=$(lsof -ti :$PORT)
if [ ! -z "$PID" ]; then
    echo "[WARN] 기존 실행 중인 프로세스(PID: $PID) 종료 중..."
    kill -9 $PID
    sleep 1
fi

echo "[INFO] Uvicorn 백그라운드 서버 가동 시작 (Port: $PORT)..."
nohup uvicorn server:app --host $HOST --port $PORT > $LOG_FILE 2>&1 &
SERVER_PID=$!

echo "[OK] 서버가 백그라운드에서 정상 시작되었습니다. (PID: $SERVER_PID)"
echo "[INFO] 실시간 로그 확인: tail -f $LOG_FILE"
echo "[INFO] 헬스체크: curl http://localhost:$PORT/health"
echo "=================================================================="
