"""
Google Colab 전용 ChromaDB 벡터 Store 초고속 빌더 (colab_build_chroma_db.py)

[사용법]:
1. 코랩 런타임을 'T4 GPU' (또는 A100)로 설정합니다.
2. 코랩 첫 번째 셀에 필수 패키지를 설치합니다:
   !pip install -q chromadb sentence-transformers tqdm

3. 이 스크립트를 코랩에 업로드하거나 셀에 복사하여 실행합니다:
   python colab_build_chroma_db.py --drive_db_path "/content/drive/MyDrive/AIFestival/dart_chunks.db"
"""

import os
import sys
import sqlite3
import json
import time
import argparse
import shutil
import torch
from tqdm import tqdm

import chromadb
from sentence_transformers import SentenceTransformer

def sanitize_metadata(meta: dict) -> dict:
    """ChromaDB 저장을 위해 None 값을 빈 문자열 또는 0으로 치환"""
    clean = {}
    for k, v in meta.items():
        if v is None:
            clean[k] = ""
        elif isinstance(v, (str, int, float, bool)):
            clean[k] = v
        else:
            clean[k] = str(v)
    return clean

class ColabGPUEmbedder:
    """Colab GPU (CUDA) 가속 임베딩 생성기 (FP16 적용)"""
    def __init__(self, model_name: str = "BAAI/bge-m3", device: str = "cuda"):
        self.device = device if torch.cuda.is_available() else "cpu"
        print(f"🧠 [Model Loader] '{model_name}' 모델 로딩 중 (가속 디바이스: [{self.device}])...")
        
        model_kwargs = {"torch_dtype": torch.float16} if self.device == "cuda" else None
        self.model = SentenceTransformer(
            model_name,
            device=self.device,
            model_kwargs=model_kwargs
        )
        print(f"✅ 모델 로드 완료! GPU 가속 활성화됨 (FP16 Half-Precision)")

    def encode(self, texts: list, batch_size: int = 128) -> list:
        """GPU 배치 단위 정규화 임베딩 벡터 생성"""
        embeddings = self.model.encode(
            texts,
            normalize_embeddings=True,
            show_progress_bar=False,
            batch_size=batch_size
        )
        return embeddings.tolist()

def load_chunks_from_sqlite(sqlite_path: str):
    """코랩 로컬 SSD의 SQLite DB에서 113만 개 청크 고속 스트리밍 로드"""
    print(f"⚡ [SQLite Loader] {sqlite_path} 에서 청크 데이터 읽는 중...")
    t_load = time.time()
    
    conn = sqlite3.connect(sqlite_path)
    cur = conn.cursor()
    cur.execute("""
        SELECT chunk_id, rcept_no, corp_code, corp_name, doc_group, doc_subtype, 
               section_path, rcept_dt, chunk_index, full_text, char_length 
        FROM dart_chunks
    """)
    rows = cur.fetchall()
    conn.close()

    all_ids = []
    all_docs = []
    all_metas = []

    for r in rows:
        c_id, r_no, c_code, c_name, d_grp, d_sub, s_path, r_dt, c_idx, f_text, c_len = r
        all_ids.append(c_id)
        all_docs.append(f_text)
        all_metas.append(sanitize_metadata({
            "chunk_id": c_id,
            "rcept_no": r_no,
            "corp_code": c_code,
            "corp_name": c_name,
            "doc_group": d_grp,
            "doc_subtype": d_sub,
            "section_path": s_path,
            "rcept_dt": r_dt,
            "chunk_index": c_idx,
            "char_length": c_len
        }))

    print(f"📦 총 {len(all_ids):,}개 청크 로드 완료! (소요 시간: {time.time() - t_load:.1f}초)")
    return all_ids, all_docs, all_metas

def run_colab_chroma_build(
    source_sqlite_path: str,
    local_work_dir: str = "/content/work",
    output_drive_dir: str = None,
    model_name: str = "BAAI/bge-m3",
    batch_size: int = 512,
    embed_batch_size: int = 128
):
    """
    코랩 초고속 로컬 SSD 빌드 ➔ 구글 드라이브 자동 백업 파이프라인
    """
    t_start = time.time()
    os.makedirs(local_work_dir, exist_ok=True)
    
    local_sqlite_path = os.path.join(local_work_dir, "dart_chunks.db")
    local_chroma_dir = os.path.join(local_work_dir, "chroma_db")

    # Step 1: 구글 드라이브의 SQLite DB를 코랩 로컬 가상 SSD로 복사 (I/O 병목 10배 제거)
    if os.path.abspath(source_sqlite_path) != os.path.abspath(local_sqlite_path):
        print("=" * 65)
        print(f"🚀 [Step 1/4] SQLite DB를 코랩 고속 로컬 SSD로 복사 중...")
        print(f"   소스: {source_sqlite_path} ➔ 타겟: {local_sqlite_path}")
        shutil.copy2(source_sqlite_path, local_sqlite_path)
        print(f"✅ 복사 완료! (파일 크기: {os.path.getsize(local_sqlite_path) / (1024**3):.2f} GB)")

    # Step 2: 청크 데이터 로드
    print("\n" + "=" * 65)
    print(f"🚀 [Step 2/4] 청크 데이터 로딩...")
    all_ids, all_docs, all_metas = load_chunks_from_sqlite(local_sqlite_path)
    total_docs = len(all_ids)

    # Step 3: GPU 가속 임베딩 생성 및 ChromaDB 인덱싱
    print("\n" + "=" * 65)
    print(f"🚀 [Step 3/4] GPU 가속 ChromaDB 인덱싱 시작 (모델: {model_name})")
    print(f"💻 GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")
    print(f"📦 총 인덱싱 대상: {total_docs:,}개 청크 | 인제스천 배치: {batch_size}")
    print("=" * 65)

    embedder = ColabGPUEmbedder(model_name=model_name)
    
    chroma_client = chromadb.PersistentClient(path=local_chroma_dir)
    collection_name = "dart_chunks_kosroberta" if "ko-sroberta" in model_name else "dart_chunks"
    collection = chroma_client.get_or_create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"}
    )

    for i in tqdm(range(0, total_docs, batch_size), desc="GPU ChromaDB Ingestion"):
        b_ids = all_ids[i:i + batch_size]
        b_docs = all_docs[i:i + batch_size]
        b_metas = all_metas[i:i + batch_size]

        b_embeddings = embedder.encode(b_docs, batch_size=embed_batch_size)

        # 텍스트 원문 없이 벡터와 메타데이터만 초경량 저장
        collection.add(
            ids=b_ids,
            embeddings=b_embeddings,
            metadatas=b_metas
        )

    # Step 4: 완성된 ChromaDB 압축 및 구글 드라이브 백업
    print("\n" + "=" * 65)
    print(f"🚀 [Step 4/4] ChromaDB 인덱스 압축 및 백업")
    model_tag = "kosroberta" if "ko-sroberta" in model_name else "bgem3"
    zip_name = f"chroma_db_{model_tag}"
    zip_output_path = os.path.join(local_work_dir, f"{zip_name}.zip")
    
    print(f"📦 ChromaDB 폴더 압축 중... ({zip_output_path})")
    shutil.make_archive(os.path.join(local_work_dir, zip_name), 'zip', local_chroma_dir)
    zip_size_gb = os.path.getsize(zip_output_path) / (1024**3)
    print(f"✅ 압축 완료! (압축 파일 용량: {zip_size_gb:.2f} GB)")

    if output_drive_dir:
        os.makedirs(output_drive_dir, exist_ok=True)
        drive_dest = os.path.join(output_drive_dir, f"{zip_name}.zip")
        print(f"☁️ 구글 드라이브로 백업 복사 중... ➔ {drive_dest}")
        shutil.copy2(zip_output_path, drive_dest)
        print(f"✅ 구글 드라이브 백업 완료! ({drive_dest})")

    total_elapsed = time.time() - t_start
    print("\n" + "=" * 65)
    print(f"🎉 모든 작업이 완벽하게 완료되었습니다!")
    print(f"⏱️ 총 소요 시간: {total_elapsed:.1f}초 ({total_elapsed/60:.1f}분)")
    print(f"📂 로컬 ChromaDB 경로: {local_chroma_dir}")
    if output_drive_dir:
        print(f"☁️ 구글 드라이브 백업 파일: {os.path.join(output_drive_dir, f'{zip_name}.zip')}")
    print("=" * 65)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Colab GPU ChromaDB Builder")
    parser.add_argument("--db_path", type=str, default="/content/dart_chunks.db", help="dart_chunks.db 파일 경로")
    parser.add_argument("--drive_out", type=str, default=None, help="구글 드라이브 백업 디렉터리 경로")
    parser.add_argument("--model", type=str, default="BAAI/bge-m3", help="임베딩 모델명 (BAAI/bge-m3 또는 jhgan/ko-sroberta-multitask)")
    parser.add_argument("--batch_size", type=int, default=512, help="ChromaDB 삽입 배치 크기")
    parser.add_argument("--embed_batch", type=int, default=128, help="GPU 임베딩 인코딩 배치 크기")

    args = parser.parse_args()

    # 인자가 없을 경우 대화형 / 기본 경로 자동 탐색
    db_file = args.db_path
    if not os.path.exists(db_file):
        # 구글 드라이브 내 탐색
        candidates = [
            "/content/drive/MyDrive/dart_chunks.db",
            "/content/drive/MyDrive/AIFestival/dart_chunks.db",
            "/content/drive/MyDrive/AIFestival/3.공시/corpus/db_chunks/dart_chunks.db",
            "/content/dart_chunks.db"
        ]
        for c in candidates:
            if os.path.exists(c):
                db_file = c
                break

    if not os.path.exists(db_file):
        print(f"⚠️ 경고: '{db_file}' 경로에 dart_chunks.db 파일이 없습니다.")
        print("👉 구글 드라이브를 마운트하거나 /content/dart_chunks.db 로 파일을 업로드해주세요.")
        sys.exit(1)

    run_colab_chroma_build(
        source_sqlite_path=db_file,
        output_drive_dir=args.drive_out or "/content/drive/MyDrive",
        model_name=args.model,
        batch_size=args.batch_size,
        embed_batch_size=args.embed_batch
    )
