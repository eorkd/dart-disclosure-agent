import os
import json
import sqlite3
import time
from multiprocessing import Pool, cpu_count
from tqdm import tqdm

def init_sqlite_db(db_path: str):
    """SQLite DB 초기화 및 최적화 인덱스 생성 (dart_chunks 테이블)"""
    os.makedirs(os.path.dirname(db_path), exist_ok=True)
    if os.path.exists(db_path):
        try:
            os.remove(db_path)
        except Exception:
            pass

    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()

    # 초고속 대량 삽입(Bulk Insert) 최적화 PRAGMA 설정
    cursor.execute("PRAGMA synchronous = OFF;")
    cursor.execute("PRAGMA journal_mode = MEMORY;")
    cursor.execute("PRAGMA cache_size = -131072;")  # 128MB 캐시
    cursor.execute("PRAGMA temp_store = MEMORY;")

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS dart_chunks (
            chunk_id TEXT PRIMARY KEY,
            rcept_no TEXT,
            corp_code TEXT,
            corp_name TEXT,
            doc_group TEXT,
            doc_subtype TEXT,
            section_path TEXT,
            rcept_dt INTEGER,
            chunk_index INTEGER,
            full_text TEXT,
            char_length INTEGER
        )
    """)
    conn.commit()
    return conn

def load_manifest_dict(corpus_dir: str) -> dict:
    """manifest.jsonl을 읽어 rcept_no 기반 메타데이터 딕셔너리 생성"""
    manifest_path = os.path.join(corpus_dir, "manifest.jsonl")
    manifest_dict = {}
    if os.path.exists(manifest_path):
        with open(manifest_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        item = json.loads(line)
                        if "rcept_no" in item:
                            manifest_dict[item["rcept_no"]] = item
                    except Exception:
                        pass
    return manifest_dict

def parse_single_file(args):
    """워커 프로세스: JSON 파일 1개를 파싱하여 튜플 리스트로 반환"""
    fp, meta = args
    records = []
    try:
        with open(fp, "r", encoding="utf-8") as f:
            data = json.loads(f.read())
        if not data:
            return records

        rcept_no = data[0].get("rcept_no", "")
        corp_code = meta.get("corp_code", data[0].get("corp_code", "")) if meta else data[0].get("corp_code", "")
        corp_name = meta.get("corp_name", data[0].get("corp_name", "")) if meta else data[0].get("corp_name", "")
        doc_group = meta.get("doc_group", data[0].get("doc_group", "")) if meta else data[0].get("doc_group", "")
        doc_subtype = meta.get("doc_subtype", data[0].get("doc_subtype", "")) if meta else data[0].get("doc_subtype", "")
        rcept_dt = int(meta.get("rcept_dt", data[0].get("rcept_dt", 0))) if (meta and meta.get("rcept_dt")) else int(data[0].get("rcept_dt", 0))

        for item in data:
            c_id = item.get("chunk_id") or item.get("parent_id")
            records.append((
                c_id,
                rcept_no,
                corp_code,
                corp_name,
                doc_group,
                doc_subtype,
                item.get("section_path", ""),
                rcept_dt,
                item.get("chunk_index", 0),
                item["full_text"],
                item.get("char_length", len(item["full_text"]))
            ))
    except Exception:
        pass
    return records

def build_sqlite_db(corpus_dir: str, sqlite_db_path: str):
    """멀티코어 병렬 파싱으로 실시간 프로그레스 바와 함께 SQLite DB 구축"""
    t_start = time.time()
    manifest_dict = load_manifest_dict(corpus_dir)
    conn = init_sqlite_db(sqlite_db_path)
    cursor = conn.cursor()

    # 1. 파일 목록 수집 (db_chunks/chunks 우선 탐색)
    chunks_dir = os.path.join(corpus_dir, "db_chunks", "chunks")
    if not os.path.exists(chunks_dir):
        chunks_dir = os.path.join(corpus_dir, "db_chunks")
    print(f"📦 [소스 디렉터리] {chunks_dir} 순회 중...")
    
    chunk_files = []
    for root, dirs, files in os.walk(chunks_dir):
        for f in files:
            if f.endswith(".json"):
                chunk_files.append(os.path.join(root, f))
    chunk_files.sort()

    total_files = len(chunk_files)
    total_cores = cpu_count()
    num_workers = max(1, total_cores - 1)

    print("=" * 65)
    print(f"🚀 SQLite DB (dart_chunks) 초고속 구축 가동")
    print(f"📂 대상 JSON 파일: 총 {total_files:,}개")
    print(f"💻 병렬 파싱 프로세스: {num_workers}개 코어 (1개 코어 여유 보존)")
    print(f"💾 대상 SQLite 파일: {sqlite_db_path}")
    print("=" * 65)

    worker_args = []
    for fp in chunk_files:
        fn = os.path.basename(fp)
        rcept_no = fn.replace(".json", "").split("_")[0]
        meta = manifest_dict.get(rcept_no)
        worker_args.append((fp, meta))

    # 2. 멀티프로세스 파싱 및 실시간 SQLite 트랜잭션 스트리밍 삽입
    batch_buffer = []
    buffer_limit = 50000
    total_count = 0

    insert_sql = """
        INSERT OR REPLACE INTO dart_chunks (
            chunk_id, rcept_no, corp_code, corp_name, doc_group, doc_subtype, 
            section_path, rcept_dt, chunk_index, full_text, char_length
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """

    with Pool(processes=num_workers) as pool:
        for file_records in tqdm(pool.imap_unordered(parse_single_file, worker_args, chunksize=30), total=total_files, desc="SQLite Streaming Ingestion"):
            if file_records:
                batch_buffer.extend(file_records)
                total_count += len(file_records)

                if len(batch_buffer) >= buffer_limit:
                    cursor.executemany(insert_sql, batch_buffer)
                    conn.commit()
                    batch_buffer.clear()

    if batch_buffer:
        cursor.executemany(insert_sql, batch_buffer)
        conn.commit()
        batch_buffer.clear()

    # 3. 실시간 검색 최적화 인덱스 생성
    print("⚡ [색인 최적화] 검색 가속 B-Tree 인덱스 생성 중...")
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_chunk_corp_name ON dart_chunks(corp_name);")
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_chunk_rcept_no ON dart_chunks(rcept_no);")
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_chunk_rcept_dt ON dart_chunks(rcept_dt);")
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_chunk_doc_group ON dart_chunks(doc_group);")
    conn.commit()

    # 저널 모드를 WAL로 전환하여 실시간 조회 최적화
    cursor.execute("PRAGMA journal_mode = WAL;")
    conn.close()

    elapsed = time.time() - t_start
    print("=" * 65)
    print(f"✅ SQLite DB 구축 완수! 총 {total_count:,}개 청크 저장됨 (테이블명: dart_chunks)")
    print(f"⏱️ 총 소요 시간: {elapsed:.1f}초 ({elapsed/60:.1f}분) | 저장 경로: {sqlite_db_path}")
    print("=" * 65)

if __name__ == "__main__":
    base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    sqlite_path = os.path.join(base_dir, "db_chunks", "dart_chunks.db")
    build_sqlite_db(base_dir, sqlite_path)
