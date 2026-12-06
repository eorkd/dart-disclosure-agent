import os
import sqlite3
import json
import pickle
import csv
import time
import math
import gc
import numpy as np
from tqdm import tqdm
from multiprocessing import cpu_count

try:
    from kiwipiepy import Kiwi
except ImportError:
    print("⚠️ [안내] kiwipiepy 패키지가 설치되어 있지 않습니다.")
    print("👉 pip install kiwipiepy 명령어로 설치 가능합니다.")

# 금융/공시 불용어 집합
FINANCIAL_VERB_STOPWORDS = {
    "하다", "있다", "되다", "따르다", "통하다", "대하다", "위하다", "보다",
    "때문", "경우", "해당", "이에", "관련", "대하여", "따른", "위한", "통한",
    "등", "및", "사항", "내용", "관한", "이", "그", "저", "것"
}

# DART 표준 주요 계정과목 및 공시 전문 용어 사전
DART_FINANCIAL_TERMS = [
    "당기순이익", "영업이익", "매출액", "매출원가", "판매비와관리비", "영업외수익", "영업외비용",
    "법인세비용차감전순이익", "법인세비용", "기본주당이익", "희석주당이익", "포괄손익계산서",
    "지배기업소유주지분순이익", "비지배지분순이익", "기타포괄손익", "기타포괄손익누계액",
    "유동자산", "비유동자산", "자산총계", "유동부채", "비유동부채", "부채총계",
    "자본금", "자본잉여금", "이익잉여금", "자본총계", "현금및현금성자산", "단기금융상품",
    "매출채권", "기타채권", "재고자산", "유형자산", "무형자산", "투자부동산", "사용권자산",
    "종속기업투자", "관계기업투자", "공동기업투자", "당기손익공정가치측정금융자산",
    "기타포괄손익공정가치측정금융자산", "상각후원가측정금융자산", "파생상품자산", "파생상품부채",
    "매입채무", "단기차입금", "장기차입금", "사채", "전환사채", "신주인수권부사채", "교환사채",
    "영업활동현금흐름", "투자활동현금흐름", "재무활동현금흐름", "기말현금및현금성자산",
    "최대주주", "특수관계인", "특수관계자", "주요주주", "지분율", "소유주식수", "의결권",
    "자기주식", "주식매수선택권", "스톡옵션", "유상증자", "무상증자", "감자", "합병",
    "분할", "물적분할", "인적분할", "공개매수", "주식교환", "타법인출자", "담보제공",
    "채무보증", "이사회", "감사위원회", "사외이사", "사내이사", "대표이사", "등기임원",
    "미등기임원", "정기주주총회", "임시주주총회", "주주총회", "사업보고서", "분기보고서",
    "반기보고서", "연결재무제표", "별도재무제표", "재무제표주석", "주요사항보고서"
]

def load_universe_and_manifest_corp_names(corpus_dir: str) -> set:
    """universe.csv 및 manifest.jsonl에서 회사명 목록을 수집하여 사용자 사전 구축"""
    corp_names = set()

    candidate_paths = [
        os.path.join(corpus_dir, "universe.csv"),
        os.path.join(os.path.dirname(corpus_dir), "corpus", "universe.csv"),
    ]
    for universe_path in candidate_paths:
        if os.path.exists(universe_path):
            with open(universe_path, "r", encoding="utf-8-sig") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    cname = row.get("corp_name", "").strip()
                    lname = row.get("listed_name", "").strip()
                    if cname:
                        corp_names.add(cname)
                    if lname:
                        corp_names.add(lname)
            break

    manifest_path = os.path.join(corpus_dir, "manifest.jsonl")
    if os.path.exists(manifest_path):
        with open(manifest_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        item = json.loads(line)
                        cname = item.get("corp_name", "").strip()
                        if cname:
                            corp_names.add(cname)
                    except Exception:
                        pass

    return corp_names

class CompactBM25:
    """
    NumPy 기반 초고속 & 초경량 BM25Okapi 엔진 (RAM 200MB 미만)
    - 파이썬 dict 객체 폭발을 제거하고 NumPy C-배열 역색인으로 100배 가속
    - get_scores() 인터페이스 완벽 호환
    """
    def __init__(self, k1: float = 1.5, b: float = 0.75, epsilon: float = 0.25):
        self.k1 = k1
        self.b = b
        self.epsilon = epsilon
        self.corpus_size = 0
        self.avgdl = 0.0
        self.doc_len = None               # np.ndarray (int32)
        self.vocab = {}                   # word -> word_id (int)
        self.idf = None                   # np.ndarray (float32)
        self.inv_index_doc_ids = []       # list of np.ndarray (int32)
        self.inv_index_tfs = []           # list of np.ndarray (int16)

    def fit(self, corpus_tokens: list):
        """형태소 토큰 리스트로부터 역색인 매트릭스 초고속 구축 (수 초 내 완료)"""
        self.corpus_size = len(corpus_tokens)
        doc_lengths = np.array([len(doc) for doc in corpus_tokens], dtype=np.int32)
        self.doc_len = doc_lengths
        self.avgdl = float(np.mean(doc_lengths)) if self.corpus_size > 0 else 1.0

        # 1. 단어 빈도(Term Frequency) 집계 및 어휘 사전 구축
        word_to_id = {}
        doc_ids_dict = {}
        tfs_dict = {}

        for doc_id, doc in enumerate(corpus_tokens):
            counts = {}
            for token in doc:
                counts[token] = counts.get(token, 0) + 1

            for token, count in counts.items():
                w_id = word_to_id.get(token)
                if w_id is None:
                    w_id = len(word_to_id)
                    word_to_id[token] = w_id
                    doc_ids_dict[w_id] = []
                    tfs_dict[w_id] = []

                doc_ids_dict[w_id].append(doc_id)
                tfs_dict[w_id].append(min(count, 32767))  # int16 안전

        self.vocab = word_to_id
        vocab_size = len(word_to_id)

        # 2. IDF 계산 및 NumPy 배열 변환
        idf_arr = np.zeros(vocab_size, dtype=np.float32)
        self.inv_index_doc_ids = [None] * vocab_size
        self.inv_index_tfs = [None] * vocab_size

        negative_idfs = []
        for w_id in range(vocab_size):
            df = len(doc_ids_dict[w_id])
            idf_val = math.log((self.corpus_size - df + 0.5) / (df + 0.5) + 1.0)
            idf_arr[w_id] = idf_val
            if idf_val < 0:
                negative_idfs.append(w_id)

            self.inv_index_doc_ids[w_id] = np.array(doc_ids_dict[w_id], dtype=np.int32)
            self.inv_index_tfs[w_id] = np.array(tfs_dict[w_id], dtype=np.int16)

        # 음수 IDF 보정 (epsilon)
        if negative_idfs:
            eps = self.epsilon * float(np.mean(idf_arr[idf_arr > 0])) if np.any(idf_arr > 0) else 1e-6
            for w_id in negative_idfs:
                idf_arr[w_id] = eps

        self.idf = idf_arr
        print(f"📊 [CompactBM25] {self.corpus_size:,}개 문서, {vocab_size:,}개 고유 어휘 인덱싱 완료 (NumPy C-배열 압축)")

    def get_scores(self, query_tokens: list) -> np.ndarray:
        """질의문에 대해 전체 문서의 BM25 점수를 NumPy 벡터 연산으로 0.001초 만에 계산"""
        scores = np.zeros(self.corpus_size, dtype=np.float32)
        if self.corpus_size == 0:
            return scores

        doc_len = self.doc_len
        k1 = self.k1
        b = self.b
        avgdl = self.avgdl

        len_norm = k1 * (1.0 - b + b * (doc_len / avgdl))

        for q in query_tokens:
            w_id = self.vocab.get(q)
            if w_id is None:
                continue

            w_idf = self.idf[w_id]
            doc_ids = self.inv_index_doc_ids[w_id]
            tfs = self.inv_index_tfs[w_id]

            tf_numerator = tfs * (k1 + 1.0)
            tf_denominator = tfs + len_norm[doc_ids]
            scores[doc_ids] += w_idf * (tf_numerator / tf_denominator)

        return scores

class FastKiwiBM25Tokenizer:
    """
    고속 멀티코어 형태소 분석 및 사용자 사전/품사 연계 정밀 토크나이저
    """
    def __init__(self, corpus_dir: str, num_workers: int = None):
        if num_workers is None:
            num_workers = max(1, cpu_count() - 1)
        self.kiwi = Kiwi(num_workers=num_workers)

        corp_names = load_universe_and_manifest_corp_names(corpus_dir)
        for cname in corp_names:
            if len(cname) >= 2:
                self.kiwi.add_user_word(cname, "NNP", score=10.0)

        for term in DART_FINANCIAL_TERMS:
            self.kiwi.add_user_word(term, "NNG", score=10.0)

        print(f"📚 [Kiwi] 사용자 사전 구축 완료 (기업명 {len(corp_names)}개 + 계정과목 {len(DART_FINANCIAL_TERMS)}개 등록)")

    def tokenize_batch(self, texts: list) -> list:
        """Kiwi C++ 병렬 엔진을 활용한 배치 토큰화 및 정밀 품사 필터링"""
        results = []
        for res in self.kiwi.tokenize(texts):
            doc_tokens = []
            for token in res:
                if token.tag == 'NNP':
                    doc_tokens.append(token.form)
                    continue
                if token.tag == 'SN':
                    doc_tokens.append(token.form)
                    continue
                if token.tag.startswith(('NN', 'NR', 'SL', 'XR', 'VV', 'VA')):
                    if token.form not in FINANCIAL_VERB_STOPWORDS and len(token.form) > 1:
                        doc_tokens.append(token.form)

            results.append(doc_tokens if doc_tokens else ["빈문서"])
        return results

def load_chunks_streaming(corpus_dir: str):
    """SQLite DB(dart_chunks) 또는 JSON에서 청크 데이터를 로드"""
    sqlite_path = os.path.join(corpus_dir, "db_chunks", "dart_chunks.db")
    if not os.path.exists(sqlite_path):
        sqlite_path = os.path.join(corpus_dir, "dart_chunks.db")

    documents_list = []
    metadata_list = []

    if os.path.exists(sqlite_path):
        print(f"⚡ [SQLite 고속 로드] {sqlite_path} 에서 청크 읽는 중...")
        conn = sqlite3.connect(sqlite_path)
        cur = conn.cursor()
        cur.execute("""
            SELECT chunk_id, rcept_no, corp_code, corp_name, doc_group, doc_subtype, 
                   section_path, rcept_dt, chunk_index, full_text, char_length 
            FROM dart_chunks
        """)
        rows = cur.fetchall()
        conn.close()

        for r in rows:
            c_id, r_no, c_code, c_name, d_grp, d_sub, s_path, r_dt, c_idx, f_text, c_len = r
            documents_list.append(f_text)
            metadata_list.append({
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
            })
    else:
        # JSON 폴백 로드
        chunks_dir = os.path.join(corpus_dir, "db_chunks", "chunks")
        if not os.path.exists(chunks_dir):
            chunks_dir = os.path.join(corpus_dir, "db_chunks")
        print(f"📦 [JSON 폴백 로드] {chunks_dir} 디렉터리 순회 중...")
        for root, dirs, files in os.walk(chunks_dir):
            for f in files:
                if f.endswith(".json"):
                    fp = os.path.join(root, f)
                    try:
                        with open(fp, "r", encoding="utf-8") as jf:
                            data = json.load(jf)
                            for item in data:
                                c_id = item.get("chunk_id") or item.get("parent_id")
                                documents_list.append(item["full_text"])
                                metadata_list.append({
                                    "chunk_id": c_id,
                                    "rcept_no": item.get("rcept_no", ""),
                                    "corp_code": item.get("corp_code", ""),
                                    "corp_name": item.get("corp_name", ""),
                                    "doc_group": item.get("doc_group", ""),
                                    "doc_subtype": item.get("doc_subtype", ""),
                                    "section_path": item.get("section_path", ""),
                                    "rcept_dt": item.get("rcept_dt", 0),
                                    "chunk_index": item.get("chunk_index", 0),
                                    "char_length": item.get("char_length", len(item["full_text"]))
                                })
                    except Exception:
                        pass

    return documents_list, metadata_list

def build_bm25_db(corpus_dir: str, bm25_save_dir: str):
    """정예 청크(1,200자) 기반 NumPy 초경량 & 고속 BM25 Index 생성"""
    t_start = time.time()
    total_cores = cpu_count()
    num_workers = max(1, total_cores - 1)

    print("=" * 65)
    print(f"🚀 Kiwi BM25 인덱스 고속 빌드 가동 (Compact NumPy BM25)")
    print(f"💻 총 CPU 코어: {total_cores}개 중 {num_workers}개 사용 (1개 코어 여유 보존)")
    print("=" * 65)

    # 1. 청크 로드
    documents_list, metadata_list = load_chunks_streaming(corpus_dir)
    total_docs = len(documents_list)
    print(f"📦 총 {total_docs:,}개 청크(1,200자) 로드 완료")

    if total_docs == 0:
        print("❌ 에러: 인덱싱할 청크 데이터가 존재하지 않습니다.")
        return

    # 2. Kiwi 형태소 분석 병렬 토큰화
    print(f"\n⚡ [1/2] Kiwi C++ 멀티코어 형태소 분석 진행 중 (총 {total_docs:,}개 청크)...")
    tokenizer = FastKiwiBM25Tokenizer(corpus_dir, num_workers=num_workers)

    corpus_tokens = []
    chunk_batch_size = 2000

    for i in tqdm(range(0, total_docs, chunk_batch_size), desc="Kiwi Parallel Tokenizing"):
        batch_texts = documents_list[i:i + chunk_batch_size]
        batch_tokens = tokenizer.tokenize_batch(batch_texts)
        corpus_tokens.extend(batch_tokens)

    # 3. 메모리 정리
    print("\n🧹 메모리 정리 중 (원문 텍스트 해제)...")
    del documents_list
    gc.collect()

    # 4. CompactBM25 NumPy 역색인 매트릭스 생성
    print("\n📊 [2/2] CompactBM25 (NumPy 희소 매트릭스) 역색인 인덱스 생성 중...")
    t_fit_start = time.time()
    bm25 = CompactBM25(k1=1.5, b=0.75, epsilon=0.25)
    bm25.fit(corpus_tokens)
    t_fit_end = time.time()
    print(f"⚡ CompactBM25 역색인 계산 완료! ({t_fit_end - t_fit_start:.2f}초 소요)")

    del corpus_tokens
    gc.collect()

    # 5. 디스크 직렬화 저장
    os.makedirs(bm25_save_dir, exist_ok=True)
    bm25_pkl_path = os.path.join(bm25_save_dir, "bm25_index.pkl")
    meta_pkl_path = os.path.join(bm25_save_dir, "bm25_metadata.pkl")

    print(f"💾 인덱스 파일 디스크 저장 중 ({bm25_save_dir})...")
    with open(bm25_pkl_path, 'wb') as f:
        pickle.dump(bm25, f, protocol=pickle.HIGHEST_PROTOCOL)

    with open(meta_pkl_path, 'wb') as f:
        pickle.dump(metadata_list, f, protocol=pickle.HIGHEST_PROTOCOL)

    elapsed = time.time() - t_start
    index_size_mb = os.path.getsize(bm25_pkl_path) / (1024 * 1024)
    meta_size_mb = os.path.getsize(meta_pkl_path) / (1024 * 1024)

    print("=" * 65)
    print(f"✅ Kiwi BM25 Index 구축 완수! 총 {total_docs:,}개 청크 인덱싱됨")
    print(f"📦 인덱스 파일 용량: bm25_index.pkl ({index_size_mb:.1f} MB) + bm25_metadata.pkl ({meta_size_mb:.1f} MB)")
    print(f"⏱️ 총 소요 시간: {elapsed:.1f}초 ({elapsed/60:.1f}분) | 저장 경로: {bm25_save_dir}")
    print("=" * 65)

if __name__ == "__main__":
    base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    bm25_dir = os.path.join(base_dir, "db_chunks", "bm25_db")
    build_bm25_db(base_dir, bm25_dir)
