import os
import re
import sqlite3
import pickle
import json
import csv
import torch
import numpy as np
from typing import List, Dict, Any, Optional, Union

import chromadb
from sentence_transformers import SentenceTransformer, CrossEncoder
from kiwipiepy import Kiwi

# 금융/공시 불용어 집합
FINANCIAL_VERB_STOPWORDS = {
    "하다", "있다", "되다", "따르다", "통하다", "대하다", "위하다", "보다",
    "때문", "경우", "해당", "이에", "관련", "대하여", "따른", "위한", "통한",
    "등", "및", "사항", "내용", "관한", "이", "그", "저", "것"
}

# DART 표준 계정과목 사전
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

def load_known_doc_type_terms(db_path: str) -> set:
    """
    answerability_check.py의 사전점검이 "코퍼스에 없는 개념"으로 오판(DECLINE)하지 않도록,
    DB에 실제로 존재하는 공시 유형 이름을 서버 기동 시 한 번 읽어와 known_terms에 합류시킨다.
    (실측 버그: DOC_TYPE_KEYWORDS가 손으로 관리하는 하드코딩 목록이라 "투자판단관련주요경영사항"
    처럼 실제 존재하는 doc_subtype이 빠져 있어 정당한 질의가 사전 거부됐다.) universe_corps와
    동일하게 서버 프로세스 생애주기 동안 한 번만 로드하고, DB가 나중에 재빌드되면 서버 재시작
    시점에 갱신된다(운영 중 실시간 반영은 하지 않음 - 이 프로젝트의 DB 교체가 항상 서버 재시작을
    동반하는 워크플로우라 이 정도 주기로 충분하다).
    """
    terms = set()
    if not os.path.exists(db_path):
        return terms
    try:
        conn = sqlite3.connect(db_path)
        cur = conn.cursor()
        cur.execute("SELECT DISTINCT doc_subtype FROM disclosures WHERE doc_subtype IS NOT NULL AND doc_subtype != ''")
        for (subtype,) in cur.fetchall():
            terms.add(subtype)
        # major 그룹은 doc_subtype이 비어있고 report_nm의 괄호 안에 유형명이 담겨있다
        # (예: "주요사항보고서(자기주식취득결정)" -> "자기주식취득결정").
        cur.execute("SELECT DISTINCT report_nm FROM disclosures WHERE doc_group = 'major'")
        for (report_nm,) in cur.fetchall():
            for m in re.findall(r'\(([^()]+)\)', report_nm or ""):
                if m:
                    terms.add(m)
        conn.close()
    except Exception as e:
        print(f"[HybridRetriever] known_doc_type_terms 로드 예외: {e}")
    return terms


def load_universe_corp_names(base_dir: str) -> set:
    corp_names = set()
    universe_path = os.path.join(base_dir, "universe.csv")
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
    return corp_names

class CompactBM25:
    """
    NumPy 기반 초고속 & 초경량 BM25Okapi 엔진
    """
    def __init__(self, k1: float = 1.5, b: float = 0.75, epsilon: float = 0.25):
        self.k1 = k1
        self.b = b
        self.epsilon = epsilon
        self.corpus_size = 0
        self.avgdl = 0.0
        self.doc_len = None
        self.vocab = {}
        self.idf = None
        self.inv_index_doc_ids = []
        self.inv_index_tfs = []

    def get_scores(self, query_tokens: list) -> np.ndarray:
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

class HybridRetriever:
    """
    정예 공시 청크(1,200자) 직결 Dense (ko-sroberta / BGE-M3) + Sparse (Kiwi BM25) 하이브리드 검색기
    - ChromaDB (Dense) + Kiwi BM25 (Sparse) ➔ RRF 순위 융합 ➔ SQLite 원문 10ms 즉시 인출
    """
    def __init__(self, base_dir: str, embedding_model: str = "jhgan/ko-sroberta-multitask"):
        self.base_dir = base_dir
        
        # 1. DB 디렉터리 경로 자동 감지 (db_chunks 우선 탐색)
        chunks_db_dir = os.path.join(base_dir, "db_chunks")
        if os.path.exists(os.path.join(chunks_db_dir, "dart_chunks.db")):
            self.sqlite_db_path = os.path.join(chunks_db_dir, "dart_chunks.db")
            if os.path.exists(os.path.join(chunks_db_dir, "chroma_db_kosroberta")):
                self.chroma_dir = os.path.join(chunks_db_dir, "chroma_db_kosroberta")
            else:
                self.chroma_dir = os.path.join(chunks_db_dir, "chroma_db")
            self.bm25_dir = os.path.join(chunks_db_dir, "bm25_db")
        else:
            # 폴백: db_parent_child 탐색
            legacy_dir = os.path.join(base_dir, "db_parent_child")
            self.sqlite_db_path = os.path.join(legacy_dir, "parent_chunks.db") if os.path.exists(os.path.join(legacy_dir, "parent_chunks.db")) else os.path.join(base_dir, "parent_chunks.db")
            self.chroma_dir = os.path.join(base_dir, "chroma_db")
            self.bm25_dir = os.path.join(legacy_dir, "bm25_db") if os.path.exists(os.path.join(legacy_dir, "bm25_db")) else os.path.join(base_dir, "bm25_db")

        self.embedding_model_name = embedding_model

        # 2. 하드웨어 가속 감지 (CUDA GPU 우선, CPU 환경은 OS/웹서버용 1코어 제외 MAX-1 스레드 동적 할당)
        if torch.cuda.is_available():
            self.device = "cuda"
        else:
            self.device = "cpu"
            avail_cpus = os.cpu_count() or 2
            optimal_threads = max(1, avail_cpus - 1)
            torch.set_num_threads(optimal_threads)
            print(f"[Hardware] CPU 모드 가동: 전체 {avail_cpus}코어 중 {optimal_threads}스레드 할당 (웹서버/OS용 1코어 보존)")

        # 3. Dense 임베딩 모델 로드
        print(f"[1/4] {self.embedding_model_name} Dense Embedding 모델 로딩 중 [{self.device}]...")
        model_kwargs = {"torch_dtype": torch.float16} if self.device == "cuda" else None
        self.dense_model = SentenceTransformer(self.embedding_model_name, device=self.device, model_kwargs=model_kwargs)

        # 4. ChromaDB Vector Store 연결
        print("[2/4] ChromaDB Client 연결 중...")
        self.chroma_client = chromadb.PersistentClient(path=self.chroma_dir)
        collection_name = "dart_chunks_kosroberta" if "ko-sroberta" in self.embedding_model_name else "dart_chunks"
        try:
            self.collection = self.chroma_client.get_collection(name=collection_name)
        except Exception:
            try:
                self.collection = self.chroma_client.get_collection(name="dart_chunks")
            except Exception:
                self.collection = self.chroma_client.get_or_create_collection(name=collection_name)

        # 5. Kiwi 형태소 분석기 및 사용자 사전 로드
        print("[3/4] Kiwi 형태소 분석기 & 사용자 사전 로딩 중...")
        self.kiwi = Kiwi()
        corp_names = load_universe_corp_names(self.base_dir)
        for cname in corp_names:
            if len(cname) >= 2:
                self.kiwi.add_user_word(cname, "NNP", score=10.0)
        for term in DART_FINANCIAL_TERMS:
            self.kiwi.add_user_word(term, "NNG", score=10.0)

        # 6. BM25 Sparse Index 로드 (Pickle 네임스페이스 자동 바인딩)
        class BM25Unpickler(pickle.Unpickler):
            def find_class(self, module, name):
                if name == 'CompactBM25':
                    return CompactBM25
                return super().find_class(module, name)

        with open(os.path.join(self.bm25_dir, "bm25_index.pkl"), 'rb') as f:
            self.bm25 = BM25Unpickler(f).load()
        with open(os.path.join(self.bm25_dir, "bm25_metadata.pkl"), 'rb') as f:
            self.bm25_metadata = pickle.load(f)

        # 6-2. 기업별 BM25 인덱스 매핑 사전 구축 (0.001초 초고속 필터링용)
        self.corp_to_bm25_indices = {}
        self.corp_code_to_name = {}
        self.corp_name_to_code = {}
        for idx, item in enumerate(self.bm25_metadata):
            cname = item.get("corp_name")
            ccode = item.get("corp_code")
            if cname:
                if cname not in self.corp_to_bm25_indices:
                    self.corp_to_bm25_indices[cname] = []
                self.corp_to_bm25_indices[cname].append(idx)
                if ccode:
                    self.corp_code_to_name[ccode] = cname
                    self.corp_name_to_code[cname] = ccode
        for cname in self.corp_to_bm25_indices:
            self.corp_to_bm25_indices[cname] = np.array(self.corp_to_bm25_indices[cname], dtype=np.int32)

        # 6-3. 기재정정 공시(is_correction=1) rcept_no 세트 O(1) 인메모리 로드 (가드레일 7번 최우선 보장)
        self.correction_rcept_nos = set()
        candidate_db_paths = [
            os.path.join(chunks_db_dir, "disclosure_database.db"),
            os.path.join(chunks_db_dir, "disclosure_fastpath.db"),
            os.path.join(base_dir, "db_chunks", "disclosure_database.db"),
            os.path.join(base_dir, "db_chunks", "disclosure_fastpath.db")
        ]
        for cdb in candidate_db_paths:
            if os.path.exists(cdb):
                try:
                    meta_conn = sqlite3.connect(cdb)
                    meta_cur = meta_conn.cursor()
                    meta_cur.execute("SELECT rcept_no FROM disclosures WHERE is_correction = 1")
                    self.correction_rcept_nos = set(r[0] for r in meta_cur.fetchall())
                    meta_conn.close()
                    if self.correction_rcept_nos:
                        print(f"[Hybrid Retriever] 기재정정 공시 {len(self.correction_rcept_nos):,}건 O(1) 인덱스 적재 완료.")
                        break
                except Exception:
                    pass

        # 7. BGE Cross-Encoder Reranker 로드 (MPS 동기화 병목 우회 및 max_length=384 균형 최적화)
        self.reranker_device = "cuda" if torch.cuda.is_available() else "cpu"
            
        self.reranker_model_name = "BAAI/bge-reranker-v2-m3"
        print(f"[4/4] {self.reranker_model_name} Cross-Encoder Reranker 로딩 중 [{self.reranker_device}]...")
        try:
            self.reranker = CrossEncoder(
                self.reranker_model_name,
                max_length=384,
                device=self.reranker_device
            )
            print("[Reranker] BGE Reranker 가동 준비 완료 (384-token 정밀 채점).")
        except Exception as e:
            print(f"[Reranker] 모델 로딩 생략({e}) -> RRF 순위 모드로 폴백 운영")
            self.reranker = None

        print("[Hybrid Retriever & Reranker] 전체 엔진 준비 완료.")

    def _tokenize_query(self, query_text: str) -> List[str]:
        """질의문 형태소 분석 및 품사 태그 연계 정밀 토큰화"""
        tokens = []
        for token in self.kiwi.tokenize(query_text):
            if token.tag == 'NNP':
                tokens.append(token.form)
                continue
            if token.tag == 'SN':
                tokens.append(token.form)
                continue
            if token.tag.startswith(('NN', 'NR', 'SL', 'XR', 'VV', 'VA')):
                if token.form not in FINANCIAL_VERB_STOPWORDS and len(token.form) > 1:
                    tokens.append(token.form)

        return tokens if tokens else query_text.split()

    def search_dense(self, query: str, corp_name: Optional[str] = None, corp_code: Optional[str] = None, doc_subtype: Optional[str] = None, section_hint: Optional[str] = None, rcept_no: Optional[str] = None, top_k: int = 20) -> List[Dict[str, Any]]:
        """
        ChromaDB Dense Vector 유사도 검색 (초고속 HNSW C++ 인덱스 + Python 인메모리 필터링)
        - ChromaDB 내부 where 필터의 13초 풀스캔 병목을 제거하고 0.2초 초고속 검색 수행
        - corp_code 및 section_hint 사전 필터링 지원
        - rcept_no가 주어지면(Fast-Path가 이미 정확한 문서를 특정한 doc_id 앵커링 질의) 전체
          코퍼스 유사도 검색 대신 그 접수번호 하나의 청크로만 범위를 좁혀 검색한다 - 이 경우
          결과 집합이 한 문서(수십 개 청크)뿐이라 where 필터 풀스캔 비용이 무시할 만하고,
          fetch_k 상위 100개 밖으로 밀려 아예 후보에서 빠지는 사고(Query Planner가 무관한 다른
          문서로 표류하는 문제의 근본 원인)를 원천 차단한다.
        """
        if corp_code and not corp_name:
            corp_name = self.corp_code_to_name.get(corp_code, corp_name)

        query_emb = self.dense_model.encode([query], normalize_embeddings=True).tolist()

        if rcept_no:
            results = self.collection.query(
                query_embeddings=query_emb,
                n_results=top_k,
                where={"rcept_no": rcept_no}
            )
            dense_hits = []
            if results and results["ids"] and results["ids"][0]:
                ids = results["ids"][0]
                metas = results["metadatas"][0] if results.get("metadatas") else [{}] * len(ids)
                dists = results["distances"][0] if results.get("distances") else [0.0] * len(ids)
                for rank, (c_id, meta, dist) in enumerate(zip(ids, metas, dists), start=1):
                    dense_hits.append({"chunk_id": c_id, "metadata": meta, "score": float(dist), "rank": rank})
            return dense_hits

        # 1. C++ HNSW 고속 글로벌 인덱스 검색 (0.2초 내 상위 후보 인출)
        fetch_k = min(top_k * 4 if (corp_name or corp_code) else top_k, 100)
        results = self.collection.query(
            query_embeddings=query_emb,
            n_results=fetch_k
        )

        unfiltered_hits = []
        subtype_hits = []
        if results and results["ids"]:
            ids = results["ids"][0]
            metas = results["metadatas"][0] if results.get("metadatas") else [{}] * len(ids)
            dists = results["distances"][0] if results.get("distances") else [0.0] * len(ids)

            for c_id, meta, dist in zip(ids, metas, dists):
                if corp_name and meta.get("corp_name") != corp_name:
                    continue
                if corp_code and meta.get("corp_code") != corp_code:
                    continue
                # section_hint 하드 필터 제거: 탈락시키지 않고 RRF 단계에서 +0.05 소프트 가점으로 우대
                hit = {"chunk_id": c_id, "metadata": meta, "score": float(dist)}
                unfiltered_hits.append(hit)
                if doc_subtype and meta.get("doc_subtype") == doc_subtype:
                    subtype_hits.append(hit)

        # doc_subtype 사전 필터링 (search_sparse와 동일한 정책): 지정된 세부유형과 일치하는
        # 청크가 실제로 있으면 그것만 쓰고, 하나도 없으면 안전하게 필터 없이 폴백한다.
        # (실측 버그: '사업보고서'로 doc_subtype=annual 힌트를 줬는데 이 필터가 원래 아예
        # 적용 안 돼 있어서, 의미상 더 유사한 분기보고서 청크가 그대로 상위를 차지했었음)
        chosen = subtype_hits if (doc_subtype and subtype_hits) else unfiltered_hits
        dense_hits = []
        for hit in chosen[:top_k]:
            dense_hits.append({**hit, "rank": len(dense_hits) + 1})
        return dense_hits

    def search_sparse(self, query: str, corp_name: Optional[str] = None, corp_code: Optional[str] = None, doc_subtype: Optional[str] = None, section_hint: Optional[str] = None, rcept_no: Optional[str] = None, top_k: int = 20) -> List[Dict[str, Any]]:
        """
        Kiwi + BM25Okapi Sparse 키워드 검색 (기업별 인덱스 매핑을 통한 0.001초 초고속 조회)
        - corp_code 및 doc_subtype 사전 필터링 지원
        - rcept_no가 주어지면 search_dense와 동일하게 그 접수번호 하나의 청크로만 범위를 좁힌다.
        """
        if corp_code and not corp_name:
            corp_name = self.corp_code_to_name.get(corp_code, corp_name)

        query_tokens = self._tokenize_query(query)
        scores = self.bm25.get_scores(query_tokens)

        if rcept_no:
            doc_indices = np.array(
                [i for i, m in enumerate(self.bm25_metadata) if m.get("rcept_no") == rcept_no],
                dtype=np.int32
            )
            if len(doc_indices) == 0:
                return []
            doc_scores = scores[doc_indices]
            order = np.argsort(-doc_scores)[:top_k]
            sparse_hits = []
            for rank, idx in enumerate(doc_indices[order], start=1):
                item = self.bm25_metadata[idx]
                c_id = item.get("chunk_id") or item.get("parent_id") or item.get("id")
                sparse_hits.append({
                    "chunk_id": c_id,
                    "metadata": item if "chunk_id" in item else item.get("metadata", {}),
                    "score": float(scores[idx]),
                    "rank": rank
                })
            return sparse_hits

        # 1. 특정 기업명 필터가 있는 경우: 사전 인덱스 매핑으로 0.001초 초고속 추출
        if corp_name and corp_name in self.corp_to_bm25_indices:
            corp_indices = self.corp_to_bm25_indices[corp_name]

            # 1-1. doc_subtype 사전 필터링 (결과가 0개면 안전하게 corp_name 필터만으로 폴백)
            if doc_subtype:
                subtype_filtered = np.array(
                    [i for i in corp_indices if self.bm25_metadata[i].get("doc_subtype") == doc_subtype],
                    dtype=np.int32
                )
                if len(subtype_filtered) > 0:
                    corp_indices = subtype_filtered

            # 1-2. section_hint 소프트 가점 반영 (비해당 청크를 강제 탈락시키지 않고 15% 가산)
            sub_scores = scores[corp_indices].copy()
            if section_hint:
                is_hint = np.array([section_hint in (self.bm25_metadata[i].get("section_path") or "") for i in corp_indices], dtype=bool)
                if np.any(is_hint):
                    sub_scores[is_hint] *= 1.15
            valid_mask = sub_scores > 0
            if not np.any(valid_mask):
                return []

            valid_corp_indices = corp_indices[valid_mask]
            valid_sub_scores = sub_scores[valid_mask]

            top_order = np.argsort(-valid_sub_scores)[:top_k]
            sorted_indices = valid_corp_indices[top_order]
        else:
            # 2. 글로벌 검색인 경우
            scored_indices = np.where(scores > 0)[0]
            if len(scored_indices) == 0:
                return []
            sorted_indices = scored_indices[np.argsort(-scores[scored_indices])][:top_k]
        
        sparse_hits = []
        for rank, idx in enumerate(sorted_indices, start=1):
            item = self.bm25_metadata[idx]
            c_id = item.get("chunk_id") or item.get("parent_id") or item.get("id")
            sparse_hits.append({
                "chunk_id": c_id,
                "metadata": item if "chunk_id" in item else item.get("metadata", {}),
                "score": float(scores[idx]),
                "rank": rank
            })
        return sparse_hits

    def rrf_fusion(self, dense_hits: List[Dict], sparse_hits: List[Dict], rrf_k: int = 60) -> List[Dict]:
        """RRF (Reciprocal Rank Fusion) 순위 기반 융합 알고리즘"""
        rrf_scores = {}
        chunk_info_map = {}

        for item in dense_hits:
            c_id = item["chunk_id"]
            rank = item["rank"]
            rrf_scores[c_id] = rrf_scores.get(c_id, 0.0) + (1.0 / (rrf_k + rank))
            chunk_info_map[c_id] = item

        for item in sparse_hits:
            c_id = item["chunk_id"]
            rank = item["rank"]
            rrf_scores[c_id] = rrf_scores.get(c_id, 0.0) + (1.0 / (rrf_k + rank))
            if c_id not in chunk_info_map:
                chunk_info_map[c_id] = item

        sorted_chunk_ids = sorted(rrf_scores.keys(), key=lambda cid: rrf_scores[cid], reverse=True)

        fused_results = []
        for cid in sorted_chunk_ids:
            info = chunk_info_map[cid]
            info["rrf_score"] = rrf_scores[cid]
            fused_results.append(info)

        return fused_results

    def _detect_consolidation_basis(self, cursor, table_name: str, rcept_no: str, chunk_index: int, full_text: str) -> Optional[str]:
        """
        요약재무정보 청크가 '가. 요약연결재무정보'와 '나. 요약별도재무정보' 중 어느 쪽인지 판별.
        - 표 헤더가 있는 청크는 자기 텍스트에서 바로 판별 가능
        - 숫자만 이어지는 연속 청크는 헤더가 없으므로, 같은 공시(rcept_no) 내 직전 청크들을 역추적해
          가장 가까운 '가./나.' 헤더를 찾는다 (연결이 항상 별도보다 먼저 나오는 DART 표준 목차 순서 이용)
        """
        if "요약연결재무정보" in full_text or "연결재무제표" in full_text[:80]:
            return "연결"
        if "요약별도재무정보" in full_text or "요약개별재무정보" in full_text:
            return "별도"
        cursor.execute(f"""
            SELECT full_text FROM {table_name}
            WHERE rcept_no = ? AND chunk_index < ?
            ORDER BY chunk_index DESC LIMIT 5
        """, (rcept_no, chunk_index))
        for (prev_text,) in cursor.fetchall():
            if "요약연결재무정보" in prev_text:
                return "연결"
            if "요약별도재무정보" in prev_text or "요약개별재무정보" in prev_text:
                return "별도"
        return None

    def restore_chunks(
        self,
        fused_hits: List[Dict],
        max_chunks: int = 6,
        target_year: Optional[Union[int, List[int]]] = None,
        doc_group: Optional[str] = None,
        doc_subtype: Optional[str] = None,
        section_hint: Optional[str] = None,
        consolidation_hint: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        """
        검색된 chunk_id를 바탕으로 SQLite DB에서 1,200자 원문 인출 및 6대 메타데이터 가중치 부여
        - 시점 안전 윈도우: target_year 질의 시 익년 4월까지의 사업보고서 매핑 지원 (다개년 지원)
        - 공시 대분류 라우팅: periodic(정기), exchange(수시), holding(지분) 우선순위 부여
        - 세부 공시 유형(doc_subtype): 계약해지, 계약체결, 시설투자 등 세밀한 가점(+0.04) 및 반대 유형 감점(-0.03)
        - 기재정정(is_correction): 정정공시 최우선 가점(+0.03) 및 타이브레이커 보장
        - 목차(section_path) 라우팅: doc_group보다 세밀한 목차 우대
        - 연결/별도 라우팅: '요약재무정보' 내 연결/별도 기준 분별
        """
        conn = sqlite3.connect(self.sqlite_db_path)
        cursor = conn.cursor()

        seen_chunks = set()
        all_candidates = []

        # 테이블명 동적 확인 (dart_chunks 또는 parent_chunks)
        table_name = "dart_chunks"
        try:
            cursor.execute("SELECT 1 FROM dart_chunks LIMIT 1")
        except Exception:
            table_name = "parent_chunks"

        id_col = "chunk_id" if table_name == "dart_chunks" else "parent_id"

        # 시점 윈도우 계산 (target_year=2023 -> 2023.01.01 ~ 2024.04.30, target_years=[2023, 2024] -> 2023.01.01 ~ 2025.04.30)
        if isinstance(target_year, list) and target_year:
            min_y = min(target_year)
            max_y = max(target_year)
            min_dt = min_y * 10000 + 101
            max_dt = (max_y + 1) * 10000 + 430
        elif isinstance(target_year, int):
            min_dt = target_year * 10000 + 101
            max_dt = (target_year + 1) * 10000 + 430
        else:
            min_dt, max_dt = None, None

        for hit in fused_hits:
            c_id = hit["chunk_id"]
            if not c_id or c_id in seen_chunks:
                continue

            cursor.execute(f"""
                SELECT {id_col}, rcept_no, corp_name, doc_group, doc_subtype, section_path, rcept_dt, chunk_index, full_text, char_length
                FROM {table_name} WHERE {id_col} = ?
            """, (c_id,))
            row = cursor.fetchone()

            if row:
                seen_chunks.add(c_id)
                rcept_dt_val = int(row[6]) if row[6] is not None else 0
                doc_grp_val = row[3]
                chunk_subtype_val = row[4]
                rcept_no_val = str(row[1]) if row[1] is not None else ""
                
                # 메타데이터 가중치 계산 (Soft Boosting)
                score = hit.get("rrf_score", 0.0)

                # 1. 기재정정 공시(is_correction=1) 가점 (+0.03)
                is_correction_val = (rcept_no_val in self.correction_rcept_nos) if rcept_no_val else False
                if is_correction_val:
                    score += 0.03

                # 2. 시점 윈도우 일치 보너스 (+0.02)
                if min_dt and max_dt and (min_dt <= rcept_dt_val <= max_dt):
                    score += 0.02

                # 3. 공시 대분류 일치 보너스 (+0.01)
                if doc_group and doc_grp_val == doc_group:
                    score += 0.01

                # 4. 세부 공시 유형(doc_subtype) 가점(+0.04) 및 반대 유형 감점(-0.03)
                if doc_subtype:
                    if chunk_subtype_val == doc_subtype:
                        score += 0.04
                    elif doc_subtype == "단일판매공급계약해지" and chunk_subtype_val == "단일판매공급계약체결":
                        score -= 0.03
                    elif doc_subtype == "단일판매공급계약체결" and chunk_subtype_val == "단일판매공급계약해지":
                        score -= 0.03

                # 5. 목차(section_path) 일치 보너스 (+0.05)
                section_path_val = row[5] or ""
                if section_hint and section_hint in section_path_val:
                    score += 0.05

                # 6. 연결/별도 일치 보너스/감점
                consolidation_basis = None
                if consolidation_hint and "요약재무정보" in section_path_val:
                    consolidation_basis = self._detect_consolidation_basis(cursor, table_name, row[1], row[7], row[8])
                    if consolidation_basis == consolidation_hint:
                        score += 0.03
                    elif consolidation_basis is not None:
                        score -= 0.03

                all_candidates.append({
                    "chunk_id": row[0],
                    "rcept_no": row[1],
                    "corp_name": row[2],
                    "doc_group": row[3],
                    "doc_subtype": row[4],
                    "section_path": row[5],
                    "rcept_dt": rcept_dt_val,
                    "chunk_index": row[7],
                    "full_text": row[8],
                    "char_length": row[9],
                    "rrf_score": score,
                    "raw_rrf": hit.get("rrf_score", 0.0),
                    "consolidation_basis": consolidation_basis,
                    "is_correction": is_correction_val
                })

        conn.close()

        # 복합 점수(가중치 반영 RRF + 기재정정 여부 + 최신 일자) 기준 정렬 후 상위 후보 반환
        sorted_candidates = sorted(
            all_candidates, 
            key=lambda x: (x["rrf_score"], 1 if x.get("is_correction") else 0, x["rcept_dt"]), 
            reverse=True
        )
        return sorted_candidates[:max_chunks]

    def expand_chunk_window(self, chunk: Dict[str, Any], window_size: int = 1) -> Dict[str, Any]:
        """
        [인접 청크 문맥 선택적 확장 (Window Expansion)]
        - Reranker 1위 최상위 청크에 한해 동일 공시(rcept_no) 내 앞뒤 인접 청크(chunk_index ± window_size)를 병합
        - 대형 표, 주석, 분절된 본문의 연속성을 완벽 복원
        """
        rcept_no = chunk.get("rcept_no")
        center_idx = chunk.get("chunk_index")
        
        if rcept_no is None or center_idx is None:
            return chunk

        min_idx = max(0, center_idx - window_size)
        max_idx = center_idx + window_size

        conn = sqlite3.connect(self.sqlite_db_path)
        cursor = conn.cursor()
        
        cursor.execute("""
            SELECT chunk_index, section_path, full_text
            FROM dart_chunks
            WHERE rcept_no = ? AND chunk_index BETWEEN ? AND ?
            ORDER BY chunk_index ASC
        """, (rcept_no, min_idx, max_idx))
        
        rows = cursor.fetchall()
        conn.close()

        if len(rows) <= 1:
            return chunk

        merged_texts = [r[2] for r in rows if r[2]]
        expanded_full_text = "\n\n".join(merged_texts)

        expanded_chunk = dict(chunk)
        expanded_chunk["full_text"] = expanded_full_text
        expanded_chunk["char_length"] = len(expanded_full_text)
        expanded_chunk["expanded_window"] = len(rows)
        return expanded_chunk

    @staticmethod
    def _year_match_bonus(chunk: Dict[str, Any], target_year: Optional[Union[int, List[int]]]) -> int:
        """
        타이브레이커용 "요청 연도 일치" 플래그. rerank_score가 반올림 후 동점이 나면(사업보고서
        연도별 "사업의 개요" 같은 보일러플레이트 문장은 해가 바뀌어도 표현이 거의 같아 실제로
        자주 동점난다) rcept_dt DESC만으로 타이브레이크하던 기존 로직이 사용자가 명시적으로
        지정한 과거 연도(예: "2023년 사업보고서")를 무시하고 무조건 최신 문서를 골라버리는 사고가
        실측 확인됐다(예: "2023년과 2024년 사업보고서 비교" 질의의 2023년 서브질의가 2024년치
        annual 보고서를 반환). 사업보고서는 익년 3월경 제출되므로 rcept_dt의 연도 또는 그 전년도
        중 하나가 target_year와 맞으면 우선순위를 준다.
        """
        if not target_year:
            return 0
        years = target_year if isinstance(target_year, list) else [target_year]
        dt_str = str(chunk.get("rcept_dt", ""))
        if len(dt_str) < 4 or not dt_str[:4].isdigit():
            return 0
        rcept_year = int(dt_str[:4])
        return 1 if any(y in (rcept_year, rcept_year - 1) for y in years) else 0

    def rerank(self, query: str, candidate_chunks: List[Dict[str, Any]], top_k: int = 2, target_year: Optional[Union[int, List[int]]] = None) -> List[Dict[str, Any]]:
        """
        [2단계 정밀 심층 채점] BGE-Reranker (Cross-Encoder) 기반 재순위화
        - 질문과 청크를 한 쌍으로 묶어 Cross-Attention 점수 계산
        - 기재정정(is_correction) 및 공시 제출일자(rcept_dt) 타이브레이커를 적용하여 최신 정정공시 최우선 보장
        - target_year가 주어지면 rerank_score 동점 시 "요청 연도와 실제 맞는 문서"를 "무조건 최신
          문서"보다 우선한다 (과거 연도를 콕 집어 물었는데 최신 문서로 대체되는 사고 방지)
        - 최종 선정된 Top 청크들에 대해 인접 청크 자동 확장(Window Expansion) 적용
        """
        if not candidate_chunks:
            return []
        if not self.reranker:
            # Reranker 미사용 시에도 기재정정 및 최신 일자(rcept_dt DESC) 우선 정렬
            selected = sorted(candidate_chunks, key=lambda x: (x.get("rrf_score", 0.0), self._year_match_bonus(x, target_year), 1 if x.get("is_correction") else 0, x.get("rcept_dt", 0)), reverse=True)[:top_k]
            expanded = []
            for idx, c in enumerate(selected):
                if idx == 0:
                    expanded.append(self.expand_chunk_window(c, window_size=1))
                else:
                    expanded.append(c)
            return expanded

        # [질문, 청크 공시명+일자+목차+본문] 쌍 구성 (최대 512 토큰 정밀 평가)
        pairs = []
        for c in candidate_chunks:
            dt_str = str(c.get("rcept_dt", ""))
            dt_fmt = f"{dt_str[:4]}.{dt_str[4:6]}.{dt_str[6:]}" if len(dt_str) == 8 else dt_str
            doc_type = c.get("doc_subtype", "")
            text_snippet = f"[{doc_type} ({dt_fmt}) | {c.get('section_path', '')}] {c.get('full_text', '')}"
            pairs.append([query, text_snippet])

        try:
            with torch.inference_mode():
                rerank_batch = 8 if self.reranker_device == "cuda" else 4
                scores = self.reranker.predict(pairs, batch_size=rerank_batch, show_progress_bar=False)
            for idx, score in enumerate(scores):
                candidate_chunks[idx]["rerank_score"] = float(score)

            # Reranker 점수(소수점 3자리 반올림) + 요청 연도 일치 + 기재정정 우선(is_correction) +
            # 최신 공시일자(rcept_dt DESC) 기준 내림차순 복합 정렬
            reranked_chunks = sorted(
                candidate_chunks,
                key=lambda x: (round(x.get("rerank_score", 0.0), 3), self._year_match_bonus(x, target_year), 1 if x.get("is_correction") else 0, x.get("rcept_dt", 0)),
                reverse=True
            )[:top_k]

            # Top-1 최상위 청크에 대해서만 선택적 인접 문맥 확장 적용 (속도 대폭 향상 및 토큰 압축)
            expanded_results = []
            for idx, c in enumerate(reranked_chunks):
                if idx == 0:
                    expanded_results.append(self.expand_chunk_window(c, window_size=1))
                else:
                    expanded_results.append(c)
            return expanded_results
        except Exception as e:
            print(f"[Reranker] 채점 중 예외 발생({e}) -> RRF 및 기재정정/최신일자 순위 반환")
            selected = sorted(candidate_chunks, key=lambda x: (x.get("rrf_score", 0.0), self._year_match_bonus(x, target_year), 1 if x.get("is_correction") else 0, x.get("rcept_dt", 0)), reverse=True)[:top_k]
            expanded = []
            for idx, c in enumerate(selected):
                if idx == 0:
                    expanded.append(self.expand_chunk_window(c, window_size=1))
                else:
                    expanded.append(c)
            return expanded

    def retrieve_hybrid(
        self,
        query: str,
        corp_name: Optional[str] = None,
        corp_code: Optional[str] = None,
        target_year: Optional[Union[int, List[int]]] = None,
        doc_group: Optional[str] = None,
        doc_subtype: Optional[str] = None,
        section_hint: Optional[str] = None,
        consolidation_hint: Optional[str] = None,
        rcept_no: Optional[str] = None,
        top_k: int = 20,
        max_chunks: int = 2
    ) -> List[Dict[str, Any]]:
        """
        [8대 메타데이터 필터링 탑재 3-Stage RAG 파이프라인]
        1. 기업 식별: corp_name 및 corp_code 기반 Hard Pre-filtering (사명변경/별칭 정규화 완료)
        2. 시점 윈도우: target_year 기준 익년 4월까지의 사업보고서 안전 매핑 (Temporal Soft Boosting)
        3. 공시 대분류: periodic(정기) / exchange(수시) / holding(지분) 라우팅
        4. 세부 공시 유형(doc_subtype): 계약해지, 계약체결, 시설투자 등 세부 유형 가점(+0.04)/감점(-0.03)
        5. 기재정정(is_correction): 정정공시 최우선 가점(+0.03) 및 타이브레이커 보장
        6. 목차(section_path): 같은 사업보고서 내에서도 질의 의도와 맞는 세부 목차 우대
        7. 연결/별도: 요약재무정보 내 연결·별도 표를 구분해 질의 의도(기본값 연결)에 맞는 쪽 우대
        8. 최신 정정본: (rerank_score, is_correction, rcept_dt) 3단계 타이브레이커
        """
        # 1단계: 1차 하이브리드 고속 검색 (corp_name + corp_code + doc_subtype + section_hint 사전 필터링)
        # rcept_no가 주어지면(doc_id 앵커링) 그 문서 하나로 검색 범위를 좁힌다 - Fast-Path가 이미
        # 정확한 문서를 특정한 뒤, 그 문서 안의 세부내역(다단 병합헤더 표 등)만 찾으면 되는 경우.
        dense_hits = self.search_dense(query, corp_name=corp_name, corp_code=corp_code, doc_subtype=doc_subtype, section_hint=section_hint, rcept_no=rcept_no, top_k=top_k)
        sparse_hits = self.search_sparse(query, corp_name=corp_name, corp_code=corp_code, doc_subtype=doc_subtype, section_hint=section_hint, rcept_no=rcept_no, top_k=top_k)

        # 2단계: RRF 융합 및 메타데이터 가중치 반영 Top-6 정예 후보 복원
        fused_hits = self.rrf_fusion(dense_hits, sparse_hits, rrf_k=60)
        candidate_results = self.restore_chunks(
            fused_hits=fused_hits,
            max_chunks=6,
            target_year=target_year,
            doc_group=doc_group,
            doc_subtype=doc_subtype,
            section_hint=section_hint,
            consolidation_hint=consolidation_hint
        )

        # target_year 하드 필터 (있으면 그것만, 없으면 안전 폴백): 사업보고서의 "사업의 개요"처럼
        # 해가 바뀌어도 문구가 거의 비슷한 보일러플레이트 섹션은, Cross-Encoder가 순수 텍스트
        # 관련도만으로 채점하면서 실제로는 무관하게 더 최신 연도 문서를 더 높은 점수로 매기는
        # 경우가 실측으로 확인됐다(예: "2023년 사업보고서" 질의가 2025년 보고서를 반환). 점수
        # 동점 타이브레이커만으로는 이 경우를 못 잡으므로, 후보 단계에서 아예 요청 연도와 맞는
        # 문서가 있으면 그것만 reranker에 넘긴다 - 없으면(코퍼스에 그 해 자료가 아예 없으면)
        # 안전하게 원래 후보 전체로 폴백한다.
        if target_year:
            year_matched = [c for c in candidate_results if self._year_match_bonus(c, target_year)]
            if year_matched:
                candidate_results = year_matched


        # 3단계: BGE-Reranker 정밀 재순위화 (기재정정/최신일자 타이브레이커 -> Top-2 확정, Top-1만 Window 확장)
        final_results = self.rerank(query=query, candidate_chunks=candidate_results, top_k=max_chunks, target_year=target_year)
        return final_results

if __name__ == "__main__":
    base_corpus_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    retriever = HybridRetriever(base_corpus_dir)
    
    test_query = "2024년 고려아연의 3분기 연결 매출액과 영업이익은 얼마인가?"
    print(f"\n[테스트 질의] {test_query}")
    results = retriever.retrieve_hybrid(test_query, top_k=20, max_chunks=3)

    for i, res in enumerate(results, 1):
        print(f"\n--- [Top {i} 검색 결과] (RRF Score: {res['rrf_score']:.4f}) ---")
        print(f"공시: [{res['corp_name']}] {res['doc_subtype']} ({res['rcept_dt']})")
        print(f"목차: {res['section_path']}")
        print(f"본문 미리보기 (총 {res['char_length']}자):\n{res['full_text'][:200]}...")
