"""
[v2] ETL 파이프라인 오케스트레이터
기존 disclosure_database.db는 절대 건드리지 않고, v2/disclosure_database_v2.db
를 새로 만든다. load_manifest.py(마스터 테이블)는 원본 그대로 재사용한다
(이 부분은 파싱 버그 없이 항상 정상 동작했음).
"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # 원본 load_manifest.py 재사용

from init_db_v2 import init_db_v2
from load_manifest import load_manifest
from build_exchange_v2 import build_exchange_v2
from build_major_v2 import build_major_v2
from build_holding_v2 import build_holding_v2
from build_periodic_v2 import build_periodic_v2
from common import get_corpus_base


def main():
    print("=" * 70)
    print("   DART DISCLOSURE SQLITE DATABASE ETL PIPELINE BUILDER (v2)   ")
    print("=" * 70)

    start_time = time.time()
    corpus_base = get_corpus_base()
    here = os.path.dirname(os.path.abspath(__file__))
    db_file = os.path.join(here, "disclosure_database_v2.db")
    manifest_file = os.path.join(corpus_base, "manifest.jsonl")

    init_db_v2(db_file)
    load_manifest(db_file, manifest_file)
    build_exchange_v2(db_file, corpus_base)
    build_major_v2(db_file, corpus_base)
    build_holding_v2(db_file, corpus_base)
    build_periodic_v2(db_file, corpus_base)

    elapsed = time.time() - start_time
    print("=" * 70)
    print(f"  V2 ETL PIPELINE COMPLETED IN {elapsed:.2f} SECONDS!")
    print(f"  SQLite Database Location: {db_file}")
    print("=" * 70)


if __name__ == "__main__":
    main()
