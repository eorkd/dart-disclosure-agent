import os
import re
import json
import time
from multiprocessing import Pool, cpu_count
from tqdm import tqdm

def clean_markdown_noise(md_content: str) -> str:
    """마크다운 태그 노이즈 제거 및 줄바꿈 정규화"""
    clean = re.sub(r'</?(?:span|div|a|font|table|tr|td|th|tbody|thead)[^>]*>', '', md_content, flags=re.IGNORECASE)
    clean = re.sub(r'style="[^"]*"', '', clean, flags=re.IGNORECASE)
    clean = re.sub(r'width="[^"]*"', '', clean, flags=re.IGNORECASE)
    clean = re.sub(r'align="[^"]*"', '', clean, flags=re.IGNORECASE)
    clean = re.sub(r'valign="[^"]*"', '', clean, flags=re.IGNORECASE)
    clean = re.sub(r'colspan="[^"]*"', '', clean, flags=re.IGNORECASE)
    clean = re.sub(r'rowspan="[^"]*"', '', clean, flags=re.IGNORECASE)

    lines = clean.split('\n')
    cleaned_lines = []
    for line in lines:
        stripped = line.strip()
        if re.match(r'^[-\s*_]{4,}$', stripped):
            continue
        cleaned_lines.append(line)

    return "\n".join(cleaned_lines)

def split_text_into_blocks(text: str) -> list:
    """텍스트를 독립된 '마크다운 표' 블록과 '일반 텍스트' 블록들로 분리"""
    lines = text.split('\n')
    blocks = []
    current_table = []
    current_text = []

    for line in lines:
        l_str = line.strip()
        if l_str.startswith('|') and l_str.endswith('|'):
            if current_text:
                t_str = "\n".join(current_text).strip()
                if t_str:
                    blocks.append({"type": "text", "content": t_str})
                current_text = []
            current_table.append(line)
        else:
            if current_table:
                tbl_str = "\n".join(current_table).strip()
                if tbl_str:
                    blocks.append({"type": "table", "content": tbl_str})
                current_table = []
            current_text.append(line)

    if current_table:
        tbl_str = "\n".join(current_table).strip()
        if tbl_str:
            blocks.append({"type": "table", "content": tbl_str})
    if current_text:
        t_str = "\n".join(current_text).strip()
        if t_str:
            blocks.append({"type": "text", "content": t_str})

    return blocks

def force_slice_string(s: str, max_chars: int = 1200) -> list:
    """1,200자를 초과하는 단일 문자열을 안전하게 분할"""
    if len(s) <= max_chars:
        return [s]
    res = []
    for i in range(0, len(s), max_chars):
        res.append(s[i:i + max_chars])
    return res

def split_single_table(table_str: str, max_chars: int = 1200) -> list:
    """단일 대형 표를 컬럼 헤더 복제 기반으로 1,200자 이하 Row 단위 분할"""
    if len(table_str) <= max_chars:
        return [table_str]

    lines = table_str.split('\n')
    sep_idx = -1
    for i, line in enumerate(lines):
        if '---' in line:
            sep_idx = i
            break

    if sep_idx <= 0 or sep_idx >= len(lines) - 1:
        sub_lines = []
        cur_chunk = []
        cur_len = 0
        for l in lines:
            if len(l) > max_chars:
                if cur_chunk:
                    sub_lines.append("\n".join(cur_chunk))
                    cur_chunk = []
                    cur_len = 0
                sub_lines.extend(force_slice_string(l, max_chars))
            elif cur_len + len(l) + 1 > max_chars and cur_chunk:
                sub_lines.append("\n".join(cur_chunk))
                cur_chunk = [l]
                cur_len = len(l)
            else:
                cur_chunk.append(l)
                cur_len += len(l) + 1
        if cur_chunk:
            sub_lines.append("\n".join(cur_chunk))
        return sub_lines

    headers = lines[:sep_idx + 1]
    header_str = "\n".join(headers).strip()
    if len(header_str) > max_chars:
        header_str = header_str[:max_chars]

    data_rows = lines[sep_idx + 1:]
    sub_tables = []
    cur_rows = []
    cur_len = len(header_str)

    for row in data_rows:
        if len(row) > max_chars:
            if cur_rows:
                sub_tables.append(header_str + "\n" + "\n".join(cur_rows))
                cur_rows = []
                cur_len = len(header_str)
            for r_sub in force_slice_string(row, max(100, max_chars - len(header_str) - 2)):
                sub_tables.append(header_str + "\n" + r_sub)
            continue

        row_len = len(row) + 1
        if cur_len + row_len > max_chars and cur_rows:
            sub_tables.append(header_str + "\n" + "\n".join(cur_rows))
            cur_rows = [row]
            cur_len = len(header_str) + 1 + len(row)
        else:
            cur_rows.append(row)
            cur_len += row_len

    if cur_rows:
        sub_tables.append(header_str + "\n" + "\n".join(cur_rows))

    return sub_tables

def split_large_section_robust(section_path: str, full_text: str, max_chars: int = 1200) -> list:
    """초대형 섹션(다중 표, 거대 표, 긴 줄글)을 1,200자 이하로 완전 분할"""
    if len(full_text) <= max_chars:
        return [{"section_path": section_path, "full_text": full_text}]

    blocks = split_text_into_blocks(full_text)
    atomic_units = []

    for blk in blocks:
        if blk["type"] == "table":
            if len(blk["content"]) > max_chars:
                sub_tbls = split_single_table(blk["content"], max_chars=max_chars)
                atomic_units.extend(sub_tbls)
            else:
                atomic_units.append(blk["content"])
        else:
            t_content = blk["content"]
            if len(t_content) > max_chars:
                lines = t_content.split('\n')
                cur_t = []
                cur_len = 0
                for l in lines:
                    if len(l) > max_chars:
                        if cur_t:
                            atomic_units.append("\n".join(cur_t))
                            cur_t = []
                            cur_len = 0
                        atomic_units.extend(force_slice_string(l, max_chars))
                    elif cur_len + len(l) + 1 > max_chars and cur_t:
                        atomic_units.append("\n".join(cur_t))
                        cur_t = [l]
                        cur_len = len(l)
                    else:
                        cur_t.append(l)
                        cur_len += len(l) + 1
                if cur_t:
                    atomic_units.append("\n".join(cur_t))
            else:
                atomic_units.append(t_content)

    final_chunks = []
    cur_text = ""

    for unit in atomic_units:
        if not unit.strip():
            continue
        if len(unit) > max_chars:
            if cur_text:
                final_chunks.append({"section_path": section_path, "full_text": cur_text.strip()})
                cur_text = ""
            for u_sub in force_slice_string(unit, max_chars):
                final_chunks.append({"section_path": section_path, "full_text": u_sub.strip()})
            continue

        next_len = len(cur_text) + (2 if cur_text else 0) + len(unit)
        if next_len > max_chars and cur_text:
            final_chunks.append({
                "section_path": section_path,
                "full_text": cur_text.strip()
            })
            cur_text = unit
        else:
            cur_text += ("\n\n" + unit if cur_text else unit)

    if cur_text.strip():
        final_chunks.append({
            "section_path": section_path,
            "full_text": cur_text.strip()
        })

    return final_chunks

def chunk_markdown_text(md_content: str, max_chars: int = 1200) -> list:
    """
    공시 마크다운 정예 청킹 파이프라인 (상한선: 1,200자):
    1. Level 2 (##) 목차 단위 분할 최우선
    2. 1,200자 초과 시 Level 3 (###) 소목차 경계 분할
    3. 다중 표 및 거대 표, 긴 줄글에 대해 표 헤더 복제 기반 1,200자 완전 분할
    """
    clean_md = clean_markdown_noise(md_content)
    lines = clean_md.split('\n')

    # Step 1: 마크다운 헤더 기반 최소 블록 추출
    raw_blocks = []
    current_heading = "개요"
    current_h1 = ""
    current_h2 = ""
    current_block_lines = []
    current_level = 0

    header_pattern = re.compile(r'^(#{1,6})\s+(.+)$')

    for line in lines:
        match = header_pattern.match(line)
        if match:
            if current_block_lines:
                text_content = "\n".join(current_block_lines).strip()
                if text_content:
                    path_parts = [p for p in [current_h1, current_h2] if p]
                    path_str = " > ".join(path_parts) if path_parts else current_heading
                    raw_blocks.append({
                        "heading": current_heading,
                        "l1": current_h1,
                        "l2": current_h2,
                        "level": current_level,
                        "path_str": path_str,
                        "text": text_content
                    })
                current_block_lines = []

            h_marks, h_text = match.groups()
            current_level = len(h_marks)
            current_heading = h_text.strip()

            if current_level == 1:
                current_h1 = current_heading
                current_h2 = ""
            elif current_level == 2:
                current_h2 = current_heading

            current_block_lines.append(line)
        else:
            current_block_lines.append(line)

    if current_block_lines:
        text_content = "\n".join(current_block_lines).strip()
        if text_content:
            path_parts = [p for p in [current_h1, current_h2] if p]
            path_str = " > ".join(path_parts) if path_parts else current_heading
            raw_blocks.append({
                "heading": current_heading,
                "l1": current_h1,
                "l2": current_h2,
                "level": current_level,
                "path_str": path_str,
                "text": text_content
            })

    # Step 2: Level 2 단위 묶음
    l2_sections = []
    current_l2_key = None
    current_l2_blocks = []

    for blk in raw_blocks:
        if not blk["text"].strip():
            continue

        l2_key = (blk["l1"], blk["l2"])
        if blk["level"] in (1, 2) or l2_key != current_l2_key:
            if current_l2_blocks:
                l2_sections.append(current_l2_blocks)
            current_l2_blocks = [blk]
            current_l2_key = l2_key
        else:
            current_l2_blocks.append(blk)

    if current_l2_blocks:
        l2_sections.append(current_l2_blocks)

    # Step 3: Level 2 섹션별 1차 누적
    initial_chunks = []

    for sec_blocks in l2_sections:
        sec_text = "\n\n".join(b["text"] for b in sec_blocks).strip()
        
        if len(sec_text) <= max_chars:
            clean_check = re.sub(r'#+\s*', '', sec_text).strip()
            if len(clean_check) > 30:
                first_path = sec_blocks[0]["path_str"]
                initial_chunks.append({
                    "section_path": first_path,
                    "full_text": sec_text
                })
        else:
            acc_text = ""
            acc_path = sec_blocks[0]["path_str"]

            for b in sec_blocks:
                b_text = b["text"]
                if not b_text.strip():
                    continue

                next_len = len(acc_text) + (2 if acc_text else 0) + len(b_text)

                if acc_text and next_len > max_chars:
                    clean_check = re.sub(r'#+\s*', '', acc_text).strip()
                    if len(clean_check) > 30:
                        initial_chunks.append({
                            "section_path": acc_path,
                            "full_text": acc_text.strip()
                        })
                    acc_text = b_text
                    acc_path = b["path_str"]
                else:
                    if not acc_text:
                        acc_path = b["path_str"]
                    acc_text += ("\n\n" + b_text if acc_text else b_text)

            if acc_text.strip():
                clean_check = re.sub(r'#+\s*', '', acc_text).strip()
                if len(clean_check) > 30:
                    initial_chunks.append({
                        "section_path": acc_path,
                        "full_text": acc_text.strip()
                    })

    # Step 4: 1,200자를 초과하는 모든 대형 섹션에 대해 표 헤더 복제 완전 분할 적용
    final_chunks = []
    for p in initial_chunks:
        if len(p["full_text"]) > max_chars:
            splits = split_large_section_robust(p["section_path"], p["full_text"], max_chars=max_chars)
            final_chunks.extend(splits)
        else:
            final_chunks.append(p)

    return final_chunks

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

def process_single_file(args):
    """단일 마크다운 파일을 읽어 1,200자 정예 청크 JSON 생성"""
    md_path, out_path, rel_dir, fname, meta = args

    try:
        with open(md_path, "r", encoding="utf-8") as f:
            content = f.read()

        base_name = os.path.splitext(fname)[0]
        rcept_no = base_name.split("_")[0]

        parts = rel_dir.split(os.sep)
        doc_group = meta.get("doc_group", parts[0] if len(parts) > 0 else "") if meta else (parts[0] if len(parts) > 0 else "")
        corp_name = meta.get("corp_name", parts[1] if len(parts) > 1 else "") if meta else (parts[1] if len(parts) > 1 else "")
        corp_code = meta.get("corp_code", "") if meta else ""
        doc_subtype = meta.get("doc_subtype", "") if meta else ""
        rcept_dt = int(meta.get("rcept_dt", 0) if (meta and meta.get("rcept_dt")) else 0)

        # 1,200자 정예 청크 분할 (표 헤더 복제 보존)
        chunks = chunk_markdown_text(content, max_chars=1200)

        # 고유 ID 및 메타데이터 주입 (30자 이상 유의미한 청크만 선발)
        final_records = []
        chunk_idx = 0
        for c in chunks:
            c_text = c["full_text"].strip()
            clean_check = re.sub(r'#+\s*', '', c_text).strip()
            if len(c_text) < 30 or len(clean_check) < 15:
                continue

            c_id = f"chunk_{base_name}_{chunk_idx:03d}"
            final_records.append({
                "chunk_id": c_id,
                "rcept_no": rcept_no,
                "corp_code": corp_code,
                "corp_name": corp_name,
                "doc_group": doc_group,
                "doc_subtype": doc_subtype,
                "section_path": c["section_path"],
                "rcept_dt": rcept_dt,
                "chunk_index": chunk_idx,
                "full_text": c_text,
                "char_length": len(c_text)
            })
            chunk_idx += 1

        # 디스크 저장
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(final_records, f, ensure_ascii=False, indent=2)

        return len(final_records)

    except Exception as e:
        return 0

def build_all_chunks(corpus_dir: str):
    """코퍼스 전체 마크다운 파일에 대해 1,200자 정예 청킹 병렬 수행"""
    t_start = time.time()
    manifest_dict = load_manifest_dict(corpus_dir)
    preprocessed_dir = os.path.join(corpus_dir, "preprocessed")
    chunks_base_dir = os.path.join(corpus_dir, "db_chunks", "chunks")

    tasks = []
    for root, dirs, files in os.walk(preprocessed_dir):
        for f in files:
            if f.endswith(".md"):
                md_path = os.path.join(root, f)
                rel_dir = os.path.relpath(root, preprocessed_dir)
                out_json = os.path.join(chunks_base_dir, rel_dir, f.replace(".md", ".json"))
                base_name = os.path.splitext(f)[0]
                rcept_no = base_name.split("_")[0]
                meta = manifest_dict.get(rcept_no)
                tasks.append((md_path, out_json, rel_dir, f, meta))

    total_files = len(tasks)
    total_cores = cpu_count()
    num_workers = max(1, total_cores - 1)

    print("=" * 65)
    print(f"🚀 정예 공시 청킹 빌드 가동 (build_chunks.py)")
    print(f"📂 대상 마크다운 파일: 총 {total_files:,}개")
    print(f"💻 병렬 프로세스: {num_workers}개 코어 (1개 코어 여유 보존)")
    print(f"📏 청크 상한선: 1,200자 (표 헤더 복제 분할 적용)")
    print("=" * 65)

    total_chunks = 0
    with Pool(num_workers) as pool:
        for count in tqdm(pool.imap_unordered(process_single_file, tasks, chunksize=20), total=total_files, desc="Chunking"):
            total_chunks += count

    elapsed = time.time() - t_start
    print("=" * 65)
    print(f"✅ 정예 청크 생성 완결! 총 {total_chunks:,}개 청크(1,200자 이하) 생성됨")
    print(f"⏱️ 총 소요 시간: {elapsed:.1f}초 ({elapsed/60:.1f}분) | 저장 경로: {chunks_base_dir}")
    print("=" * 65)

if __name__ == "__main__":
    base_corpus_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    build_all_chunks(base_corpus_dir)
