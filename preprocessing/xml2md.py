import os
import re
import json
import glob
import time
import sys
import warnings
import unicodedata
from multiprocessing import Pool, cpu_count
from bs4 import BeautifulSoup, Tag, XMLParsedAsHTMLWarning

# 파서 경고 메시지만 완전히 무시하여 터미널을 깨끗하게 유지
warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)
warnings.filterwarnings("ignore", category=UserWarning)

def parse_table_to_markdown_fast(table_tag: Tag) -> str:
    """
    HTML/XML <table> 태그의 마크다운 표 변환 함수 (ver2: 중립 가상 헤더 | 열 1 | 열 2 | ... 및 가로/세로 셀 자동 복제 버전)
    """
    try:
        rows = table_tag.find_all('tr', recursive=True)
        if not rows or len(rows) > 800:
            return table_tag.get_text(separator=' ', strip=True)[:1000]

        thead = table_tag.find('thead', recursive=False)
        if not thead:
            thead = table_tag.find('thead')

        has_th = bool(table_tag.find_all('th', recursive=True)) or (thead is not None)

        num_header_rows = 0
        if thead:
            thead_rows = thead.find_all('tr', recursive=True)
            num_header_rows = len(thead_rows)
        else:
            for tr in rows[:3]:
                if tr.find_all('th', recursive=True):
                    num_header_rows += 1
                else:
                    break

        raw_grid = []
        for tr in rows:
            cells = tr.find_all(re.compile(r'^(td|th|te|tu|tb|t)$', re.I), recursive=False)
            if not cells:
                cells = tr.find_all(re.compile(r'^(td|th|te|tu|tb|t)$', re.I))
            if cells:
                raw_grid.append(cells)

        if not raw_grid:
            return ""

        grid = []
        occupied = {}  # (row_idx, col_idx) -> cell_text (Height span 수직 분리용)
        cell_meta = {}  # (row_idx, col_idx) -> {'text': str, 'rowspan': int, 'colspan': int}

        for row_idx, cells in enumerate(raw_grid):
            current_col = 0
            if len(grid) <= row_idx:
                grid.append([])

            for cell in cells:
                loop_guard = 0
                while (row_idx, current_col) in occupied and loop_guard < 100:
                    val = occupied[(row_idx, current_col)]
                    grid[row_idx].append(val)
                    current_col += 1
                    loop_guard += 1

                colspan = min(int(cell.get('colspan', 1)), 20)
                raw_rowspan = int(cell.get('rowspan', 1))

                cell_text = cell.get_text(separator=' ', strip=True)
                cell_text = re.sub(r'(?<!^)(?<!\n)\s*(-\s+[가-힣A-Za-z0-9]+)', r'<br>\1', cell_text)
                cell_text = cell_text.replace('|', '\\|').replace('\n', ' ')

                # 셀 텍스트가 '"', '〃', '″' (디토 기호)인 경우 바로 위 행 동일 열의 내용 복사
                if cell_text.strip() in ['"', '〃', '""', '″'] and row_idx > 0:
                    if len(grid[row_idx - 1]) > current_col:
                        prev_text = grid[row_idx - 1][current_col]
                        if prev_text.strip():
                            cell_text = prev_text

                # [수직 범위 정밀 멈춤]: 아래 행의 첫 셀에 새로운 번호 항목(3. 4. 등)이 등장하면 수직 탐색을 멈추어 아래 셀 침범 차단
                if raw_rowspan > 1:
                    max_search_limit = min(len(raw_grid), row_idx + raw_rowspan)
                    actual_rows_below = 0
                    for next_r in range(row_idx + 1, max_search_limit):
                        next_cells = raw_grid[next_r]
                        if not next_cells:
                            break
                        
                        first_cell_text = next_cells[0].get_text(strip=True)
                        if re.match(r'^\d+[\s\.:]', first_cell_text):
                            break

                        has_big_td = False
                        if len(next_cells) >= len(cells):
                            for c in next_cells[:2]:
                                r_val = c.get('rowspan')
                                if r_val and int(r_val) > 1:
                                    has_big_td = True
                                    break
                        if not has_big_td:
                            actual_rows_below += 1
                        else:
                            break
                    effective_rowspan = 1 + actual_rows_below
                else:
                    effective_rowspan = 1

                # [헤더 경계 침범 차단]: 헤더 행(row_idx < num_header_rows)에 속한 셀은 effective_rowspan이 num_header_rows를 넘지 못하도록 가둠
                if row_idx < num_header_rows:
                    effective_rowspan = min(effective_rowspan, num_header_rows - row_idx)

                meta = {
                    'text': cell_text,
                    'rowspan': effective_rowspan,
                    'colspan': colspan
                }

                # Height span: effective_rowspan 범위만큼 아래 행들에 cell_text 수직 채움 등록
                if effective_rowspan > 1:
                    for r in range(1, effective_rowspan):
                        for c in range(colspan):
                            occupied[(row_idx + r, current_col + c)] = cell_text

                for r in range(effective_rowspan):
                    for c in range(colspan):
                        cell_meta[(row_idx + r, current_col + c)] = meta

                # 현재 행에는 첫 열에만 cell_text를 넣고, Width span (colspan > 1) 가로 복제 없이 빈 셀("")로 깔끔히 유지
                grid[row_idx].append(cell_text)
                for c in range(1, colspan):
                    grid[row_idx].append("")
                current_col += colspan

            loop_guard = 0
            while (row_idx, current_col) in occupied and loop_guard < 100:
                val = occupied[(row_idx, current_col)]
                grid[row_idx].append(val)
                current_col += 1
                loop_guard += 1

        if not grid or not any(grid):
            return ""

        max_cols = max(len(r) for r in grid)
        md_lines = []

        # [ver2 핵심 로직]: <TH>나 <THEAD>가 전혀 없는 표에 중립 가상 헤더 (| 열 1 | 열 2 | ... |) 부여!
        if not has_th or num_header_rows == 0:
            synthetic_header = [f"열 {i}" for i in range(1, max_cols + 1)]
            md_lines.append("| " + " | ".join(synthetic_header) + " |")
            md_lines.append("| " + " | ".join(["---"] * max_cols) + " |")
            for r in grid:
                padded_row = r + [""] * (max_cols - len(r))
                md_lines.append("| " + " | ".join(padded_row) + " |")
            return "\n".join(md_lines)

        # [대안 B] 다중 헤더 표 (num_header_rows >= 2) - COLSPAN/ROWSPAN 지배 영역 기반 차곡차곡 괄호 결합
        if num_header_rows >= 2 and len(grid) >= num_header_rows:
            combined_header = []

            for c_idx in range(max_cols):
                hdr_stack = []
                for r_idx in range(num_header_rows):
                    meta = cell_meta.get((r_idx, c_idx))
                    if meta and meta['text']:
                        txt = meta['text']
                        if not hdr_stack or hdr_stack[-1] != txt:
                            hdr_stack.append(txt)

                # 수집된 계층 헤더 스택을 차곡차곡 괄호로 결합
                if len(hdr_stack) >= 2:
                    formatted_hdr = hdr_stack[0]
                    for sub in hdr_stack[1:]:
                        formatted_hdr = f"{formatted_hdr} ({sub})"
                    combined_header.append(formatted_hdr)
                elif hdr_stack:
                    combined_header.append(hdr_stack[0])
                else:
                    combined_header.append("")

            md_lines.append("| " + " | ".join(combined_header) + " |")
            md_lines.append("| " + " | ".join(["---"] * max_cols) + " |")

            for r in grid[num_header_rows:]:
                padded_row = r + [""] * (max_cols - len(r))
                md_lines.append("| " + " | ".join(padded_row) + " |")
            return "\n".join(md_lines)

        # Case 3: 1행 헤더 표 (<TH> 태그가 존재함)
        first_row = grid[0]
        header_row = first_row + [""] * (max_cols - len(first_row))
        md_lines.append("| " + " | ".join(header_row) + " |")
        md_lines.append("| " + " | ".join(["---"] * max_cols) + " |")
        for r in grid[1:]:
            padded_row = r + [""] * (max_cols - len(r))
            md_lines.append("| " + " | ".join(padded_row) + " |")

        return "\n".join(md_lines)
    except Exception:
        return table_tag.get_text(separator=' ', strip=True)

def get_heading_level_fast(tag: Tag, text: str) -> int:
    """
    DART 표준 5단계 목차 정규식 패턴 기반 마크다운 헤더 레벨(#) 반환
    """
    if not text or text.startswith('|') or len(text) > 200:
        return 0

    text_clean = text.strip()

    # [예외 차단]: ※ 참조 안내 문구 내의 목차 번호 오인식 방지
    if text_clean.startswith('※'):
        return 0

    # Level 1 (#): 제1부, 제1장 (대분류)
    if re.match(r'^(제\s*\d+\s*[부장]|I{1,3}|IV|V|VI{0,3}|IX|X)\.?\s+', text_clean):
        return 1

    # Level 2 (##): 1. 발행회사, 2. 대량보유자, Ⅰ. 개요 (중분류 - 절)
    if re.match(r'^\d+[\s\.:]\s*[가-힣A-Za-z]', text_clean) or re.match(r'^[ⅠⅡⅢⅣⅤⅥⅦⅧⅨⅩ][\s\.:]', text_clean):
        return 2

    # Level 3 (###): 가. 보고자, 나. 특별관계자 (소분류 - 항)
    if re.match(r'^[가-하][\s\.:]', text_clean):
        return 3

    # Level 4 (####): (1) 보고자 개요, (2) 구체적 사항, (가) 세부사항, 【 특수제목 】 (세부항목 - 목)
    if re.match(r'^\(\d+\)[\s\.:]?', text_clean) or re.match(r'^\([가-하]\)[\s\.:]?', text_clean) or re.search(r'【[^】]+】', text_clean):
        return 4

    # Level 5 (#####): - 영풍정밀(주), - 유미개발(주) (불릿 항목, 80자 미만)
    if re.match(r'^[•\*■▶▲◆●-]\s*[\(가-힣A-Za-z0-9]', text_clean) and len(text_clean) < 80:
        return 5

    return 0

def convert_file_to_markdown(file_path: str, metadata: dict = None) -> str:
    """
    단일 DART 공시 XML/HTML 문서를 마크다운으로 순차 정밀 변환 (ver2: 중립 가상 헤더 & 가로/세로 셀 자동 복제 스크립트)
    """
    with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
        content = f.read()

    content = re.sub(r'<!--.*?-->', '', content, flags=re.DOTALL)
    
    try:
        soup = BeautifulSoup(content, 'lxml')
    except Exception:
        soup = BeautifulSoup(content, 'html.parser')

    for tag in soup(['script', 'style', 'meta', 'link']):
        tag.decompose()

    # inline 목차 태그(span, b 등)와 본문 텍스트가 공백 없이 이어붙는 현상 원천 분리
    for inline_tag in soup.find_all(['span', 'b', 'strong', 'font']):
        inline_tag.insert_after(' ')

    md_output = []

    if metadata:
        md_output.append("# [공시 메타데이터]")
        md_output.append(f"- **문서 ID**: {metadata.get('doc_id', '')}")
        md_output.append(f"- **기업명**: {metadata.get('corp_name', '')} ({metadata.get('stock_code', '')})")
        md_output.append(f"- **보고서명**: {metadata.get('report_nm', '')}")
        md_output.append(f"- **문서유형**: {metadata.get('doc_group', '')} / {metadata.get('doc_subtype', '')}")
        md_output.append(f"- **접수일자**: {metadata.get('rcept_dt', '')}")
        md_output.append(f"- **정정 여부**: {metadata.get('is_correction', False)}")
        md_output.append("\n---\n")

    body = soup.find('body') or soup

    elements = body.find_all(['table', 'title', 'section-1', 'section-2', 'section-3', 'h1', 'h2', 'h3', 'h4', 'option', 'p', 'div'])
    visited_tables = set()

    for node in elements:
        if node.name == 'table':
            # [해결책 1 핵심]: any(...) 부모 리스트 스캔(O(N)) 연산을 node.find_parent('table')(O(1)) 단일 체크로 교체
            if node in visited_tables or node.find_parent('table') in visited_tables:
                continue
            visited_tables.add(node)
            table_md = parse_table_to_markdown_fast(node)
            if table_md:
                md_output.append("\n" + table_md + "\n")
        else:
            # [해결책 1 핵심]: node.find_parent('table') is not None 으로 O(1) 초고속 확인
            if node.find_parent('table') is not None or node.find('table'):
                continue

            # (숫자) 괄호목차 SPAN 태그가 본문 텍스트와 얽혀있는 경우 DOM 차원에서 독립 개행 분리
            for span in node.find_all(['span', 'b', 'strong', 'font']):
                stxt = span.get_text().strip()
                if re.match(r'^\(\d+\)\s*[가-힣A-Za-z0-9]', stxt) and len(stxt) < 50:
                    span.replace_with(f"\n{stxt}\n")

            raw_text = node.get_text().strip()
            if not raw_text:
                continue

            formatted_text = re.sub(r'[ \t]{5,}', '\n', raw_text)
            formatted_text = re.sub(r'(?<!^)(?<!\n)\s*(【[^】]+】)', r'\n\1', formatted_text)
            
            # [종합 괄호 마스킹 보호]: 「...」, [...] 및 문장 중간의 (...) 소괄호 묶음 보호
            protected_blocks = []
            def mask_bracket(match):
                protected_blocks.append(match.group(0))
                return f"__NOTPROT_{len(protected_blocks)-1}__"

            masked_text = re.sub(r'「[^」]+」', mask_bracket, formatted_text)
            masked_text = re.sub(r'\[[^\]]+\]', mask_bracket, masked_text)
            masked_text = re.sub(r'(?<!^)(?<!\n)\s*\([^)]+\)', mask_bracket, masked_text)

            # 마스킹된 텍스트 범위 내에서만 하이픈(-) 및 (숫자) 목차패턴 개행 분리 수행
            masked_text = re.sub(r'(?<!^)(?<!\n)\s*(\(\d+\)\s*[가-힣A-Za-z0-9]+(?:\s+[가-힣A-Za-z0-9]+){1,3})\s+(?=[가-힣A-Za-z0-9]{2,})', r'\n\1\n', masked_text)
            masked_text = re.sub(r'(?<!^)(?<!\n)\s*(※\s*)', r'\n\1', masked_text)
            masked_text = re.sub(r'(?<!\n)(-\s+[가-힣A-Za-z0-9]+)', r'\n\1', masked_text)
            masked_text = re.sub(r'(?<!\n)(\(단위\s*:\s*[^)]+\))', r'\n\1', masked_text)

            # 마스킹 원래대로 복원
            for idx, orig in enumerate(protected_blocks):
                masked_text = masked_text.replace(f"__NOTPROT_{idx}__", orig)

            formatted_text = masked_text

            sub_lines = [l.strip() for l in formatted_text.split('\n') if l.strip()]
            for line_text in sub_lines:
                level = get_heading_level_fast(node, line_text)
                if level > 0:
                    prefix = "#" * level
                    md_output.append(f"\n{prefix} {line_text}\n")
                else:
                    md_output.append(line_text)

    result = "\n".join(md_output)
    return re.sub(r'\n{3,}', '\n\n', result).strip()

def process_worker(args):
    file_path, corpus_dir, meta = args
    file_name = os.path.basename(file_path)
    
    rcept_no = re.sub(r'(_viewer)?\.(xml|html)$', '', file_name, flags=re.I)
    
    raw_dir = os.path.join(corpus_dir, "raw")
    rel_path = os.path.relpath(file_path, raw_dir)
    rel_dir = os.path.dirname(rel_path)
    
    output_dir = os.path.join(corpus_dir, "preprocessed", rel_dir)
    os.makedirs(output_dir, exist_ok=True)
    
    output_file_path = os.path.join(output_dir, f"{rcept_no}.md")
    
    if os.path.exists(output_file_path):
        return file_path, "SKIP", ""

    try:
        processed_md = convert_file_to_markdown(file_path, metadata=meta)
        with open(output_file_path, "w", encoding="utf-8") as f:
            f.write(processed_md)
        return file_path, "OK", ""
    except Exception as e:
        return file_path, "FAIL", str(e)

def main():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    corpus_dir = os.path.dirname(script_dir)
    raw_dir = os.path.join(corpus_dir, "raw")
    manifest_path = os.path.join(corpus_dir, "manifest.jsonl")

    manifest_dict = {}
    if os.path.exists(manifest_path):
        with open(manifest_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    item = json.loads(line)
                    if "rcept_no" in item:
                        manifest_dict[item["rcept_no"]] = item

    args = sys.argv[1:]
    if args:
        target_path = os.path.abspath(args[0])
        if not os.path.exists(target_path):
            print(f"❌ 에러: 지정한 파일이 존재하지 않습니다 -> {target_path}", flush=True)
            sys.exit(1)

        fn = os.path.basename(target_path)
        rcept_no = re.sub(r'(_viewer)?\.(xml|html)$', '', fn, flags=re.I)
        meta = manifest_dict.get(rcept_no)
        rel_path = os.path.relpath(target_path, raw_dir)
        rel_path = unicodedata.normalize('NFC', rel_path)

        print("=" * 60, flush=True)
        print(f"🚀 단일 공시 문서 마크다운 전처리 가동 (ver2: 가상 헤더 및 셀 채움 복제 파이프라인)", flush=True)
        print("=" * 60, flush=True)

        _, status, err_msg = process_worker((target_path, corpus_dir, meta))
        if status == "FAIL":
            print(f"[1/1] {rel_path} (100.0%) [FAIL: {err_msg}]", flush=True)
        else:
            print(f"[1/1] {rel_path} (100.0%) [{status}]", flush=True)

        print("=" * 60, flush=True)
        print("✅ 단일 공시 문서 전처리 완수! (ver2)", flush=True)
        print("=" * 60, flush=True)
        return

    print("=" * 60, flush=True)
    print("🚀 마크다운 일괄 전처리 파이프라인 가동 (ver2: 가상 헤더 및 셀 채움 복제 파이프라인)", flush=True)
    print("=" * 60, flush=True)

    xml_files = sorted(glob.glob(os.path.join(raw_dir, "**", "*.xml"), recursive=True))
    html_files = sorted(glob.glob(os.path.join(raw_dir, "**", "*_viewer.html"), recursive=True))
    
    all_files = sorted(xml_files + html_files)
    total_count = len(all_files)

    tasks = []
    for fp in all_files:
        fn = os.path.basename(fp)
        rcept_no = re.sub(r'(_viewer)?\.(xml|html)$', '', fn, flags=re.I)
        meta = manifest_dict.get(rcept_no)
        tasks.append((fp, corpus_dir, meta))

    num_workers = max(1, cpu_count() - 1)

    with Pool(processes=num_workers) as pool:
        for idx, (fp, status, err_msg) in enumerate(pool.imap_unordered(process_worker, tasks, chunksize=1), start=1):
            rel_path = os.path.relpath(fp, raw_dir)
            rel_path = unicodedata.normalize('NFC', rel_path)
            pct = (idx / total_count) * 100
            
            if status == "FAIL":
                print(f"[{idx}/{total_count}] {rel_path} ({pct:.1f}%) [FAIL: {err_msg}]", flush=True)
            else:
                print(f"[{idx}/{total_count}] {rel_path} ({pct:.1f}%) [{status}]", flush=True)

    print("\n" + "=" * 60, flush=True)
    print("✅ 마크다운 일괄 전처리 완수! (ver2)", flush=True)
    print("=" * 60, flush=True)

if __name__ == "__main__":
    main()
