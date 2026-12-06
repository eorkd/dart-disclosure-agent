import os
import re
import sys
import glob
from multiprocessing import Pool, cpu_count

def parse_header_info(raw_text: str):
    """
    순수 텍스트의 첫머리 패턴을 분석하여 (h_type, num_val, clean_text) 반환
    일반 불렛('- ', '##### - ')이나 본문 문장은 헤더에서 엄격히 제외
    """
    l_strip = raw_text.strip()
    if not l_strip:
        return None

    # 기존 # 기호 및 불렛 기호 떼어내기
    clean_base = re.sub(r'^[#\-\*\s]+', '', l_strip).strip()
    if not clean_base:
        return None

    # 단순 불렛 문장 예외 처리 (- 본점 소재지 :, - 주, - 소 : 등은 헤더가 아님)
    if re.match(r'^(본점\s*소재지|온산제련소|전화번호|홈페이지\s*주소|소\s*:)\s*:', clean_base):
        return None

    # 1. 로마 숫자 (I. 회사의 개요 등)
    m = re.match(r'^([I|V|X]+)\.\s*(.*)$', clean_base)
    if m:
        roman_map = {'I': 1, 'II': 2, 'III': 3, 'IV': 4, 'V': 5, 'VI': 6, 'VII': 7, 'VIII': 8, 'IX': 9, 'X': 10}
        num_val = roman_map.get(m.group(1), 1)
        clean_text = f"{m.group(1)}. {m.group(2)}".strip()
        return ('ROMAN', num_val, clean_text)

    # 2. 아라비아 숫자 (1. 회사의 개요, 1.매출 등 - 공백 유무 무관 감지)
    m = re.match(r'^(\d+)\.\s*(.*)$', clean_base)
    if m:
        # 날짜/기간/월일/기수/괄호 쪼개짐 문장 예외 처리 (예: 1. 01 ~, 3. 31일, 3. 31)중)
        rest_text = m.group(2).strip()
        if re.match(r'^\d+\s*(?:월|일|년|기|분기|~|\)|일\)|월\)|년\))', rest_text) or re.match(r'^\d+\)\s*[가-하A-Za-z0-9가-힣]', rest_text):
            return None

        num_val = int(m.group(1))
        clean_text = f"{num_val}. {m.group(2)}".strip()
        return ('NUM', num_val, clean_text)

    # 3. 한글 자모 (가. 주요제품, 가.매출 등)
    m = re.match(r'^([가-하])\.\s*(.*)$', clean_base)
    if m:
        char_val = ord(m.group(1)) - ord('가') + 1
        clean_text = f"{m.group(1)}. {m.group(2)}".strip()
        return ('KOR', char_val, clean_text)

    # 4. 괄호 숫자 ((1) 주요제품 등)
    m = re.match(r'^\((\d+)\)\s*(.*)$', clean_base)
    if m:
        num_val = int(m.group(1))
        clean_text = f"({num_val}) {m.group(2)}".strip()
        return ('PAREN_NUM', num_val, clean_text)

    # 5. 동그라미 숫자 및 괄호 한글 (① ..., (가) ...)
    m = re.match(r'^([①-⑩]|\([가-하]\))\s*(.*)$', clean_base)
    if m:
        clean_text = f"{m.group(1)} {m.group(2)}".strip()
        return ('CIRCLE_NUM', 1, clean_text)

    return None

def process_single_markdown_file(file_path: str):
    try:
        with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
            lines = f.readlines()

        stack = []  # Stack 요소: {"type": str, "num_val": int, "text": str}
        new_lines = []
        prev_added_header = ""

        for line in lines:
            l_strip = line.strip()
            if not l_strip:
                new_lines.append("\n")
                continue

            # # [공시 메타데이터] 블록 원형 보존
            if l_strip.startswith('# [공시 메타데이터]') or l_strip.startswith('- **문서') or l_strip.startswith('- **기업') or l_strip.startswith('- **보고') or l_strip.startswith('- **접수') or l_strip.startswith('- **정정'):
                new_lines.append(line)
                continue

            # 1. 한 줄에 병합된 소목차 / 문장 끝 병합 헤더 범용 분리
            sub_parts = []
            
            # 1-A. 본문 종결 어미 뒤에 붙은 목차 헤더 분리 (예: '...평가합니다. 14. 무형자산')
            inline_match = re.search(r'^(.*?[.\?!다|함|임])\s+((?:\d+|[I|V|X]+|[가-하])\.\s+[가-하A-Za-z0-9가-힣\s·\(\)]+.*)$', l_strip)
            if inline_match and not l_strip.startswith('|') and not l_strip.startswith('-'):
                b_part = inline_match.group(1).strip()
                h_part = inline_match.group(2).strip()
                if b_part:
                    sub_parts.append(b_part)
                sub_parts.append(h_part)
            else:
                # 1-B. 소목차 중복 병합 분리 (예: '### 나. 주요제품... (1) 주요제품...')
                match = re.search(r'^(.*?)\s+((?:\(\d+\)|[①-⑩])\s*[가-하A-Za-z0-9가-힣\s·\(\)]+.*)$', l_strip)
                if match and not l_strip.startswith('|') and not l_strip.startswith('-'):
                    p1 = match.group(1).strip()
                    p2 = match.group(2).strip()
                    if p1:
                        sub_parts.append(p1)
                    sub_parts.append(p2)
                else:
                    sub_parts.append(l_strip)

            for text_part in sub_parts:
                header_info = parse_header_info(text_part)

                if header_info:
                    h_type, num_val, clean_text = header_info

                    # 중복 연속 헤더 방지
                    if clean_text == prev_added_header:
                        continue

                    # 스택 Top 타입 및 이전 번호 추적
                    top_type = stack[-1]["type"] if stack else None
                    if h_type == 'NUM':
                        prev_num_val = 0
                        prev_sub_num_val = 0
                        for item in reversed(stack):
                            if item["type"] == 'NUM' and prev_num_val == 0:
                                prev_num_val = item["num_val"]
                            elif item["type"] == 'SUB_NUM' and prev_sub_num_val == 0:
                                prev_sub_num_val = item["num_val"]
                        
                        if (top_type in ('KOR', 'SUB_NUM') and num_val == 1) or \
                           (prev_num_val > 0 and num_val < prev_num_val) or \
                           (prev_sub_num_val > 0 and num_val == prev_sub_num_val + 1):
                            h_type = 'SUB_NUM'

                    # [★ ROMAN 최상위 대목차 법칙]: I. II. III. 등 ROMAN 타입이 등장하면 서두 항목 포함 이전 스택을 100% Clear 하여 최상위 # 레벨 보장!
                    if h_type == 'ROMAN':
                        stack.clear()

                    # 스택 동적 조율
                    matching_index = -1
                    for i in range(len(stack) - 1, -1, -1):
                        if stack[i]["type"] == h_type:
                            matching_index = i
                            break

                    if matching_index != -1:
                        while len(stack) > matching_index:
                            stack.pop()
                        stack.append({"type": h_type, "num_val": num_val, "text": clean_text})
                    else:
                        stack.append({"type": h_type, "num_val": num_val, "text": clean_text})

                    level = min(len(stack), 5)
                    hashes = '#' * level
                    header_line = f"{hashes} {clean_text}"
                    
                    new_lines.append(f"{header_line}\n\n")
                    prev_added_header = clean_text
                else:
                    raw_body = re.sub(r'^#+\s*', '', text_part) if text_part.startswith('#') else text_part
                    new_lines.append(raw_body + "\n")

        with open(file_path, 'w', encoding='utf-8') as f:
            f.writelines(new_lines)

        return True
    except Exception as e:
        print(f"Error processing {file_path}: {e}", file=sys.stderr)
        return False

def main():
    corpus_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    preprocessed_dir = os.path.join(corpus_dir, "preprocessed")

    args = sys.argv[1:]
    if args:
        target_path = os.path.abspath(args[0])
        if os.path.isfile(target_path):
            md_files = [target_path]
        else:
            md_files = glob.glob(os.path.join(target_path, "**", "*.md"), recursive=True)
    else:
        md_files = glob.glob(os.path.join(preprocessed_dir, "**", "*.md"), recursive=True)

    # _ver2.md 임시 파일 제외
    md_files = [f for f in md_files if not f.endswith("_ver2.md")]

    print("=" * 65)
    print(f"🚀 코퍼스 전역 마크다운(.md) 원본 목차 스택 완치 적용 시작: 총 {len(md_files)} 개 파일")
    print("=" * 65)

    workers = max(1, cpu_count() - 1)
    success_count = 0
    with Pool(workers) as pool:
        results = pool.map(process_single_markdown_file, md_files)
        success_count = sum(1 for r in results if r)

    print(f"✅ [전역 적용 완료] 총 {success_count} / {len(md_files)} 개 원본 마크다운 파일 스택 정제 완수!")

if __name__ == '__main__':
    main()
