"""
[v2] 공통 유틸리티 - 값 정제, 파일 탐색, 견고한 마크다운 표 파싱

기존 build_*.py의 파싱 버그(항상 2번째 칸을 값으로 읽음)를 고치기 위한
새로운 표 파싱 규칙을 제공한다.

핵심 아이디어:
- DART 표는 열 수가 서브타입마다 3~9개로 가변적이고, 병합 셀(colspan)이
  마크다운 변환 과정에서 같은 라벨을 여러 칸에 반복시킨다.
- "행 안에 비어있지 않은 셀이 2개 이상 서로 완전히 동일하면, 그 행은 병합헤더
  아티팩트로 간주하고 건너뛴다." (실측: 순수 데이터 행에서 라벨과 값이 우연히
  똑같은 문자열인 경우는 사실상 없었음)
- "값은 라벨(parts[0])과 다른, 그 행에서 마지막으로 비어있지 않은 칸이다."
  (실측: 열 수와 상관없이 대부분의 DART 표에서 성립)
"""
import os
import re


def _normalize_sign(val: str) -> str:
    """DART 재무제표는 음수를 '-' 대신 '△'(또는 '▲')로 표기하는 경우가 많다."""
    s = str(val).strip()
    if s.startswith(("△", "▲")):
        return "-" + s[1:]
    return s


def clean_int(val):
    if not val or val in ["-", "미기재", "해당없음", "무", "없음"]:
        return None
    try:
        cleaned = re.sub(r"[^\d.\-]", "", _normalize_sign(val))
        return int(float(cleaned)) if cleaned and cleaned not in ("-", ".", "") else None
    except Exception:
        return None


def clean_float(val):
    if not val or val in ["-", "미기재", "해당없음"]:
        return None
    try:
        cleaned = re.sub(r"[^\d.\-]", "", _normalize_sign(val))
        return float(cleaned) if cleaned and cleaned not in ("-", ".", "") else None
    except Exception:
        return None


def clean_date(val):
    if not val or val == "-":
        return None
    match = re.search(r"(\d{4})[.\-/년]\s*(\d{1,2})[.\-/월]\s*(\d{1,2})", str(val).strip())
    if match:
        return f"{match.group(1)}-{int(match.group(2)):02d}-{int(match.group(3)):02d}"
    return None


def find_md_file(base_dir, corp_name, rcept_no):
    """
    corpus/preprocessed/<doc_group>/<법인명>/<접수번호>/*.md 를 탐색한다.
    (find_md_file 자체는 원본 로직과 동일 - 이건 파싱 버그가 아니라 항상 잘 동작했음)
    """
    target_dirs = [os.path.join(base_dir, corp_name)]
    if os.path.exists(base_dir):
        for d in os.listdir(base_dir):
            if d.strip() == corp_name.strip():
                target_dirs.append(os.path.join(base_dir, d))

    for corp_dir in target_dirs:
        if os.path.exists(corp_dir):
            rcept_sub_dir = os.path.join(corp_dir, rcept_no)
            if os.path.exists(rcept_sub_dir):
                for f in os.listdir(rcept_sub_dir):
                    if f.endswith(".md"):
                        return os.path.join(rcept_sub_dir, f)
            for root, _dirs, files in os.walk(corp_dir):
                for f in files:
                    if f.endswith(".md") and (rcept_no in f or rcept_no in root):
                        return os.path.join(root, f)
    return None


def get_corpus_base():
    """
    이 파일(v2/common.py) 위치를 기준으로 corpus 루트를 자동 탐지한다.
    (하드코딩된 절대경로가 프로젝트 폴더명 변경 후 깨지는 문제를 원천 방지)
    v2/ -> db_implemantation/ -> corpus/
    """
    here = os.path.dirname(os.path.abspath(__file__))
    return os.path.dirname(os.path.dirname(here))


_LABEL_PREFIX_RE = re.compile(r'^[\-\s]*(?:\d+[\-.]?\d*\.?)?\s*')


def normalize_label(s: str) -> str:
    """'1. 계약상대방' / '- 계약상대방' 등 번호·불릿 접두어를 제거해 매칭을 쉽게 한다."""
    if not s:
        return ""
    s = s.replace("<br>", " ").strip()
    return _LABEL_PREFIX_RE.sub("", s).strip()


def split_row(line: str):
    """표 데이터 행이면 셀 리스트를, 아니면 None을 반환한다."""
    if not line.startswith("|"):
        return None
    if re.match(r'^\|\s*-+\s*\|', line):  # | --- | --- | 구분선
        return None
    if re.match(r'^\|\s*열\s*\d', line):  # | 열 1 | 열 2 | 헤더 자리표시자
        return None
    parts = [p.strip() for p in line.split("|")[1:-1]]
    return parts if parts else None


def is_artifact_row(parts) -> bool:
    """
    병합 헤더가 마크다운 변환 과정에서 같은 라벨을 여러 칸에 반복시킨 행인지 판별.

    단순히 "중복 값이 있으면 아티팩트"로 보면, 라벨 칸 자체가 다중 행에 걸쳐
    병합(rowspan)되어 두 번 찍히는 정상 데이터 행(예: '시작일'/'종료일' 두 줄짜리
    기간 표에서 라벨 칸만 반복되는 경우)까지 잘못 걸러낸다. 실측 결과 진짜
    헤더-반복 아티팩트 행(예: '취득방법 | 취득방법 | 취득방법 | 주식의 종류 | ...')은
    전부 라벨 텍스트뿐이라 숫자가 전혀 없는 반면, 정상 데이터 행은 중복이 있어도
    최소 하나의 숫자/날짜 값을 반드시 포함한다. 그래서 "중복 값이 있고 + 숫자를
    포함한 셀이 하나도 없을 때"만 아티팩트로 판단한다.
    """
    non_empty = [p for p in parts if p and p != "-"]
    has_duplicate = len(non_empty) != len(set(non_empty))
    if not has_duplicate:
        return False
    has_numeric = any(re.search(r'\d', p) for p in non_empty)
    return not has_numeric


def extract_value(parts):
    """
    라벨(parts[0]) 이후 칸들 중, 라벨과 다르고 비어있지 않은 '마지막' 칸을 값으로 채택.
    표의 열 수가 3열이든 9열이든 동일한 규칙으로 동작한다.
    """
    if len(parts) < 2:
        return None
    label = parts[0]
    for cell in reversed(parts[1:]):
        if cell and cell not in ("-", label):
            return cell
    return None


def robust_kv_extract(md_content: str) -> dict:
    """
    문서 전체를 훑어 {정규화된 라벨: 값} 딕셔너리를 만든다.
    아티팩트 행은 건너뛰고, 같은 라벨이 여러 번 나오면 '값이 있는 것'을 우선한다
    (기존 파서처럼 마지막 등장이 무조건 이기지 않도록 - 병합 셀 재탕으로 값이
    빈 채 라벨만 반복되는 행이 실제 값을 가진 행을 덮어쓰는 걸 방지).

    DART 표는 '상위 그룹 라벨(parts[0]) | 세부 항목명(parts[1]) | ... | 값'처럼
    실제 필드명이 parts[0]이 아니라 parts[1]에 오는 경우가 매우 흔하다
    (예: '4. 사채의 이율 | 표면이자율 (%) | ... | 0.0'). parts[0] 라벨만 보면
    표면이자율/전환가액/자금조달목적별 금액 같은 핵심 필드를 전부 놓치므로,
    parts[1]이 실제 라벨처럼 보일 때는 그것도 별도 키로 함께 등록한다.
    """
    data = {}

    def _register(label, value):
        if label and value is not None and label not in data:
            data[label] = value

    for line in md_content.split("\n"):
        parts = split_row(line)
        if not parts or is_artifact_row(parts):
            continue

        _register(normalize_label(parts[0]), extract_value(parts))

        if len(parts) >= 3 and parts[1] and parts[1] != "-" and not re.search(r'\d', parts[1]):
            sub_label = normalize_label(parts[1])
            sub_value = None
            for cell in reversed(parts[2:]):
                if cell and cell not in ("-", parts[0], parts[1]):
                    sub_value = cell
                    break
            _register(sub_label, sub_value)

    return data


def iter_table_rows(md_content: str):
    """헤더/구분선/아티팩트를 걸러낸 순수 데이터 행만 순서대로 yield (row-per-entity 표용)."""
    for line in md_content.split("\n"):
        parts = split_row(line)
        if not parts or is_artifact_row(parts):
            continue
        yield parts


def get(data: dict, *keys, default=None):
    """robust_kv_extract 결과에서 여러 후보 키 중 처음 매칭되는 값을 반환."""
    for k in keys:
        if k in data:
            return data[k]
    return default
