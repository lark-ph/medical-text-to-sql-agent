
import re

# ====== 44 time tag → SQLite pattern mapping ======
TIME_PATTERNS = {
    # --- Absolute time (abs-*) ---
    "abs-year-in": "strftime('%Y', col) = '{year}'",
    "abs-year-since": "col >= '{year}-01-01'",
    "abs-year-until": "col <= '{year}-12-31 23:59:59'",
    "abs-month-in": "strftime('%Y-%m', col) = '{year}-{month}'",
    "abs-month-since": "col >= '{year}-{month}-01'",
    "abs-month-until": "col <= '{year}-{month}-最后一天 23:59:59'",
    "abs-day-in": "date(col) = '{year}-{month}-{day}'",
    "abs-day-since": "col >= '{year}-{month}-{day}'",
    "abs-day-until": "col <= '{year}-{month}-{day} 23:59:59'",

    # --- Exact position (exact-*) ---
    "exact-first": "ORDER BY col ASC LIMIT 1  # 第一次/最早",
    "exact-last": "ORDER BY col DESC LIMIT 1  # 最后一次/最近",
    "exact-second": "ORDER BY col ASC LIMIT 1 OFFSET 1  # 第二次",
    "exact-second_to_last": "ORDER BY col DESC LIMIT 1 OFFSET 1  # 倒数第二次",
    "exact-default": "在指定精确时间点比较: col = '{timestamp}' 或 BETWEEN",

    # --- Relative to now: year ---
    "rel-year-last": "strftime('%Y', col) = strftime('%Y', datetime(current_time, '-1 year'))",
    "rel-year-this": "strftime('%Y', col) = strftime('%Y', current_time)",
    "rel-year-since": "col >= datetime(current_time, '-N years')  # N 从问题中提取",
    "rel-year-until": "col <= datetime(current_time, '-N years')",

    # --- Relative to now: month ---
    "rel-month-last": "strftime('%Y-%m', col) = strftime('%Y-%m', datetime(current_time, '-1 month'))",
    "rel-month-this": "strftime('%Y-%m', col) = strftime('%Y-%m', current_time)",
    "rel-month-since": "col >= datetime(current_time, '-N months')",
    "rel-month-until": "col <= datetime(current_time, '-N months')",

    # --- Relative to now: day ---
    "rel-day-last": "date(col) = date(current_time, '-1 day')  # 昨天",
    "rel-day-this": "date(col) = date(current_time)  # 今天",
    "rel-day-since": "col >= datetime(current_time, '-N days')",
    "rel-day-until": "col <= datetime(current_time, '-N days')",

    # --- Context-relative: hospital visit ---
    "rel-hosp-first": "子查询获取最早入院: (SELECT HADM_ID FROM ADMISSIONS WHERE SUBJECT_ID = X ORDER BY ADMITTIME ASC LIMIT 1)",
    "rel-hosp-cur": "当前住院: DISCHTIME IS NULL 或 最新入院记录",
    "rel-hosp-last": "子查询获取最近入院: (SELECT HADM_ID FROM ADMISSIONS WHERE SUBJECT_ID = X ORDER BY ADMITTIME DESC LIMIT 1)",

    # --- Context-relative: ICU stay ---
    "rel-icu-first": "子查询获取首次ICU: (SELECT ICUSTAY_ID FROM ICUSTAYS WHERE SUBJECT_ID = X ORDER BY INTIME ASC LIMIT 1)",
    "rel-icu-cur": "当前ICU停留: OUTTIME IS NULL 或 最新ICU记录",
    "rel-icu-last": "子查询获取最近ICU: (SELECT ICUSTAY_ID FROM ICUSTAYS WHERE SUBJECT_ID = X ORDER BY INTIME DESC LIMIT 1)",

    # --- Mixed time ---
    "mix-month-last_year": "strftime('%m', col) = '{month}' AND strftime('%Y', col) = strftime('%Y', datetime(current_time, '-1 year'))",
    "mix-month-this_year": "strftime('%m', col) = '{month}' AND strftime('%Y', col) = strftime('%Y', current_time)",
    "mix-day-last_month": "strftime('%d', col) = '{day}' AND strftime('%Y-%m', col) = strftime('%Y-%m', datetime(current_time, '-1 month'))",
    "mix-day-this_month": "strftime('%d', col) = '{day}' AND strftime('%Y-%m', col) = strftime('%Y-%m', current_time)",
    "mix-day-last_year": "strftime('%m-%d', col) = '{month}-{day}' AND strftime('%Y', col) = strftime('%Y', datetime(current_time, '-1 year'))",
    "mix-day-this_year": "strftime('%m-%d', col) = '{month}-{day}' AND strftime('%Y', col) = strftime('%Y', current_time)",

    # --- Within windows ---
    "within-n_day": "col BETWEEN ref_col AND datetime(ref_col, '+N days')  # N天内",
    "within-n_month": "col BETWEEN ref_col AND datetime(ref_col, '+N months')",
    "within-month": "strftime('%Y-%m', col1) = strftime('%Y-%m', col2)  # 同月内",
    "within-day": "date(col1) = date(col2)  # 同天内",
    "within-hosp": "同一住院期间: JOIN ON HADM_ID, col BETWEEN ADMITTIME AND DISCHTIME",
    "within-same": "同一上下文内比较: self-join 或 subquery",

    # --- Fallback ---
    "unknown": "检查问题中的时间关键词（last/next/this year/month/day, since/until/within/after/before/first/last）"
}


# eICU-specific time column mapping (different from MIMIC)
EICU_TIME_COLUMNS = {
    "admission": "patient.hospitaladmittime",
    "discharge": "patient.hospitaldischargetime",
    "icu_admit": "patient.unitadmittime",
    "icu_discharge": "patient.unitdischargetime",
    "lab": "lab.labresulttime",
    "medication_start": "medication.drugstarttime",
    "medication_stop": "medication.drugstoptime",
    "diagnosis": "diagnosis.diagnosistime",
    "treatment": "treatment.treatmenttime",
    "allergy": "allergy.allergytime",
    "cost": "cost.chargetime",
    "intake_output": "intakeoutput.intakeoutputtime",
    "vital": "vitalperiodic.observationtime",
    "microbiology": "microlab.culturetakentime",
}


def extract_time_tags(question_data):
    """Extract non-empty t_tags from a question record."""
    tags = question_data.get("t_tag", [])
    return [t for t in tags if t] if tags else []


def build_time_hints(tags, db_id="mimic_iii"):
    """Build time reasoning hints block from a list of t_tags."""
    if not tags:
        return ""

    lines = ["## 时间推理提示"]
    seen = set()
    for tag in tags:
        if tag in seen or tag not in TIME_PATTERNS:
            continue
        seen.add(tag)
        pattern = TIME_PATTERNS[tag]
        lines.append(f"- **{tag}**: {pattern}")

    # Add DB-specific warnings
    lines.append("\n注意事项：")
    lines.append("- 时间列为 TEXT 格式 (如 '2105-12-26 23:59:00')，使用 strftime() / datetime()")
    lines.append("- 禁止 DATEDIFF / DATEADD / INTERVAL")
    lines.append("- 天数差用 strftime('%j', col1) - strftime('%j', col2)")
    lines.append("- 生成 SQL 前，先识别问题中的时间表达，翻译为对应的 SQLite 模式")

    return "\n".join(lines)


def scan_time_keywords(question):
    """Scan question for time-related natural language keywords and suggest patterns."""
    q_lower = question.lower()
    hints = []

    patterns = [
        (r'\blast year\b', "strftime('%Y', col) = strftime('%Y', datetime(current_time, '-1 year'))"),
        (r'\bthis year\b', "strftime('%Y', col) = strftime('%Y', current_time)"),
        (r'\blast month\b', "strftime('%Y-%m', col) = strftime('%Y-%m', datetime(current_time, '-1 month'))"),
        (r'\bthis month\b', "strftime('%Y-%m', col) = strftime('%Y-%m', current_time)"),
        (r'\bsince\s+(\d+)\s+days\s+ago\b', "col >= datetime(current_time, '-\\1 days')"),
        (r'\bsince\s+(\d+)\s+months\s+ago\b', "col >= datetime(current_time, '-\\1 months')"),
        (r'\bsince\s+(\d+)\s+years\s+ago\b', "col >= datetime(current_time, '-\\1 years')"),
        (r'\bwithin\s+(\d+)\s+days?\b', "col BETWEEN ref AND datetime(ref, '+\\1 days')"),
        (r'\bwithin\s+(\d+)\s+months?\b', "col BETWEEN ref AND datetime(ref, '+\\1 months')"),
        (r'\buntil\s+(\d+)\s+days?\s+ago\b', "col <= datetime(current_time, '-\\1 days')"),
        (r'\buntil\s+(\d+)\s+months?\s+ago\b', "col <= datetime(current_time, '-\\1 months')"),
        (r'\b(first|earliest|oldest)\b', "ORDER BY col ASC LIMIT 1"),
        (r'\b(last|latest|most recent|newest)\b', "ORDER BY col DESC LIMIT 1"),
        (r'\b(second|2nd)\b.*\b(first|1st)\b', "LIMIT 1 OFFSET 1 (从早到晚排序)"),
        (r'\b(second to last|2nd to last)\b', "LIMIT 1 OFFSET 1 (从晚到早排序)"),
        (r'\bduring.*hospital\s+(stay|visit|encounter)\b', "JOIN ADMISSIONS, col BETWEEN ADMITTIME AND DISCHTIME"),
        (r'\bduring.*icu\s+(stay|visit)\b', "JOIN ICUSTAYS, col BETWEEN INTIME AND OUTTIME"),
        (r'\btoday\b', "date(col) = date(current_time)"),
        (r'\byesterday\b', "date(col) = date(current_time, '-1 day')"),
        (r'\bon\s+(\d{2})/(\d{2})/(\d{4})\b', "date(col) = '\\3-\\1-\\2'"),
        (r'\bin\s+(\d{2})/(\d{4})\b', "strftime('%Y-%m', col) = '\\2-\\1'"),
        (r'\bin\s+(\d{4})\b', "strftime('%Y', col) = '\\1'"),
    ]

    for pattern, hint in patterns:
        if re.search(pattern, q_lower):
            hints.append(f"- 检测到时间表达 '{pattern[:30]}...' → {hint}")

    if hints:
        return "## 问题时间关键词扫描\n" + "\n".join(hints)
    return ""
