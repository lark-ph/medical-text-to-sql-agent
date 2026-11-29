# prompts.py — Prompt A/B/C/D + dynamic few-shot + schema keyword hints
import re
from config import SCHEMA_MIMIC, SCHEMA_EICU

_ENHANCED_SCHEMA_CACHE = {}


# ====== Schema Loading ======

def _load_schema(db_id):
    if db_id not in _ENHANCED_SCHEMA_CACHE:
        path = SCHEMA_EICU if db_id == "eicu" else SCHEMA_MIMIC
        with open(path, "r", encoding="utf-8") as f:
            _ENHANCED_SCHEMA_CACHE[db_id] = f.read()
    return _ENHANCED_SCHEMA_CACHE[db_id]


# ====== Basic Schemas (Prompt A) ======

def build_basic_schema(db_id="mimic_iii"):
    if db_id == "eicu":
        return _EICU_BASIC_SCHEMA
    return _MIMIC_BASIC_SCHEMA


_MIMIC_BASIC_SCHEMA = """
数据库包含以下表（只列出表名和列名，无额外解释）：
PATIENTS(ROW_ID, SUBJECT_ID, GENDER, DOB, DOD)
ADMISSIONS(ROW_ID, SUBJECT_ID, HADM_ID, ADMITTIME, DISCHTIME, ADMISSION_TYPE, ADMISSION_LOCATION, DISCHARGE_LOCATION, INSURANCE, LANGUAGE, MARITAL_STATUS, ETHNICITY, AGE)
D_ICD_DIAGNOSES(ROW_ID, ICD9_CODE, SHORT_TITLE, LONG_TITLE)
D_ICD_PROCEDURES(ROW_ID, ICD9_CODE, SHORT_TITLE, LONG_TITLE)
D_LABITEMS(ROW_ID, ITEMID, LABEL)
D_ITEMS(ROW_ID, ITEMID, LABEL, LINKSTO)
DIAGNOSES_ICD(ROW_ID, SUBJECT_ID, HADM_ID, ICD9_CODE, CHARTTIME)
PROCEDURES_ICD(ROW_ID, SUBJECT_ID, HADM_ID, ICD9_CODE, CHARTTIME)
LABEVENTS(ROW_ID, SUBJECT_ID, HADM_ID, ITEMID, CHARTTIME, VALUENUM, VALUEUOM)
PRESCRIPTIONS(ROW_ID, SUBJECT_ID, HADM_ID, STARTDATE, ENDDATE, DRUG, DOSE_VAL_RX, DOSE_UNIT_RX, ROUTE)
COST(ROW_ID, SUBJECT_ID, HADM_ID, EVENT_TYPE, EVENT_ID, CHARGETIME, COST)
CHARTEVENTS(ROW_ID, SUBJECT_ID, HADM_ID, ICUSTAY_ID, ITEMID, CHARTTIME, VALUENUM, VALUEUOM)
INPUTEVENTS_CV(ROW_ID, SUBJECT_ID, HADM_ID, ICUSTAY_ID, CHARTTIME, ITEMID, AMOUNT)
OUTPUTEVENTS(ROW_ID, SUBJECT_ID, HADM_ID, ICUSTAY_ID, CHARTTIME, ITEMID, VALUE)
MICROBIOLOGYEVENTS(ROW_ID, SUBJECT_ID, HADM_ID, CHARTTIME, SPEC_TYPE_DESC, ORG_NAME)
ICUSTAYS(ROW_ID, SUBJECT_ID, HADM_ID, ICUSTAY_ID, FIRST_CAREUNIT, LAST_CAREUNIT, FIRST_WARDID, LAST_WARDID, INTIME, OUTTIME)
TRANSFERS(ROW_ID, SUBJECT_ID, HADM_ID, ICUSTAY_ID, EVENTTYPE, CAREUNIT, WARDID, INTIME, OUTTIME)

注意：这是SQLite数据库，时间列为TEXT格式。天数差用 (strftime('%j', col1) - strftime('%j', col2))。禁止DATEDIFF/INTERVAL。住院时长需加 dischtime IS NOT NULL。
"""

_EICU_BASIC_SCHEMA = """
数据库包含以下表（只列出表名和列名，无额外解释）：
patient(uniquepid, patienthealthsystemstayid, patientunitstayid, gender, age, ethnicity, hospitalid, wardid, admissionheight, admissionweight, dischargeweight, hospitaladmittime, hospitaladmitsource, unitadmittime, unitdischargetime, hospitaldischargetime, hospitaldischargestatus)
diagnosis(diagnosisid, patientunitstayid, diagnosisname, diagnosistime, icd9code)
treatment(treatmentid, patientunitstayid, treatmentname, treatmenttime)
lab(labid, patientunitstayid, labname, labresult, labresulttime)
medication(medicationid, patientunitstayid, drugname, dosage, routeadmin, drugstarttime, drugstoptime)
cost(costid, uniquepid, patienthealthsystemstayid, eventtype, eventid, chargetime, cost)
allergy(allergyid, patientunitstayid, drugname, allergyname, allergytime)
intakeoutput(intakeoutputid, patientunitstayid, cellpath, celllabel, cellvaluenumeric, intakeoutputtime)
microlab(microlabid, patientunitstayid, culturesite, organism, culturetakentime)
vitalperiodic(vitalperiodicid, patientunitstayid, temperature, sao2, heartrate, respiration, systemicsystolic, systemicdiastolic, systemicmean, observationtime)

注意：这是SQLite数据库，时间列为TEXT格式。患者标识: uniquepid, 入院标识: patienthealthsystemstayid, ICU停留标识: patientunitstayid。lab/medication 直接按名称查询（labname/drugname），无需 ITEMID 映射。vitalperiodic 生命体征列直接查询（temperature/sao2/heartrate等）。禁止DATEDIFF/INTERVAL。
"""


# ====== DB-specific System Prompt ======

def _get_db_system_prompt(db_id):
    if db_id == "eicu":
        return (
            "你是一个eICU数据库SQL生成助手。严格根据schema生成SQL语句。\n"
            "eICU与MIMIC不同——没有ITEMID映射表，所有查询按名称直接匹配。\n"
            "关键查询模式（必须遵循）：\n"
            "  患者查询: SELECT col FROM patient WHERE uniquepid = 'xxx-xxxxx'\n"
            "  药物查询: SELECT routeadmin/dosage FROM medication WHERE drugname = 'drug name' 或 LOWER(drugname) LIKE '%keyword%'\n"
            "  实验室: SELECT labname, labresult FROM lab WHERE LOWER(labname) LIKE '%keyword%' AND patientunitstayid IN (SELECT patientunitstayid FROM patient WHERE uniquepid = 'xxx')\n"
            "  生命体征: SELECT heartrate/temperature/sao2/respiration/systemicsystolic/systemicdiastolic/systemicmean FROM vitalperiodic WHERE patientunitstayid IN (...)\n"
            "  微生物: SELECT culturesite, organism FROM microlab WHERE patientunitstayid IN (...)\n"
            "  摄入输出: SELECT celllabel, cellvaluenumeric FROM intakeoutput WHERE patientunitstayid IN (...)\n"
            "  诊断: SELECT diagnosisname FROM diagnosis WHERE patientunitstayid IN (...) AND LOWER(diagnosisname) LIKE '%keyword%'\n"
            "  费用: SELECT cost FROM cost WHERE uniquepid = 'xxx' AND LOWER(eventtype) = 'medication'\n"
            "  过敏: SELECT drugname, allergyname FROM allergy WHERE patientunitstayid IN (...)\n"
            "  多表关联: 通过 patientunitstayid 连接 patient, diagnosis, treatment, lab, medication, allergy, intakeoutput, microlab, vitalperiodic\n"
            "            通过 uniquepid 或 patienthealthsystemstayid 连接 patient, cost\n"
            "规则：\n"
            "1. 禁止编造表名或列名，只用schema中出现的\n"
            "2. uniquepid 是患者ID, patienthealthsystemstayid 是入院ID, patientunitstayid 是ICU停留ID\n"
            "3. 只输出一句SQL，不要解释\n"
            "4. 时间列为TEXT格式。天数差: strftime('%j', col1)-strftime('%j', col2)。禁止DATEDIFF/DATEADD/INTERVAL\n"
            "   「last year」→ strftime('%Y', col) = strftime('%Y', datetime(current_time, '-1 year'))\n"
            "   「this year」→ strftime('%Y', col) = strftime('%Y', current_time)\n"
            "   「last month」→ strftime('%Y-%m', col) = strftime('%Y-%m', datetime(current_time, '-1 month'))\n"
            "   「N days ago」→ col >= datetime(current_time, '-N days')\n"
            "   「first/last」→ ORDER BY col ASC/DESC LIMIT 1\n"
            "   「within N days」→ col BETWEEN ref AND datetime(ref, '+N days')\n"
            "5. 住院时长需 hospitaldischargetime IS NOT NULL"
        )
    else:
        return (
            "你是一个专业的SQL生成助手。请严格根据下面提供的数据库schema生成SQL语句。\n"
            "重要规则：\n"
            "1. 只能使用schema中列出的表名和列名，绝对禁止编造或猜测任何不存在的表名或列名\n"
            "2. 如果schema中找不到对应的表或列，检查是否有同义的表/列可以使用\n"
            "3. 按名称查找项目(ITEMID)的方法：\n"
            "   - 监护/输出/输入项目(chartevents/outputevents/inputevents_cv中的itemid)：使用D_ITEMS表，\n"
            "     必须同时匹配label和linksto列。linksto指示该ITEMID属于哪张表(chartevents/outputevents/inputevents_cv/microbiologyevents)\n"
            "     模板：itemid IN (SELECT itemid FROM d_items WHERE LOWER(label) LIKE '%关键词%' AND linksto = 'chartevents')\n"
            "   - 实验室检查项目(labevents中的itemid)：使用D_LABITEMS表（无linksto列）\n"
            "     模板：itemid IN (SELECT itemid FROM d_labitems WHERE LOWER(label) LIKE '%关键词%')\n"
            "   - 处方药物(prescriptions中的drug)：不使用ITEMID，直接 drug = '药物名' 或 LOWER(drug) LIKE '%关键词%'\n"
            "   - 微生物检查(microbiologyevents)：spec_type_desc(样本类型)和org_name(微生物名)直接查询，不用ITEMID\n"
            "4. 所有患者标识统一使用 SUBJECT_ID，入院标识使用 HADM_ID，ICU停留标识使用 ICUSTAY_ID\n"
            "5. 只输出一句SQL语句，不要任何解释或markdown格式\n"
            "6. 【重要】这是SQLite数据库。所有时间列都是TEXT类型（格式如'2105-12-26 23:59:00'）。\n"
            "   - 天数差：(strftime('%j', col1) - strftime('%j', col2))，strftime('%j')返回一年中的第几天(001-366)\n"
            "   - 禁止使用DATEDIFF、DATEADD、DATE_PART、INTERVAL——SQLite中不存在这些函数\n"
            "   - 相对时间翻译规则（严格执行）：\n"
            "     「last year」→ strftime('%Y', col) = strftime('%Y', datetime(current_time, '-1 year'))\n"
            "     「this year」→ strftime('%Y', col) = strftime('%Y', current_time)\n"
            "     「last month」→ strftime('%Y-%m', col) = strftime('%Y-%m', datetime(current_time, '-1 month'))\n"
            "     「N months ago」→ col <= datetime(current_time, '-N months')\n"
            "     「since N days ago」→ col >= datetime(current_time, '-N days')\n"
            "     「within N days after X」→ col BETWEEN X AND datetime(X, '+N days')\n"
            "     「on or until YYYY-MM-DD」→ col <= 'YYYY-MM-DD 23:59:59' 或 date(col) <= 'YYYY-MM-DD'\n"
            "     「first / last」→ ORDER BY col ASC/DESC LIMIT 1\n"
            "7. 查询住院时长(admissions)时，需要加上 dischtime IS NOT NULL 条件排除未出院的记录\n"
            "8. 若schema较长，请先快速扫描确定问题涉及哪2-3张核心表，精读对应表的列定义，不要被无关表分散注意力。\n"
            "   典型表关联关系：\n"
            "   - 查患者信息 → PATIENTS（SUBJECT_ID外键连接所有表）\n"
            "   - 查住院记录 → ADMISSIONS（含SUBJECT_ID+HADM_ID）\n"
            "   - 查ICU停留 → ICUSTAYS（含HADM_ID+ICUSTAY_ID）\n"
            "   - 查监护数据 → CHARTEVENTS（含ICUSTAY_ID+ITEMID，ITEMID通过D_ITEMS解析）\n"
            "   - 查实验室 → LABEVENTS（含HADM_ID+ITEMID，ITEMID通过D_LABITEMS解析）\n"
            "   - 查处方 → PRESCRIPTIONS（含HADM_ID+DRUG，不需要ITEMID）\n"
            "   - 查微生物 → MICROBIOLOGYEVENTS（含HADM_ID+SPEC_TYPE_DESC+ORG_NAME）"
        )


# ====== Few-shot Examples (Prompt C) ======

TIME_FEWSHOT = """
-- 示例1: 实验室检查（D_LABITEMS子查询 + 时间排序）
问题：What lab test was administered for the first time to patient 9338?
SQL：
SELECT di.label AS lab_test_name
FROM labevents l
JOIN d_labitems di ON l.itemid = di.itemid
WHERE l.subject_id = 9338
ORDER BY l.charttime ASC
LIMIT 1;

-- 示例2: 处方药物查询（prescriptions.drug + 相对时间 last year）
问题：Has patient 18677 been prescribed any medication last year?
SQL：
SELECT COUNT(*) > 0
FROM prescriptions
WHERE subject_id = 18677
  AND strftime('%Y', startdate) = strftime('%Y', datetime(current_time, '-1 year'));

-- 示例3: 监护项目查询（D_ITEMS + linksto + 子查询）
问题：Find the maximum arterial BP mean for patient 1815 since 1185 days ago.
SQL：
SELECT MAX(ce.valuenum) AS max_arterial_bp_mean
FROM chartevents ce
JOIN d_items di ON ce.itemid = di.itemid
WHERE ce.subject_id = 1815
  AND LOWER(di.label) = 'arterial bp mean'
  AND di.linksto = 'chartevents'
  AND ce.charttime >= datetime(current_time, '-1185 days');

-- 示例4: 聚合统计（COUNT + GROUP BY + ORDER BY + LIMIT）
问题：What are the five most common microbiology tests that patients had?
SQL：
SELECT spec_type_desc, COUNT(*) AS cnt
FROM microbiologyevents
WHERE spec_type_desc IS NOT NULL
GROUP BY spec_type_desc
ORDER BY cnt DESC
LIMIT 5;

-- 示例5: 计算住院时长（strftime('%j')天数差）
问题：Calculate the duration of stay for patient 75581's last hospital stay.
SQL：
SELECT strftime('%j', dischtime) - strftime('%j', admittime) AS length_of_stay
FROM admissions
WHERE subject_id = 75581
  AND dischtime IS NOT NULL
ORDER BY admittime DESC
LIMIT 1;

-- 示例6: 时间偏移（datetime + within N days after）
问题：Which patients were readmitted within 30 days after discharge?
SQL：
SELECT DISTINCT a1.subject_id
FROM admissions a1
JOIN admissions a2 ON a1.subject_id = a2.subject_id
WHERE a1.hadm_id <> a2.hadm_id
  AND a2.admittime > a1.dischtime
  AND a2.admittime <= datetime(a1.dischtime, '+30 days');

-- 示例7: 复杂相对时间（this year + 药物）
问题：Has any medication been prescribed to patient 18237 this year?
SQL：
SELECT COUNT(*) > 0
FROM prescriptions
WHERE subject_id = 18237
  AND strftime('%Y', startdate) = strftime('%Y', current_time);
"""


# ====== Prompt D: Schema Keyword Hints ======

SCHEMA_KEYWORD_MAP = [
    ("gender", "PATIENTS.GENDER (值: 'M'/'F')"),
    ("sex", "PATIENTS.GENDER"),
    ("male", "PATIENTS.GENDER = 'M'"),
    ("female", "PATIENTS.GENDER = 'F'"),
    (" age ", "ADMISSIONS.AGE 或根据 PATIENTS.DOB 计算"),
    ("birth", "PATIENTS.DOB (出生日期)"),
    ("death", "PATIENTS.DOD (死亡日期, NULL=存活)"),
    ("died", "PATIENTS.DOD IS NOT NULL"),
    ("marital", "ADMISSIONS.MARITAL_STATUS"),
    ("married", "ADMISSIONS.MARITAL_STATUS"),
    ("ethnicity", "ADMISSIONS.ETHNICITY"),
    ("insurance", "ADMISSIONS.INSURANCE"),
    ("language", "ADMISSIONS.LANGUAGE"),
    ("admission type", "ADMISSIONS.ADMISSION_TYPE (如 'EMERGENCY', 'ELECTIVE')"),
    ("emergency", "ADMISSIONS.ADMISSION_TYPE = 'EMERGENCY'"),
    ("admitted", "ADMISSIONS.ADMITTIME"),
    ("admission", "ADMISSIONS (ADMITTIME, DISCHTIME, ADMISSION_TYPE)"),
    ("discharge", "ADMISSIONS.DISCHTIME, ADMISSIONS.DISCHARGE_LOCATION"),
    ("length of stay", "strftime('%j', DISCHTIME) - strftime('%j', ADMITTIME), 需 DISCHTIME IS NOT NULL"),
    ("duration of stay", "strftime('%j', DISCHTIME) - strftime('%j', ADMITTIME), 需 DISCHTIME IS NOT NULL"),
    ("hospital stay", "ADMISSIONS (HADM_ID 关联住院)"),
    ("hospital visit", "ADMISSIONS (按 SUBJECT_ID + ADMITTIME 查询)"),
    ("readmission", "ADMISSIONS a1 JOIN ADMISSIONS a2 ON subject_id, a1.hadm_id != a2.hadm_id"),
    ("readmitted", "ADMISSIONS a1 JOIN ADMISSIONS a2 (同SUBJECT_ID, 不同HADM_ID)"),
    ("lab test", "LABEVENTS + D_LABITEMS (ITEMID关联, D_LABITEMS.LABEL为项目名)"),
    ("laboratory", "LABEVENTS + D_LABITEMS"),
    ("po2", "D_LABITEMS WHERE LOWER(LABEL) LIKE '%po2%'"),
    ("blood", "如果是血气分析: D_LABITEMS WHERE LOWER(LABEL) LIKE '%blood%'"),
    ("calculated", "可能是计算值, 检查 D_LABITEMS.LABEL 或 D_ITEMS.LABEL"),
    ("arterial bp", "CHARTEVENTS + D_ITEMS WHERE LOWER(LABEL) LIKE '%arterial bp%' AND linksto='chartevents'"),
    ("blood pressure", "CHARTEVENTS + D_ITEMS WHERE LOWER(LABEL) LIKE '%blood pressure%' AND linksto='chartevents'"),
    ("heart rate", "CHARTEVENTS + D_ITEMS WHERE LOWER(LABEL) LIKE '%heart rate%' AND linksto='chartevents'"),
    ("temperature", "CHARTEVENTS + D_ITEMS WHERE LOWER(LABEL) LIKE '%temperature%' AND linksto='chartevents'"),
    ("respiratory", "CHARTEVENTS + D_ITEMS WHERE LOWER(LABEL) LIKE '%respiratory%' AND linksto='chartevents'"),
    ("bp mean", "CHARTEVENTS + D_ITEMS WHERE LOWER(LABEL) LIKE '%bp mean%' AND linksto='chartevents'"),
    ("vital", "CHARTEVENTS (VALUENUM=测量值, VALUEUOM=单位)"),
    ("drug", "PRESCRIPTIONS.DRUG (直接按名称, 不需要ITEMID)"),
    ("medication", "PRESCRIPTIONS (DRUG, STARTDATE, ENDDATE, DOSE_VAL_RX)"),
    ("prescribed", "PRESCRIPTIONS (DRUG, STARTDATE)"),
    ("prescription", "PRESCRIPTIONS"),
    ("dose", "PRESCRIPTIONS.DOSE_VAL_RX, DOSE_UNIT_RX"),
    ("route", "PRESCRIPTIONS.ROUTE"),
    ("microbiology test", "MICROBIOLOGYEVENTS (SPEC_TYPE_DESC, ORG_NAME)"),
    ("microbiology", "MICROBIOLOGYEVENTS (SPEC_TYPE_DESC样本类型, ORG_NAME微生物名)"),
    ("culture", "MICROBIOLOGYEVENTS (SPEC_TYPE_DESC, ORG_NAME)"),
    ("organism", "MICROBIOLOGYEVENTS.ORG_NAME"),
    ("specimen", "MICROBIOLOGYEVENTS.SPEC_TYPE_DESC"),
    ("tissue", "MICROBIOLOGYEVENTS WHERE LOWER(SPEC_TYPE_DESC) LIKE '%tissue%'"),
    ("csf", "MICROBIOLOGYEVENTS WHERE LOWER(SPEC_TYPE_DESC) LIKE '%csf%'"),
    ("spinal", "MICROBIOLOGYEVENTS WHERE LOWER(SPEC_TYPE_DESC) LIKE '%spinal%'"),
    ("icu", "ICUSTAYS (ICUSTAY_ID, FIRST_CAREUNIT, LAST_CAREUNIT, INTIME, OUTTIME)"),
    ("intensive care", "ICUSTAYS + CHARTEVENTS (通过ICUSTAY_ID关联)"),
    ("careunit", "ICUSTAYS.FIRST_CAREUNIT 或 TRANSFERS.CAREUNIT"),
    ("diagnosis", "DIAGNOSES_ICD + D_ICD_DIAGNOSES (ICD9_CODE关联, SHORT_TITLE/LONG_TITLE)"),
    ("procedure", "PROCEDURES_ICD + D_ICD_PROCEDURES"),
    ("icd", "D_ICD_DIAGNOSES / D_ICD_PROCEDURES (ICD9_CODE)"),
    ("urine out", "OUTPUTEVENTS + D_ITEMS WHERE LOWER(LABEL) LIKE '%urine%' AND linksto='outputevents'"),
    ("foley", "OUTPUTEVENTS + D_ITEMS WHERE LOWER(LABEL) LIKE '%foley%'"),
    ("output", "OUTPUTEVENTS (VALUE=输出量, ITEMID通过D_ITEMS解析)"),
    ("input", "INPUTEVENTS_CV (AMOUNT=输入量, ITEMID通过D_ITEMS解析)"),
    ("intake", "INPUTEVENTS_CV (AMOUNT, ITEMID通过D_ITEMS解析)"),
    ("cost", "COST (EVENT_TYPE, CHARGETIME, COST)"),
    ("charge", "COST.CHARGETIME, COST.COST"),
    ("transfer", "TRANSFERS (EVENTTYPE, CAREUNIT, WARDID, INTIME, OUTTIME)"),
    ("ward", "TRANSFERS.WARDID"),
    ("last year", "strftime('%Y', col) = strftime('%Y', datetime(current_time, '-1 year'))"),
    ("this year", "strftime('%Y', col) = strftime('%Y', current_time)"),
    ("last month", "strftime('%Y-%m', col) = strftime('%Y-%m', datetime(current_time, '-1 month'))"),
    ("within", "col <= datetime(ref_col, '+N days')"),
    ("since", "col >= datetime(current_time, '-N days')"),
    ("until", "col <= 'YYYY-MM-DD 23:59:59'"),
    ("most common", "GROUP BY + COUNT(*) + ORDER BY COUNT(*) DESC + LIMIT N"),
    ("five most", "GROUP BY + COUNT(*) DESC + LIMIT 5"),
    ("how many", "SELECT COUNT(*), 通常需要 GROUP BY"),
    ("number of", "COUNT(*), 可能需要 DISTINCT"),
    ("count the number", "SELECT COUNT(DISTINCT ...) 或 COUNT(*)"),
    ("average", "AVG()"),
    ("maximum", "MAX()"),
    ("minimum", "MIN()"),
    ("total", "SUM()"),
    ("first", "ORDER BY col ASC LIMIT 1"),
    ("last", "ORDER BY col DESC LIMIT 1"),
    ("most recent", "ORDER BY col DESC LIMIT 1"),
    ("earliest", "ORDER BY col ASC LIMIT 1"),
    ("latest", "ORDER BY col DESC LIMIT 1"),
    ("second", "ORDER BY col ASC LIMIT 1 OFFSET 1 (第二早)"),
]


# ====== Prompt D: Dynamic Example Pool (Gold SQL) ======

EXAMPLE_POOL = [
    # === mimic_iii gold examples ===
    {"question": "How many hours have passed since patient 22648 was admitted to the hospital?",
     "sql": "select 24 * ( strftime('%j',current_time) - strftime('%j',admissions.admittime) ) from admissions where admissions.subject_id = 22648 and admissions.dischtime is null",
     "keywords": ["mimic_iii", "gold"]},
    {"question": "When was the first hospital admission time for patient 27656, admitted via ER admit, until 2 years ago?",
     "sql": "select admissions.admittime from admissions where admissions.subject_id = 27656 and admissions.admission_location = 'emergency room admit' and datetime(admissions.admittime) <= datetime(current_time,'-2 year') order by admissions.admittime asc limit 1",
     "keywords": ["mimic_iii", "gold"]},
    {"question": "What is the number of patients who have had an op red-int fix tib/fibula procedure in this year?",
     "sql": "select count( distinct admissions.subject_id ) from admissions where admissions.hadm_id in ( select procedures_icd.hadm_id from procedures_icd where procedures_icd.icd9_code = ( select d_icd_procedures.icd9_code from d_icd_procedures where d_icd_procedures.short_title = 'op red-int fix tib/fibul' ) and datetime(procedures_icd.charttime,'start of year') = datetime(current_time,'start of year','-0 year') )",
     "keywords": ["mimic_iii", "gold"]},
    {"question": "Could you provide the number of patients diagnosed with malignant ascites since 2 years ago?",
     "sql": "select count( distinct admissions.subject_id ) from admissions where admissions.hadm_id in ( select diagnoses_icd.hadm_id from diagnoses_icd where diagnoses_icd.icd9_code = ( select d_icd_diagnoses.icd9_code from d_icd_diagnoses where d_icd_diagnoses.short_title = 'malignant ascites' ) and datetime(diagnoses_icd.charttime) >= datetime(current_time,'-2 year') )",
     "keywords": ["mimic_iii", "gold"]},
    {"question": "Can you tell me the number of patients who were diagnosed with acute coronary syndrome with ac on chr syst hrt fail and did not return to the hospital within the same month since 2105?",
     "sql": "select ( select count( distinct t1.subject_id ) from ( select admissions.subject_id, diagnoses_icd.charttime from diagnoses_icd join admissions on diagnoses_icd.hadm_id = admissions.hadm_id where diagnoses_icd.icd9_code = ( select d_icd_diagnoses.icd9_code from d_icd_diagnoses where d_icd_diagnoses.short_title = 'ac on chr syst hrt fail' ) and strftime('%y',diagnoses_icd.charttime) >= '2105' ) as t1 ) - ( select count( distinct t2.subject_id ) from ( select admissions.subject_id, diagnoses_icd.charttime from diagnoses_icd join admissions on diagnoses_icd.hadm_id = admissions.hadm_id where diagnoses_icd.icd9_code = ( select d_icd_diagnoses.icd9_code from d_icd_diagnoses where d_icd_diagnoses.short_title = 'ac on chr syst hrt fail' ) and strftime('%y',diagnoses_icd.charttime) >= '2105' ) as t2 join admissions on t2.subject_id = admissions.subject_id where t2.charttime < admissions.admittime and strftime('%y',admissions.admittime) >= '2105' and datetime(t2.charttime,'start of month') = datetime(admissions.admittime,'start of month') )",
     "keywords": ["mimic_iii", "gold"]},
    {"question": "How many times has patient 84286 undergone transab sm bowel endosc on or until 2104?",
     "sql": "select count(*) from procedures_icd where procedures_icd.icd9_code = ( select d_icd_procedures.icd9_code from d_icd_procedures where d_icd_procedures.short_title = 'transab sm bowel endosc' ) and procedures_icd.hadm_id in ( select admissions.hadm_id from admissions where admissions.subject_id = 84286 ) and strftime('%y',procedures_icd.charttime) <= '2104'",
     "keywords": ["mimic_iii", "gold"]},
    {"question": "Has docusate sodium, potassium chloride, or spironolactone been prescribed to patient 61527 in the last year?",
     "sql": "select count(*)>0 from prescriptions where prescriptions.hadm_id in ( select admissions.hadm_id from admissions where admissions.subject_id = 61527 ) and prescriptions.drug in ( 'docusate sodium', 'potassium chloride', 'spironolactone' ) and datetime(prescriptions.startdate,'start of year') = datetime(current_time,'start of year','-1 year')",
     "keywords": ["mimic_iii", "gold"]},
    {"question": "For patients who were prescribed vancomycin hcl in 2100, what are the top three most frequently prescribed drugs that followed during the same hospital encounter?",
     "sql": "select t3.drug from ( select t2.drug, dense_rank() over ( order by count(*) desc ) as c1 from ( select admissions.subject_id, prescriptions.startdate, admissions.hadm_id from prescriptions join admissions on prescriptions.hadm_id = admissions.hadm_id where prescriptions.drug = 'vancomycin hcl' and strftime('%y',prescriptions.startdate) = '2100' ) as t1 join ( select admissions.subject_id, prescriptions.drug, prescriptions.startdate, admissions.hadm_id from prescriptions join admissions on prescriptions.hadm_id = admissions.hadm_id where strftime('%y',prescriptions.startdate) = '2100' ) as t2 on t1.subject_id = t2.subject_id where t1.startdate < t2.startdate and t1.hadm_id = t2.hadm_id group by t2.drug ) as t3 where t3.c1 <= 3",
     "keywords": ["mimic_iii", "gold"]},
    {"question": "Has there been any microbiology test result for patient 65786 during their first hospital visit?",
     "sql": "select count(*)>0 from microbiologyevents where microbiologyevents.hadm_id in ( select admissions.hadm_id from admissions where admissions.subject_id = 65786 and admissions.dischtime is not null order by admissions.admittime asc limit 1 )",
     "keywords": ["mimic_iii", "gold"]},
    {"question": "Does patient 6374 have any organisms that were identified in his most recent MRSA screen microbiology test during his last hospital visit?",
     "sql": "select count(*)>0 from microbiologyevents where microbiologyevents.hadm_id in ( select admissions.hadm_id from admissions where admissions.subject_id = 6374 and admissions.dischtime is not null order by admissions.admittime desc limit 1 ) and microbiologyevents.spec_type_desc = 'mrsa screen' and microbiologyevents.org_name is not null order by microbiologyevents.charttime desc limit 1",
     "keywords": ["mimic_iii", "gold"]},
    {"question": "What drug was last given to patient 75762 until 07/2101?",
     "sql": "select prescriptions.drug from prescriptions where prescriptions.hadm_id in ( select admissions.hadm_id from admissions where admissions.subject_id = 75762 ) and strftime('%y-%m',prescriptions.startdate) <= '2101-07' order by prescriptions.startdate desc limit 1",
     "keywords": ["mimic_iii", "gold"]},
    {"question": "When was the first microbiology test administered to patient 54825 in 12/last year?",
     "sql": "select microbiologyevents.charttime from microbiologyevents where microbiologyevents.hadm_id in ( select admissions.hadm_id from admissions where admissions.subject_id = 54825 ) and datetime(microbiologyevents.charttime,'start of year') = datetime(current_time,'start of year','-1 year') and strftime('%m',microbiologyevents.charttime) = '12' order by microbiologyevents.charttime asc limit 1",
     "keywords": ["mimic_iii", "gold"]},
    {"question": "When did patient 32351 last have the minimum creatine kinase (CK) since 09/2103?",
     "sql": "select labevents.charttime from labevents where labevents.hadm_id in ( select admissions.hadm_id from admissions where admissions.subject_id = 32351 ) and labevents.itemid in ( select d_labitems.itemid from d_labitems where d_labitems.label = 'creatine kinase (ck)' ) and strftime('%y-%m',labevents.charttime) >= '2103-09' order by labevents.valuenum asc, labevents.charttime desc limit 1",
     "keywords": ["mimic_iii", "gold"]},
    {"question": "Can you calculate the length of stay for patient 74624's first hospital admission?",
     "sql": "select strftime('%j',admissions.dischtime) - strftime('%j',admissions.admittime) from admissions where admissions.subject_id = 74624 and admissions.dischtime is not null order by admissions.admittime asc limit 1",
     "keywords": ["mimic_iii", "gold"]},
    {"question": "Can you tell me the duration of patient 4718's last hospital stay?",
     "sql": "select strftime('%j',admissions.dischtime) - strftime('%j',admissions.admittime) from admissions where admissions.subject_id = 4718 and admissions.dischtime is not null order by admissions.admittime desc limit 1",
     "keywords": ["mimic_iii", "gold"]},
    {"question": "What medication was first prescribed to patient 88404 via the PB route since 134 months ago?",
     "sql": "select prescriptions.drug from prescriptions where prescriptions.hadm_id in ( select admissions.hadm_id from admissions where admissions.subject_id = 88404 ) and prescriptions.route = 'pb' and datetime(prescriptions.startdate) >= datetime(current_time,'-134 month') order by prescriptions.startdate asc limit 1",
     "keywords": ["mimic_iii", "gold"]},
    {"question": "How many days have passed since patient 1561 was admitted to the ICU?",
     "sql": "select 1 * ( strftime('%j',current_time) - strftime('%j',icustays.intime) ) from icustays where icustays.hadm_id in ( select admissions.hadm_id from admissions where admissions.subject_id = 1561 ) and icustays.outtime is null",
     "keywords": ["mimic_iii", "gold"]},
    {"question": "How much montelukast sodium has been prescribed to patient 40059 in total during this month?",
     "sql": "select sum(prescriptions.dose_val_rx) from prescriptions where prescriptions.hadm_id in ( select admissions.hadm_id from admissions where admissions.subject_id = 40059 ) and prescriptions.drug = 'montelukast sodium' and datetime(prescriptions.startdate,'start of month') = datetime(current_time,'start of month','-0 month')",
     "keywords": ["mimic_iii", "gold"]},
    # === eicu gold examples ===
    {"question": "Has patient 015-58787 received any procedure on the current hospital visit?",
     "sql": "select count(*)>0 from treatment where treatment.patientunitstayid in ( select patient.patientunitstayid from patient where patient.patienthealthsystemstayid in ( select patient.patienthealthsystemstayid from patient where patient.uniquepid = '015-58787' and patient.hospitaldischargetime is null ) )",
     "keywords": ["eicu", "gold"]},
    {"question": "Retrieve the top four most common lab tests for patients aged 60 or above in this year.",
     "sql": "select t1.labname from ( select lab.labname, dense_rank() over ( order by count(*) desc ) as c1 from lab where lab.patientunitstayid in ( select patient.patientunitstayid from patient where patient.age >= 60 ) and datetime(lab.labresulttime,'start of year') = datetime(current_time,'start of year','-0 year') group by lab.labname ) as t1 where t1.c1 <= 4",
     "keywords": ["eicu", "gold"]},
    {"question": "What procedure did patient 022-6959 first have since 5 years ago?",
     "sql": "select treatment.treatmentname from treatment where treatment.patientunitstayid in ( select patient.patientunitstayid from patient where patient.patienthealthsystemstayid in ( select patient.patienthealthsystemstayid from patient where patient.uniquepid = '022-6959' ) ) and datetime(treatment.treatmenttime) >= datetime(current_time,'-5 year') order by treatment.treatmenttime asc limit 1",
     "keywords": ["eicu", "gold"]},
    {"question": "How many patients were diagnosed with a change in mental status during the same hospital visit after receiving antibiotics - cephalosporin, until 2104?",
     "sql": "select count( distinct t1.uniquepid ) from ( select patient.uniquepid, treatment.treatmenttime, patient.patienthealthsystemstayid from treatment join patient on treatment.patientunitstayid = patient.patientunitstayid where treatment.treatmentname = 'antibiotics - cephalosporin' and strftime('%y',treatment.treatmenttime) <= '2104' ) as t1 join ( select patient.uniquepid, diagnosis.diagnosistime, patient.patienthealthsystemstayid from diagnosis join patient on diagnosis.patientunitstayid = patient.patientunitstayid where diagnosis.diagnosisname = 'change in mental status' and strftime('%y',diagnosis.diagnosistime) <= '2104' ) as t2 where t1.treatmenttime < t2.diagnosistime and t1.patienthealthsystemstayid = t2.patienthealthsystemstayid",
     "keywords": ["eicu", "gold"]},
    {"question": "What are the three common intakes in 2105?",
     "sql": "select t1.celllabel from ( select intakeoutput.celllabel, dense_rank() over ( order by count(*) desc ) as c1 from intakeoutput where intakeoutput.cellpath like '%intake%' and strftime('%y',intakeoutput.intakeoutputtime) = '2105' group by intakeoutput.celllabel ) as t1 where t1.c1 <= 3",
     "keywords": ["eicu", "gold"]},
    {"question": "For patients who were prescribed zolpidem tartrate 5 mg po tabs, what are the three most commonly ordered drugs at the same time a year before?",
     "sql": "select t3.drugname from ( select t2.drugname, dense_rank() over ( order by count(*) desc ) as c1 from ( select patient.uniquepid, medication.drugstarttime from medication join patient on medication.patientunitstayid = patient.patientunitstayid where medication.drugname = 'zolpidem tartrate 5 mg po tabs' and datetime(medication.drugstarttime,'start of year') = datetime(current_time,'start of year','-1 year') ) as t1 join ( select patient.uniquepid, medication.drugname, medication.drugstarttime from medication join patient on medication.patientunitstayid = patient.patientunitstayid where datetime(medication.drugstarttime,'start of year') = datetime(current_time,'start of year','-1 year') ) as t2 on t1.uniquepid = t2.uniquepid where datetime(t1.drugstarttime) = datetime(t2.drugstarttime) group by t2.drugname ) as t3 where t3.c1 <= 3",
     "keywords": ["eicu", "gold"]},
    {"question": "Tell me the average total hospital cost that involves triglycerides since 2104.",
     "sql": "select avg(t1.c1) from ( select sum(cost.cost) as c1 from cost where cost.patienthealthsystemstayid in ( select patient.patienthealthsystemstayid from patient where patient.patientunitstayid in ( select lab.patientunitstayid from lab where lab.labname = 'triglycerides' ) ) and strftime('%y',cost.chargetime) >= '2104' group by cost.patienthealthsystemstayid ) as t1",
     "keywords": ["eicu", "gold"]},
    {"question": "Count the number of patients who have had an antibacterials - aminoglycoside procedure performed two or more times until 1 year ago.",
     "sql": "select count( distinct t1.uniquepid ) from ( select patient.uniquepid, count(*) as c1 from patient where patient.patientunitstayid = ( select treatment.patientunitstayid from treatment where treatment.treatmentname = 'antibacterials - aminoglycoside' and datetime(treatment.treatmenttime) <= datetime(current_time,'-1 year') ) group by patient.uniquepid ) as t1 where t1.c1 >= 2",
     "keywords": ["eicu", "gold"]},
    {"question": "What is the monthly maximum respiration rate for patient 017-61209 in the first hospital encounter?",
     "sql": "select max(vitalperiodic.respiration) from vitalperiodic where vitalperiodic.patientunitstayid in ( select patient.patientunitstayid from patient where patient.patienthealthsystemstayid in ( select patient.patienthealthsystemstayid from patient where patient.uniquepid = '017-61209' and patient.hospitaldischargetime is not null order by patient.hospitaladmittime asc limit 1 ) ) and vitalperiodic.respiration is not null group by strftime('%y-%m',vitalperiodic.observationtime)",
     "keywords": ["eicu", "gold"]},
    {"question": "What was the name of the organism found during patient 031-4987's last hospital encounter in the first blood, venipuncture microbiology test?",
     "sql": "select microlab.organism from microlab where microlab.patientunitstayid in ( select patient.patientunitstayid from patient where patient.patienthealthsystemstayid in ( select patient.patienthealthsystemstayid from patient where patient.uniquepid = '031-4987' and patient.hospitaldischargetime is not null order by patient.hospitaladmittime desc limit 1 ) ) and microlab.culturesite = 'blood, venipuncture' order by microlab.culturetakentime asc limit 1",
     "keywords": ["eicu", "gold"]},
    {"question": "How many times does patient 027-32001 receive continuous infusion meds medication intake in 12/this year?",
     "sql": "select count(*) from intakeoutput where intakeoutput.patientunitstayid in ( select patient.patientunitstayid from patient where patient.patienthealthsystemstayid in ( select patient.patienthealthsystemstayid from patient where patient.uniquepid = '027-32001' ) ) and intakeoutput.cellpath like '%intake%' and intakeoutput.celllabel = 'continuous infusion meds' and datetime(intakeoutput.intakeoutputtime,'start of year') = datetime(current_time,'start of year','-0 year') and strftime('%m',intakeoutput.intakeoutputtime) = '12'",
     "keywords": ["eicu", "gold"]},
    {"question": "What medication was prescribed for patient 022-44805 during the same hospital visit after being diagnosed with acute renal failure - due to hypovolemia/decreased circulating volume since 53 months ago?",
     "sql": "select t2.drugname from ( select patient.uniquepid, diagnosis.diagnosistime, patient.patienthealthsystemstayid from diagnosis join patient on diagnosis.patientunitstayid = patient.patientunitstayid where patient.patienthealthsystemstayid in ( select patient.patienthealthsystemstayid from patient where patient.uniquepid = '022-44805' ) and diagnosis.diagnosisname = 'acute renal failure - due to hypovolemia/decreased circulating volume' and datetime(diagnosis.diagnosistime) >= datetime(current_time,'-53 month') ) as t1 join ( select patient.uniquepid, medication.drugname, medication.drugstarttime, patient.patienthealthsystemstayid from medication join patient on medication.patientunitstayid = patient.patientunitstayid where patient.patienthealthsystemstayid in ( select patient.patienthealthsystemstayid from patient where patient.uniquepid = '022-44805' ) and datetime(medication.drugstarttime) >= datetime(current_time,'-53 month') ) as t2 on t1.uniquepid = t2.uniquepid where t1.diagnosistime < t2.drugstarttime and t1.patienthealthsystemstayid = t2.patienthealthsystemstayid",
     "keywords": ["eicu", "gold"]},
    {"question": "Get me the daily average heartrate for patient 012-29464 in 10/2101.",
     "sql": "select avg(vitalperiodic.heartrate) from vitalperiodic where vitalperiodic.patientunitstayid in ( select patient.patientunitstayid from patient where patient.patienthealthsystemstayid in ( select patient.patienthealthsystemstayid from patient where patient.uniquepid = '012-29464' ) ) and vitalperiodic.heartrate is not null and strftime('%y-%m',vitalperiodic.observationtime) = '2101-10' group by strftime('%y-%m-%d',vitalperiodic.observationtime)",
     "keywords": ["eicu", "gold"]},
    {"question": "Tell me the length of stay for patient 011-58352's last hospital admission.",
     "sql": "select strftime('%j',patient.hospitaldischargetime) - strftime('%j',patient.hospitaladmittime) from patient where patient.uniquepid = '011-58352' and patient.hospitaladmittime is not null order by patient.hospitaladmittime desc limit 1",
     "keywords": ["eicu", "gold"]},
    {"question": "What is the daily minimum SaO2 for patient 022-67644 since 02/2103?",
     "sql": "select min(vitalperiodic.sao2) from vitalperiodic where vitalperiodic.patientunitstayid in ( select patient.patientunitstayid from patient where patient.patienthealthsystemstayid in ( select patient.patienthealthsystemstayid from patient where patient.uniquepid = '022-67644' ) ) and vitalperiodic.sao2 is not null and strftime('%y-%m',vitalperiodic.observationtime) >= '2103-02' group by strftime('%y-%m-%d',vitalperiodic.observationtime)",
     "keywords": ["eicu", "gold"]},
    {"question": "Calculate the duration of stay of the first intensive care unit stay of patient 002-61035.",
     "sql": "select strftime('%j',patient.unitdischargetime) - strftime('%j',patient.unitadmittime) from patient where patient.patienthealthsystemstayid in ( select patient.patienthealthsystemstayid from patient where patient.uniquepid = '002-61035' ) and patient.unitadmittime is not null order by patient.unitadmittime asc limit 1",
     "keywords": ["eicu", "gold"]},
    {"question": "What specimen was patient 025-44495 tested for the last time during this month?",
     "sql": "select microlab.culturesite from microlab where microlab.patientunitstayid in ( select patient.patientunitstayid from patient where patient.patienthealthsystemstayid in ( select patient.patienthealthsystemstayid from patient where patient.uniquepid = '025-44495' ) ) and datetime(microlab.culturetakentime,'start of month') = datetime(current_time,'start of month','-0 month') order by microlab.culturetakentime desc limit 1",
     "keywords": ["eicu", "gold"]},
    {"question": "When was the first time until 01/2105 that patient 025-32034 was prescribed a drug?",
     "sql": "select medication.drugstarttime from medication where medication.patientunitstayid in ( select patient.patientunitstayid from patient where patient.patienthealthsystemstayid in ( select patient.patienthealthsystemstayid from patient where patient.uniquepid = '025-32034' ) ) and strftime('%y-%m',medication.drugstarttime) <= '2105-01' order by medication.drugstarttime asc limit 1",
     "keywords": ["eicu", "gold"]},
]


# ====== Prompt D Functions ======

def _tokenize(text):
    return set(re.findall(r'[a-z0-9]+', text.lower()))


def retrieve_examples(question, k=3):
    """Retrieve top-k most relevant examples by Jaccard keyword overlap"""
    q_tokens = _tokenize(question)
    scored = []
    for ex in EXAMPLE_POOL:
        kw_text = " ".join(ex["keywords"])
        ex_tokens = _tokenize(kw_text)
        if not ex_tokens:
            continue
        score = len(q_tokens & ex_tokens) / max(len(q_tokens | ex_tokens), 1)
        scored.append((score, ex))
    scored.sort(key=lambda x: x[0], reverse=True)
    top = [ex for s, ex in scored[:k] if s > 0]
    return top if top else ([scored[0][1]] if scored else [])


def extract_schema_hints(question):
    """Scan question for keywords and return hard column/table mapping hints"""
    q_lower = question.lower()
    matched = []
    seen = set()
    for keyword, hint in SCHEMA_KEYWORD_MAP:
        if keyword in q_lower and keyword not in seen:
            matched.append(f"- **{keyword}** → {hint}")
            seen.add(keyword)
    if matched:
        return "## Schema Keyword Hints\n" + "\n".join(matched)
    return ""


def _build_prompt_d_schema(question, filtered_schema=None, db_id="mimic_iii"):
    """Build Prompt D: schema + dynamic examples + keyword hints"""
    base_schema = filtered_schema or _load_schema(db_id)
    hints_block = extract_schema_hints(question)
    examples = retrieve_examples(question, k=3)
    fewshot_block = ""
    if examples:
        lines = ["## 相关参考示例（与当前问题最相似的已有案例）"]
        for i, ex in enumerate(examples, 1):
            lines.append(f"\n-- 参考示例{i}")
            lines.append(f"问题：{ex['question']}")
            lines.append(f"SQL：{ex['sql']}")
        fewshot_block = "\n".join(lines)
    parts = [base_schema]
    if hints_block:
        parts.append(hints_block)
    if fewshot_block:
        parts.append(fewshot_block)
    return "\n\n".join(parts)


# ====== Main Prompt Builder ======

def build_sql_generation_prompt(question, prompt_type="B", filtered_schema=None, db_id="mimic_iii", time_hints=None):
    if filtered_schema:
        schema = filtered_schema
    elif prompt_type == "A":
        schema = build_basic_schema(db_id)
    elif prompt_type == "C":
        schema = _load_schema(db_id) + "\n\n" + TIME_FEWSHOT
    elif prompt_type == "D":
        schema = _build_prompt_d_schema(question, filtered_schema, db_id)
    else:
        schema = _load_schema(db_id)

    system_msg = _get_db_system_prompt(db_id)

    time_block = f"\n\n{time_hints}" if time_hints else ""
    user_msg = f"""
数据库schema：
{schema}

用户问题：{question}{time_block}

请生成正确的SQL查询语句（再次提醒：只使用以上schema中列出的表名和列名，禁止编造）：
"""
    return [
        {"role": "system", "content": system_msg},
        {"role": "user", "content": user_msg}
    ]
