# agent.py
import traceback
from typing import Any, Optional
import pandas as pd
from db_utils import get_connection, execute_sql, validate_syntax
from llm_client import call_llm
from prompts import build_sql_generation_prompt
from table_filter import filter_tables, build_filtered_schema
from time_reasoning import build_time_hints, scan_time_keywords


_MIMIC_SCOPE_INFO = """PATIENTS(SUBJECT_ID, GENDER, DOB, DOD)
ADMISSIONS(SUBJECT_ID, HADM_ID, ADMITTIME, DISCHTIME, ADMISSION_TYPE, MARITAL_STATUS, ETHNICITY, INSURANCE, AGE)
D_ICD_DIAGNOSES(ICD9_CODE, SHORT_TITLE, LONG_TITLE)
D_ICD_PROCEDURES(ICD9_CODE, SHORT_TITLE, LONG_TITLE)
D_LABITEMS(ITEMID, LABEL)
D_ITEMS(ITEMID, LABEL, LINKSTO)
DIAGNOSES_ICD(SUBJECT_ID, HADM_ID, ICD9_CODE)
PROCEDURES_ICD(SUBJECT_ID, HADM_ID, ICD9_CODE)
LABEVENTS(SUBJECT_ID, HADM_ID, ITEMID, CHARTTIME, VALUENUM)
PRESCRIPTIONS(SUBJECT_ID, HADM_ID, DRUG, STARTDATE, ENDDATE, DOSE_VAL_RX, ROUTE)
COST(SUBJECT_ID, HADM_ID, EVENT_TYPE, CHARGETIME, COST)
CHARTEVENTS(SUBJECT_ID, HADM_ID, ICUSTAY_ID, ITEMID, CHARTTIME, VALUENUM)
INPUTEVENTS_CV(SUBJECT_ID, HADM_ID, ICUSTAY_ID, ITEMID, CHARTTIME, AMOUNT)
OUTPUTEVENTS(SUBJECT_ID, HADM_ID, ICUSTAY_ID, ITEMID, CHARTTIME, VALUE)
MICROBIOLOGYEVENTS(SUBJECT_ID, HADM_ID, CHARTTIME, SPEC_TYPE_DESC, ORG_NAME)
ICUSTAYS(SUBJECT_ID, HADM_ID, ICUSTAY_ID, FIRST_CAREUNIT, LAST_CAREUNIT, INTIME, OUTTIME)
TRANSFERS(SUBJECT_ID, HADM_ID, ICUSTAY_ID, EVENTTYPE, CAREUNIT, WARDID)"""
_EICU_SCOPE_INFO = """patient(uniquepid, patienthealthsystemstayid, patientunitstayid, gender, age, hospitaladmittime, hospitaldischargetime, unitadmittime, unitdischargetime)
diagnosis(patientunitstayid, diagnosisname, diagnosistime, icd9code)
treatment(patientunitstayid, treatmentname, treatmenttime)
lab(patientunitstayid, labname, labresult, labresulttime)
medication(patientunitstayid, drugname, dosage, routeadmin, drugstarttime, drugstoptime)
cost(uniquepid, patienthealthsystemstayid, eventtype, eventid, chargetime, cost)
allergy(patientunitstayid, drugname, allergyname, allergytime)
intakeoutput(patientunitstayid, celllabel, cellvaluenumeric, intakeoutputtime)
microlab(patientunitstayid, culturesite, organism, culturetakentime)
vitalperiodic(patientunitstayid, temperature, sao2, heartrate, respiration, systemicsystolic, systemicdiastolic, systemicmean, observationtime)"""


def _get_scope_info(db_id):
    return _EICU_SCOPE_INFO if db_id == "eicu" else _MIMIC_SCOPE_INFO


class AgentState:
    """记录 Agent 执行过程中的状态"""
    logs: list[str]
    sql: Optional[str]
    result: Optional[Any]
    error: Optional[str]
    repair_count: int
    success: bool

    def __init__(self):
        self.logs = []
        self.sql = None
        self.result = None
        self.error = None
        self.repair_count = 0
        self.success = False


def _classify_error(error_msg):
    """分类错误类型，返回针对性的修复提示"""
    msg_lower = error_msg.lower()
    if "no such table" in msg_lower:
        return ("表不存在", "请检查表名拼写——只能使用schema中列出的表名，禁止编造表名。")
    elif "no such column" in msg_lower:
        return ("列不存在", "请检查列名拼写——只能使用schema中该表列出的列名。")
    elif "no such function" in msg_lower:
        return ("函数不存在", "SQLite中不存在DATEDIFF/DATEADD/DATE_PART，应使用 strftime()/datetime()。")
    elif "near" in msg_lower and "syntax error" in msg_lower:
        return ("语法错误", "检查关键字拼写、括号配对、逗号。")
    elif "only select" in msg_lower or "只允许" in msg_lower:
        return ("非SELECT语句", "只允许SELECT查询。")
    else:
        return (None, None)


def _build_repair_prompt(question, sql, error_msg):
    """构建带错误分类指导的修复prompt"""
    category, hint = _classify_error(error_msg)
    system_msg = "你是一个SQL修复专家。根据错误类型修正SQL，只输出正确的SQL语句，不要任何解释。"
    if category and hint:
        user_msg = (
            f"原始问题：{question}\n"
            f"错误SQL：{sql}\n"
            f"错误类型：{category}\n"
            f"错误详情：{error_msg}\n"
            f"修复提示：{hint}\n\n"
            f"请只输出修正后的SQL语句："
        )
    else:
        user_msg = (
            f"原始问题：{question}\n"
            f"错误SQL：{sql}\n"
            f"错误信息：{error_msg}\n\n"
            f"请只输出修正后的SQL语句："
        )
    return [
        {"role": "system", "content": system_msg},
        {"role": "user", "content": user_msg}
    ]


def _safe_call_llm(messages, state, step_name, default=None):
    """安全调用 LLM，捕获异常并记录日志。"""
    try:
        result = call_llm(messages)
        return result, True
    except Exception as e:
        state.logs.append(f"❌ {step_name} LLM调用失败: {e}")
        return default, False


def run_agent(question, db_path, prompt_type="B", enable_reflection=True, db_id="mimic_iii", time_tags=None):
    """
    完整 Agent 决策流。
    db_id: 'mimic_iii' 或 'eicu'
    time_tags: 可选的 t_tag 列表，用于时间推理提示
    """
    state = AgentState()

    try:
        conn = get_connection(db_path)
    except Exception as e:
        state.logs.append(f"❌ 数据库连接失败: {e}")
        return state, "抱歉，数据库连接失败。"

    try:
        # ====== Step 0: 时间推理分析 ======
        time_hints = None
        if time_tags:
            time_hints = build_time_hints(time_tags, db_id)
        else:
            keyword_hints = scan_time_keywords(question)
            if keyword_hints:
                time_hints = keyword_hints
        if time_hints:
            state.logs.append(f"### Step 0: 时间推理分析\n{time_hints}")

        # ====== Step 1: 筛选相关表和列 ======
        state.logs.append("### Step 1: 筛选相关表和列")
        filtered_tables = filter_tables(question, db_id)
        state.logs.append(f"筛选结果：{filtered_tables}")
        filtered_schema = build_filtered_schema(filtered_tables, db_id, "B") if filtered_tables else None
        if filtered_schema:
            state.logs.append(f"✅ 筛选到 {len(filtered_tables)} 张相关表")

        # ====== Step 2: 范围判断 ======
        state.logs.append("### Step 2: 问题范围判断")
        scope_prompt = [
            {"role": "system", "content": "判断用户问题是否能用该数据库回答。如果问题涉及数据库中没有的信息，回答'不可回答'。否则回答'可回答'。"},
            {"role": "user", "content": f"数据库包含以下表及关键列：\n{_get_scope_info(db_id)}\n\n问题：{question}\n\n请只回答三个字：可回答 或 不可回答。"}
        ]
        scope_response, scope_ok = _safe_call_llm(scope_prompt, state, "范围判断", default="可回答")
        state.logs.append(f"判断结果：{scope_response}")

        if "不可回答" in (scope_response or ""):
            state.logs.append("❌ 问题不在数据库范围内，拒绝回答")
            conn.close()
            return state, "抱歉，该问题超出了数据库能回答的范围。"
        state.logs.append("✅ 问题在数据库范围内")

        # ====== Step 3: 生成 SQL ======
        state.logs.append(f"### Step 3: 生成 SQL（Prompt: {prompt_type}, DB: {db_id}）")
        sql_messages = build_sql_generation_prompt(
            question, prompt_type,
            filtered_schema=filtered_schema,
            db_id=db_id,
            time_hints=time_hints
        )
        sql, sql_ok = _safe_call_llm(sql_messages, state, "SQL生成")
        if not sql_ok or not sql:
            state.logs.append("❌ SQL生成失败")
            conn.close()
            return state, "抱歉，无法生成SQL查询。"
        sql = sql.replace("```sql", "").replace("```", "").strip()
        state.sql = sql
        state.logs.append(f"生成的 SQL：\n```sql\n{sql}\n```")

        # ====== Step 4: 语法检查 ======
        state.logs.append("### Step 4: 语法检查")
        ok, msg = validate_syntax(conn, sql)
        state.logs.append(f"{'✅' if ok else '❌'} {msg}")

        # ====== 自修复循环 ======
        while not ok and state.repair_count < 3:
            state.repair_count += 1
            state.logs.append(f"### 自修复尝试 {state.repair_count}/3")
            category, hint = _classify_error(msg)
            if category:
                state.logs.append(f"错误分类：{category} → {hint}")
            repair_prompt = _build_repair_prompt(question, sql, msg)
            sql, repair_ok = _safe_call_llm(repair_prompt, state, "语法修复")
            if not repair_ok or not sql:
                break
            sql = sql.replace("```sql", "").replace("```", "").strip()
            state.sql = sql
            ok, msg = validate_syntax(conn, sql)
            state.logs.append(f"语法检查：{'✅ 通过' if ok else '❌ ' + msg}")

        if not ok:
            state.logs.append("❌ 语法错误超过修复上限")
            conn.close()
            return state, "抱歉，无法生成语法正确的 SQL。"

        # ====== Step 5: 执行 SQL ======
        state.logs.append("### Step 5: 执行 SQL")
        success, result = execute_sql(conn, sql)
        state.logs.append(f"{'✅ 执行成功' if success else '❌ 执行失败: ' + str(result)}")

        # ====== 自修复循环（执行错误）======
        while not success and state.repair_count < 3:
            state.repair_count += 1
            state.logs.append(f"### 自修复尝试 {state.repair_count}/3")
            category, hint = _classify_error(str(result))
            if category:
                state.logs.append(f"错误分类：{category} → {hint}")
            repair_prompt = _build_repair_prompt(question, sql, str(result))
            sql, repair_ok = _safe_call_llm(repair_prompt, state, "执行修复")
            if not repair_ok or not sql:
                break
            sql = sql.replace("```sql", "").replace("```", "").strip()
            state.sql = sql
            success, result = execute_sql(conn, sql)
            state.logs.append(f"执行结果：{'✅ 成功' if success else '❌ ' + str(result)}")

        if not success:
            state.logs.append("❌ 执行错误超过修复上限")
            conn.close()
            return state, "抱歉，无法生成可执行的 SQL。"

        state.result = result

        # ====== Step 6: 语义反思 ======
        if enable_reflection:
            for reflect_round in [1, 2]:
                state.logs.append(f"### Step 6.{reflect_round}: 语义反思")
                sample = result.head(3).to_string() if isinstance(result, pd.DataFrame) and len(result) > 0 else "(空结果)"
                reflect_prompt = [
                    {"role": "system", "content": "你是一个严格的SQL审查员。检查SQL是否真正回答了用户问题。"
                     "特别注意时间条件、患者范围、排序方向。如果完全正确，只回复'无偏差'。"},
                    {"role": "user", "content": f"原始问题：{question}\n执行的SQL：{sql}\n"
                     f"返回的前几行数据：\n{sample}\n\n"
                     "这个SQL是否完全正确回答了问题？如有偏差请给出修正SQL。完全正确则回复'无偏差'。"}
                ]
                reflection, ref_ok = _safe_call_llm(reflect_prompt, state, f"语义反思第{reflect_round}轮")
                if not ref_ok or not reflection:
                    break
                state.logs.append(f"反思结果：\n{reflection[:300]}")

                if "无偏差" in reflection:
                    state.logs.append(f"✅ 第{reflect_round}轮反思确认无偏差")
                    break

                if "select" in reflection.lower():
                    state.logs.append("⚠️ 存在语义偏差，尝试修正...")
                    revised_sql = extract_sql_from_text(reflection)
                    if revised_sql:
                        rev_ok, rev_result = execute_sql(conn, revised_sql)
                        if rev_ok:
                            state.sql = revised_sql
                            state.result = rev_result
                            result = rev_result
                            sql = revised_sql
                            state.logs.append("✅ 修正后执行成功")
                        else:
                            state.logs.append(f"❌ 修正SQL执行失败: {rev_result}")
                            break

        # ====== Step 7: 生成自然语言回答 ======
        state.logs.append("### Step 7: 生成自然语言回答")
        result_preview = result.head(5).to_string() if isinstance(result, pd.DataFrame) and len(result) > 0 else "(空结果)"
        nl_prompt = [
            {"role": "system", "content": "你是一个医疗助手，将查询结果用自然语言简洁地总结。"},
            {"role": "user", "content": f"问题：{question}\n查询结果（前5行）：\n{result_preview}\n共 {len(result)} 条记录\n\n请用中文给出简洁回答。"}
        ]
        nl_answer, nl_ok = _safe_call_llm(nl_prompt, state, "自然语言生成", default="抱歉，无法生成回答。")
        state.logs.append(f"回答：{nl_answer}")
        state.success = True

        conn.close()
        return state, nl_answer or "抱歉，无法生成回答。"

    except Exception as e:
        state.logs.append(f"❌ Agent 未预期的错误: {e}\n{traceback.format_exc()}")
        try:
            conn.close()
        except Exception:
            pass
        return state, f"抱歉，系统出现错误：{e}"


def extract_sql_from_text(text):
    """从反思文本中提取 SQL 语句"""
    text = text.replace("```sql", "").replace("```", "")
    for line in text.split("\n"):
        line = line.strip()
        if line.upper().startswith("SELECT"):
            return line
    return None
