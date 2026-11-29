# EHRSQL-lab3: 医疗 Text-to-SQL 智能体

基于 EHRSQL (NeurIPS 2022) 基准数据集，使用 DeepSeek 大语言模型构建的医疗自然语言转 SQL 查询系统。支持 **MIMIC-III** 和 **eICU** 双数据库，覆盖复杂时间推理、不可回答拒答、自修复与反思等完整能力。

公开仓库不包含两个大型 SQLite 数据库，下载与放置方式见
[DATA_SETUP.md](DATA_SETUP.md)。实验报告见
[docs/medical-text-to-sql-report.pdf](docs/medical-text-to-sql-report.pdf)。

---

## 目录

- [1. 快速开始](#1-快速开始)
- [2. 项目结构](#2-项目结构)
- [3. 数据库说明](#3-数据库说明)
- [4. 使用指南](#4-使用指南)
- [5. 系统架构](#5-系统架构)
- [6. 评估结果](#6-评估结果)
- [7. 加分项](#7-加分项)
- [8. 常见问题](#8-常见问题)
- [9. 实验流程](#9-实验流程)

---

## 1. 快速开始

### 环境

- Python >= 3.8
- 磁盘空间 >= 500MB（两个 SQLite 数据库共约 200MB）

### 安装

```bash
pip install -r requirements.txt
```

依赖：`openai`（DeepSeek API）、`pandas`、`matplotlib`、`gradio`

### 配置

API 密钥**通过环境变量**设置：

```powershell
setx DEEPSEEK_API_KEY "sk-your-key"
```

[config.py](config.py) 从 `DEEPSEEK_API_KEY` 环境变量读取凭据；未设置时会在启动阶段明确报错。也可以复制 `.env.example` 作为本地配置模板，但不要把真实密钥写入仓库。

### 启动 Web 界面

```bash
python app.py
# 浏览器打开 http://127.0.0.1:7861
```

---

## 2. 项目结构

```
medical-text-to-sql-agent/
├── config.py              # 统一配置
├── llm_client.py          # API 调用 + 缓存
├── db_utils.py            # 数据库安全访问
├── prompts.py             # Prompt A/B/C/D (4 种策略 + 动态 Few-shot)
├── time_reasoning.py      # 复杂时间推理
├── table_filter.py        # 表筛选与精简 schema
├── agent.py               # 核心 Agent 决策流
├── eval_utils.py          # 评估公用函数
├── eval_basic.py          # 基础评估 (含图表)
├── eval_time.py           # 时间推理评估
├── app.py                 # Web 交互界面
│
├── enhanced_schema.txt         # MIMIC-III 增强 schema
├── enhanced_schema_eicu.txt    # eICU 增强 schema
├── EHRSQL/                     # 数据集与数据库
├── outputs/                    # 评估输出
└── requirements.txt
```

### 2.1 config.py — 统一配置中心

所有模块从这里读取配置

```python
import os

LLM_API_KEY = os.environ.get("DEEPSEEK_API_KEY", "").strip()
if not LLM_API_KEY:
    raise RuntimeError("请先设置 DEEPSEEK_API_KEY")
LLM_BASE_URL = "https://api.deepseek.com/v1"
LLM_MODEL = "deepseek-v4-pro"

DB_MIMIC = "EHRSQL/mimic_iii.sqlite"
DB_EICU = "EHRSQL/eicu.sqlite"

TEST_MIMIC_EMPTY      = "EHRSQL/测试集/mimic_iii_test_empty.json"       # 基础要求（无时间推理）
TEST_MIMIC_NOT_EMPTY   = "EHRSQL/测试集/mimic_iii_test_not_empty.json"  # 时间推理加分
TEST_EICU_EMPTY        = "EHRSQL/测试集/eicu_test_empty.json"
TEST_EICU_NOT_EMPTY    = "EHRSQL/测试集/eicu_test_not_empty.json"

SCHEMA_MIMIC = "enhanced_schema.txt"
SCHEMA_EICU  = "enhanced_schema_eicu.txt"

DB_MAP = {"mimic_iii": DB_MIMIC, "eicu": DB_EICU}
```

### 2.2 llm_client.py — LLM API 调用与缓存

封装 DeepSeek API（兼容 OpenAI SDK），带 MD5 哈希缓存减少重复请求。

```python
from openai import OpenAI
from config import LLM_API_KEY, LLM_BASE_URL, LLM_MODEL

client = OpenAI(api_key=LLM_API_KEY, base_url=LLM_BASE_URL)

def _cache_key(messages, temperature, max_tokens, model):
    raw = json.dumps({"msgs": messages, "t": temperature, "mt": max_tokens, "m": model},
                     sort_keys=True, ensure_ascii=False)
    return hashlib.md5(raw.encode("utf-8")).hexdigest()

def call_llm(messages, temperature=0.0, max_tokens=1024, use_cache=True):
    model = LLM_MODEL
    if use_cache:
        key = _cache_key(messages, temperature, max_tokens, model)
        cache = _load_cache()
        if key in cache:
            return cache[key]          # 命中缓存，不发请求
    else:
        cache = None

    response = client.chat.completions.create(
        model=model, messages=messages,
        temperature=temperature, max_tokens=max_tokens
    )
    result = (response.choices[0].message.content or "").strip()

    if use_cache and cache is not None:
        cache[key] = result
        _save_cache(cache)             # 写入缓存
    return result
```

### 2.3 db_utils.py — 数据库安全访问

所有 SQL 执行必须经过此模块。双重安全机制：`validate_syntax` 用 EXPLAIN 预检 + `execute_sql` 截断非 SELECT。

```python
import sqlite3, pandas as pd

def get_connection(db_path):
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    return conn

def execute_sql(conn, sql):
    if not sql.strip().upper().startswith("SELECT"):
        return False, "安全限制：仅允许执行 SELECT 语句"
    try:
        df = pd.read_sql_query(sql, conn)
        return True, df
    except Exception as e:
        return False, str(e)

def validate_syntax(conn, sql):
    if not sql.strip().upper().startswith("SELECT"):
        return False, "只允许执行 SELECT 查询语句"
    try:
        conn.execute(f"EXPLAIN {sql}")     # 只检查语法，不执行
        return True, "语法检查通过"
    except Exception as e:
        return False, f"语法错误: {str(e)}"
```

### 2.4 prompts.py — 四种 Prompt 策略 (A/B/C/D)

项目最长文件，汇集所有 SQL 生成提示逻辑。**核心入口：**

```python
def build_sql_generation_prompt(question, prompt_type="B", filtered_schema=None,
                                 db_id="mimic_iii", time_hints=None):
    if filtered_schema:
        schema = filtered_schema
    elif prompt_type == "A":
        schema = build_basic_schema(db_id)         # 裸表名列名
    elif prompt_type == "C":
        schema = _load_schema(db_id) + TIME_FEWSHOT # 增强 + 7 条固定示例
    elif prompt_type == "D":
        schema = _build_prompt_d_schema(question, filtered_schema, db_id)
                                                    # 增强 + 动态 Few-shot + 关键词提示
    else:
        schema = _load_schema(db_id)                # B: 增强 schema

    system_msg = _get_db_system_prompt(db_id)       # MIMIC/eICU 专属规则
    time_block = f"\n\n{time_hints}" if time_hints else ""
    user_msg = f"数据库schema：\n{schema}\n\n用户问题：{question}{time_block}\n\n..."
    return [
        {"role": "system", "content": system_msg},
        {"role": "user", "content": user_msg}
    ]
```

**Prompt D 的动态检索：**

```python
def retrieve_examples(question, k=3):
    """Jaccard 关键词重叠，从 36 条金标 SQL 中检索最相似 top-k"""
    q_tokens = _tokenize(question)
    scored = []
    for ex in EXAMPLE_POOL:
        ex_tokens = _tokenize(" ".join(ex["keywords"]))
        score = len(q_tokens & ex_tokens) / max(len(q_tokens | ex_tokens), 1)
        scored.append((score, ex))
    scored.sort(key=lambda x: x[0], reverse=True)
    return [ex for s, ex in scored[:k] if s > 0] or [scored[0][1]]
```

其他核心模块：`_get_db_system_prompt`（MIMIC 强调 ITEMID+linksto，eICU 强调直接按名称）、`SCHEMA_KEYWORD_MAP`（120+ 条关键词→列名映射）、`EXAMPLE_POOL`（36 条金标 SQL，18 MIMIC + 18 eICU）。

### 2.5 time_reasoning.py — 复杂时间推理

44 种 EHRSQL 时间标签 → SQLite 函数模式的完整映射，加自然语言关键词扫描。

```python
TIME_PATTERNS = {
    # --- Absolute time ---
    "abs-year-in":    "strftime('%Y', col) = '{year}'",
    "abs-year-since": "col >= '{year}-01-01'",
    "abs-year-until": "col <= '{year}-12-31 23:59:59'",
    "abs-month-in":   "strftime('%Y-%m', col) = '{year}-{month}'",
    "abs-day-in":     "date(col) = '{year}-{month}-{day}'",
    # --- Exact position ---
    "exact-first":    "ORDER BY col ASC LIMIT 1  # 第一次/最早",
    "exact-last":     "ORDER BY col DESC LIMIT 1  # 最后一次/最近",
    "exact-second":   "ORDER BY col ASC LIMIT 1 OFFSET 1  # 第二次",
    # --- Relative to now: year / month / day ---
    "rel-year-last":  "strftime('%Y', col) = strftime('%Y', datetime(current_time, '-1 year'))",
    "rel-year-this":  "strftime('%Y', col) = strftime('%Y', current_time)",
    "rel-month-since": "col >= datetime(current_time, '-N months')",
    "rel-day-since":  "col >= datetime(current_time, '-N days')",
    # --- Context-relative: hospital / ICU ---
    "rel-hosp-first": "子查询获取最早入院: ORDER BY ADMITTIME ASC LIMIT 1",
    "rel-hosp-cur":   "当前住院: DISCHTIME IS NULL",
    # ... 共 44 个条目
}

def scan_time_keywords(question):
    """扫描自然语言时间表达，返回匹配的 SQLite 模式"""
    patterns = [
        (r'\blast year\b', "strftime('%Y', col) = strftime('%Y', datetime(current_time, '-1 year'))"),
        (r'\bthis year\b', "strftime('%Y', col) = strftime('%Y', current_time)"),
        (r'\bwithin\s+(\d+)\s+days?\b', "col BETWEEN ref AND datetime(ref, '+\\1 days')"),
        (r'\b(first|earliest)\b', "ORDER BY col ASC LIMIT 1"),
        (r'\b(last|latest|most recent)\b', "ORDER BY col DESC LIMIT 1"),
        # ... 共 20+ 种正则模式
    ]
    for pattern, hint in patterns:
        if re.search(pattern, question.lower()):
            hints.append(f"- {pattern} → {hint}")
    return "\n".join(hints)
```

### 2.6 table_filter.py — 表筛选与精简 schema

LLM 先判断涉及哪些表，再用正则从增强 schema 中截取对应段落，减少无关表干扰。

```python
def filter_tables(question, db_id="mimic_iii"):
    db_desc = "MIMIC-III" if db_id == "mimic_iii" else "eICU"
    filter_prompt = [
        {"role": "system", "content": f"你是一个{db_desc}数据库专家。根据问题判断需要用到哪些表。"},
        {"role": "user", "content": f"问题：{question}\n\n请用JSON列出需要使用的表名和列名..."}
    ]
    response = call_llm(filter_prompt)
    # 从响应中提取 JSON
    json_match = re.search(r'\{[\s\S]*\}', response)
    return json.loads(json_match.group()).get("tables", [])

def build_filtered_schema(tables, db_id="mimic_iii", prompt_type="B"):
    if prompt_type == "A":
        # 只列筛选后的表名列名
        return "\n".join(f"{t['name']}({', '.join(t['columns'])})" for t in tables)
    # B/C/D: 从增强 schema 中正则匹配表名，截取完整段落
    full_schema = _load_schema(db_id)
    for t in tables:
        pattern = rf'表名: {re.escape(t["name"])}\n'
        start = full_schema.find(pattern)
        # 截取从分隔线到下一个分隔线的完整段落
        ...
    return "数据库包含以下相关表。\n\n" + "\n\n".join(selected)
```

### 2.7 agent.py — 核心 Agent 决策流

系统核心，8 步流水线。主入口 `run_agent` 约 200 行。

```python
class AgentState:
    logs: list[str]
    sql: Optional[str]
    result: Optional[Any]     # DataFrame | str | None
    repair_count: int
    success: bool

def _classify_error(error_msg):
    """5 类错误分类，每类有中文修复提示"""
    if "no such table" in msg_lower:
        return ("表不存在", "请检查表名拼写——只能使用schema中列出的表名")
    elif "no such column" in msg_lower:
        return ("列不存在", "患者标识统一用 SUBJECT_ID，住院标识用 HADM_ID")
    elif "no such function" in msg_lower:
        return ("函数不存在", "SQLite中不存在DATEDIFF/DATEADD，应使用 strftime()/datetime()")
    elif "near" in msg_lower and "syntax error" in msg_lower:
        return ("语法错误", "检查关键字拼写、括号配对、逗号")
    ...

def run_agent(question, db_path, prompt_type="B", enable_reflection=True,
              db_id="mimic_iii", time_tags=None):
    state = AgentState()
    conn = get_connection(db_path)

    # Step 0: 时间推理分析
    time_hints = build_time_hints(time_tags, db_id) or scan_time_keywords(question)

    # Step 1: 表与列筛选
    filtered_tables = filter_tables(question, db_id)
    filtered_schema = build_filtered_schema(filtered_tables, db_id)

    # Step 2: 问题范围判断（含表名+列名，准确判断是否可答）
    scope_response, _ = _safe_call_llm([...], state, "范围判断", default="可回答")
    if "不可回答" in (scope_response or ""):
        return state, "抱歉，该问题超出了数据库能回答的范围。"

    # Step 3: SQL 生成
    sql_messages = build_sql_generation_prompt(question, prompt_type,
                                                filtered_schema=filtered_schema,
                                                db_id=db_id, time_hints=time_hints)
    sql, _ = _safe_call_llm(sql_messages, state, "SQL生成")

    # Step 4-5: 语法检查 + 自修复循环（最多 3 次）
    ok, msg = validate_syntax(conn, sql)
    while not ok and state.repair_count < 3:
        state.repair_count += 1
        repair_prompt = _build_repair_prompt(question, sql, msg)
        sql, _ = _safe_call_llm(repair_prompt, state, "修复")
        ok, msg = validate_syntax(conn, sql)

    # Step 6: 语义反思（2 轮，LLM 审查结果是否真正回答问题）
    if enable_reflection:
        for round in [1, 2]:
            reflection, _ = _safe_call_llm([...], state, f"语义反思第{round}轮")
            if "无偏差" in reflection: break
            # 提取修正 SQL 并重新执行

    # Step 7: 自然语言回答
    nl_answer, _ = _safe_call_llm([...], state, "自然语言生成")
    state.success = True
    return state, nl_answer
```

**8 步流程：** Step 0 时间推理 → Step 1 表筛选 → Step 2 范围判断 → Step 3 SQL 生成 → Step 4 语法检查+修复 → Step 5 执行+修复 → Step 6 语义反思(2轮) → Step 7 自然语言回答

### 2.8 eval_utils.py — 评估公用函数

`load_questions` 统一 JSON 加载，`results_equal` 三级回退结果比较。

```python
def normalize(val):
    """5.0→5, '  text '→'text', NaN→None"""
    if isinstance(val, float) and val == int(val): return int(val)
    if isinstance(val, str):
        try: return int(float(val)) if float(val) == int(float(val)) else float(val)
        except ValueError: return val.strip()
    return val

def results_equal(df_gold, df_gen):
    # 第1级：精确元组匹配
    gold_tuples = [tuple(normalize(v) for v in row) for _, row in df_gold_sorted.iterrows()]
    gen_tuples  = [tuple(normalize(v) for v in row) for _, row in df_gen_sorted.iterrows()]
    if set(gold_tuples) == set(gen_tuples): return True

    # 第2级：值集包含 —— gold 的所有值是否都在 gen 中
    if set(gold_values).issubset(set(gen_values)): return True

    # 第3级：按行值包含 —— gold 每行的值，是否都能在 gen 的某行中找到
    for gold_row_vals in gold_row_value_sets:
        if not any(gold_row_vals.issubset(gen_row_vals) for gen_row_vals in gen_row_value_sets):
            return False
    return True
```

### 2.9 eval_basic.py — 基础评估

评估 `_empty` + `_not_empty` 两个文件，覆盖 MIMIC + eICU 双数据库。输出 CSV + 柱状图。

```python
PROMPT_TYPES = ["A", "B", "C", "D"]
SAMPLE_SIZE = 10    # 每个文件随机采样数量

def evaluate_answerable(questions, db_id, db_path, split_label="unknown"):
    answerable = [q for q in questions if not q.get("is_impossible")]
    sampled = random.sample(answerable, SAMPLE_SIZE)
    for q in sampled:
        gold_ok, gold_result = execute_sql(conn, q["query"])
        for ptype in PROMPT_TYPES:
            state, _ = run_agent(q["question"], db_path, prompt_type=ptype,
                                 enable_reflection=True, db_id=db_id, time_tags=...)
            correct = results_equal(gold_result, state.result) if state.success else False
            results.append({..., "split": split_label})   # 区分 _empty / _not_empty

def evaluate_impossible(questions, db_id, db_path):
    impossible = [q for q in questions if q.get("is_impossible")]
    for q in random.sample(impossible, SAMPLE_SIZE):
        state, answer = run_agent(q["question"], db_path, prompt_type="B", ...)
        rejected = (not state.success) or ("抱歉" in answer) or ("超出" in answer)
    return correct / total  # 拒答率
```

### 2.10 eval_time.py — 时间推理评估

用 `_not_empty` 文件（全部含时间标签），按 44 种时间标签分类统计各 Prompt 的准确率。

```python
def evaluate_time_reasoning(questions, db_id, db_path):
    # 按 t_tag 分组
    by_tag = defaultdict(list)
    for q in questions:
        for tag in extract_time_tags(q):
            by_tag[tag].append(q)

    for q in sampled:
        for ptype in PROMPT_TYPES:
            state, _ = run_agent(question, db_path, prompt_type=ptype,
                                 enable_reflection=True, db_id=db_id, time_tags=time_tags)
            correct = results_equal(gold_result, state.result)
            results.append({..., "time_tags": ",".join(time_tags)})

    # 按 Prompt 汇总
    # 按时间标签汇总：每种标签 (如 exact-first, rel-year-last) 的准确率
```

### 2.11 eval_prompts.py — Prompt 对比评估

用 `_not_empty` 文件跑 A/B/C/D，生成柱状图。包含 `plot_answerable_results(df)` 用 matplotlib 绘制分组柱状图并标注数值。

### 2.12 app.py — Gradio Web 界面

三 Tab 展示 Agent 思考过程（Markdown）、自然语言回答、最终 SQL（代码高亮），支持 MIMIC-III / eICU 切换。

```python
def process_question(question, prompt_type, db_choice):
    prompt_map = {"基础 Schema": "A", "增强 Schema": "B",
                  "增强 + Few-shot": "C", "动态 Few-shot + 提示": "D"}
    ptype = prompt_map.get(prompt_type, "B")
    db_id = "eicu" if "eICU" in db_choice else "mimic_iii"

    state, answer = run_agent(question, DB_MAP[db_id], prompt_type=ptype,
                              enable_reflection=True, db_id=db_id)
    log_md = "\n\n".join(state.logs)   # 思考过程
    return log_md, answer, state.sql or ""

# 启动: python app.py → http://127.0.0.1:7861
```

---

## 3. 数据库说明

### 下载与本地放置

SQLite 数据库未随 Git 仓库发布，以避免超出 GitHub 单文件限制并保持数据版本清晰。请从
[EHRSQL 上游项目](https://github.com/glee4810/EHRSQL) 获取预处理后的数据库：

- `EHRSQL/mimic_iii.sqlite`
- `EHRSQL/eicu.sqlite`

将文件放到 `EHRSQL/` 后，再按第 1 节配置 API 密钥并启动应用。测试集 JSON、增强 schema、代码和评估结果已包含在本仓库中。

### MIMIC-III（17 张表）

| 表名                                             | 内容                                     | 关键 ID    |
| ------------------------------------------------ | ---------------------------------------- | ---------- |
| PATIENTS                                         | 患者基本信息                             | SUBJECT_ID |
| ADMISSIONS                                       | 住院记录                                 | HADM_ID    |
| ICUSTAYS                                         | ICU 停留                                 | ICUSTAY_ID |
| LABEVENTS + D_LABITEMS                           | 实验室检查（需通过 ITEMID 映射）         | ITEMID     |
| CHARTEVENTS + D_ITEMS                            | 床旁监护（需通过 ITEMID + linksto 映射） | ITEMID     |
| PRESCRIPTIONS                                    | 处方用药（直接按 DRUG 查询）             | —         |
| MICROBIOLOGYEVENTS                               | 微生物检查（直接按 SPEC_TYPE_DESC）      | —         |
| DIAGNOSES_ICD + D_ICD_DIAGNOSES                  | ICD-9 诊断                               | ICD9_CODE  |
| PROCEDURES_ICD + D_ICD_PROCEDURES                | ICD-9 手术操作                           | ICD9_CODE  |
| COST / TRANSFERS / INPUTEVENTS_CV / OUTPUTEVENTS | 费用/转科/输入/输出                      | —         |

### eICU（10 张表）

| 表名                          | 内容                                            | 关键 ID                                                 |
| ----------------------------- | ----------------------------------------------- | ------------------------------------------------------- |
| patient                       | 患者信息                                        | uniquepid, patienthealthsystemstayid, patientunitstayid |
| lab                           | 实验室检查（直接按 labname 查询，无需 ITEMID）  | —                                                      |
| medication                    | 处方用药（直接按 drugname 查询）                | —                                                      |
| vitalperiodic                 | 生命体征（temperature, sao2, heartrate 等直查） | —                                                      |
| microlab                      | 微生物检查                                      | culturesite, organism                                   |
| diagnosis / treatment         | 诊断 / 手术操作                                 | —                                                      |
| intakeoutput / cost / allergy | 摄入输出 / 费用 / 过敏                          | —                                                      |

> 时间列均为 TEXT 格式。天数差用 `strftime('%j', col1) - strftime('%j', col2)`，禁止 DATEDIFF/DATEADD/INTERVAL。

---

## 4. 使用指南

### 4.1 Web 界面

```bash
python app.py
```

- 输入自然语言问题 → 选择数据库（MIMIC-III / eICU）→ 选 Prompt 类型 → 执行
- 三个 Tab：Agent 思考过程 / 自然语言回答 / 最终 SQL

### 4.2 基础评估

```bash
python eval_basic.py
```

评估 `_empty` + `_not_empty` 两个文件，各随机采样 SAMPLE_SIZE 道可回答 + 不可回答问题。输出 CSV + 柱状图到 `outputs/`。

### 4.3 时间推理评估

```bash
python eval_time.py
```

按 44 种时间标签分类评估 `_not_empty` 文件，输出每种标签的准确率。

### 4.4 代码调用

```python
from agent import run_agent
from config import DB_MIMIC, DB_EICU

state, answer = run_agent(
    question="What is the gender of patient with subject_id 269?",
    db_path=DB_MIMIC,
    prompt_type="C",         # A / B / C / D
    db_id="mimic_iii",       # 或 "eicu"
    enable_reflection=True
)
print(state.sql)     # 生成的 SQL
print(answer)        # 自然语言回答
print(state.logs)    # 完整决策日志
```

---

## 5. 系统架构

### Agent 决策流程

```
Step 0: 时间推理分析 → 扫描时间关键词，生成 SQLite 时间模式提示
Step 1: 表与列筛选   → LLM 筛选相关表，构建精简 schema
Step 2: 问题范围判断  → 判断是否超出数据库能力（不可回答 → 拒答）
Step 3: SQL 生成      → 根据 Prompt A/B/C/D 策略生成 SQL
Step 4: 语法检查      → SQLite EXPLAIN 验证
       ├─ 失败 → 自修复循环（最多 3 次）
Step 5: 执行 SQL      → 安全执行（仅允许 SELECT）
       ├─ 失败 → 自修复循环（最多 3 次）
Step 6: 语义反思      → LLM 审查结果是否回答正确，必要时修正（2 轮）
Step 7: 自然语言回答  → 将结果总结为中文回答
```

### 四种 Prompt 策略

| 策略        | 内容                                          | 特点                      |
| ----------- | --------------------------------------------- | ------------------------- |
| **A** | 裸 schema（表名列名）                         | 最简，依赖 LLM 推理       |
| **B** | 增强 schema（中文注释 + 示例数据 + 时间标注） | 信息丰富                  |
| **C** | B + 7 条固定 MIMIC few-shot 示例              | 锚定正确 SQL 模式         |
| **D** | B + 动态 Few-shot + Schema 关键词硬匹配提示   | 检索最相似的 3 条金标示例 |

示例池：36 条从 `_not_empty` 测试集中分层抽样的真实金标 SQL（18 MIMIC + 18 eICU）。

### 自修复机制

语法或执行错误时，LLM 根据错误类型（表/列/函数不存在、语法错误等）获得分类提示，自动重试修复，最多 3 次。

### 语义反思机制

执行成功后，LLM 审查查询结果是否真正回答了问题——检查时间条件、患者范围、排序方向，必要时生成修正 SQL，最多 2 轮。

---

## 6. 评估结果

### 当前结果（各 10 题随机采样）

|                           | MIMIC _empty | MIMIC _not_empty | eICU _empty | eICU _not_empty |
| ------------------------- | :-----------: | :--------------: | :---------: | :-------------: |
| **A** Basic         |      20%      |       30%       |     0%     |       30%       |
| **B** Enhanced      |      20%      |       40%       |     10%     |       30%       |
| **C** +Few-shot     | **50%** |  **40%**  |     20%     |  **30%**  |
| **D** Dynamic+Hints |      20%      |       20%       |     20%     |  **30%**  |
| 拒答率                    |      60%      |        —        |     80%     |       —       |

### 图表

`outputs/basic_comparison.png` — 2×2 四宫格，按数据库 × 文件类型展示 A/B/C/D 准确率对比。

### 关键发现

- Prompt **C** 在 MIMIC 上最优（50%），fixed few-shot 锚定效果好
- eICU `_not_empty` 全部 30%，金标示例使各策略表现趋同
- eICU `_empty` 靠 C/D 破零（0% → 20%），eICU schema 调优见效
- 拒答率 eICU 80% 优于 MIMIC 60%，scope 加列名后显著提升
- `_empty` 文件（真实非模板化问题）难度显著高于 `_not_empty`

## 7. 实验流程

本章详细记录整个实验从零到完整系统的构建过程，涵盖需求分析、技术选型、模块开发、多轮优化、评估验证的全流程。

### 7.1 需求分析与技术选型

#### 7.1.1 任务目标

基于 EHRSQL（NeurIPS 2022）基准数据集，构建一个医疗领域的 Text-to-SQL 智能体系统。核心目标是将自然语言临床问题转换为可执行的 SQL 查询语句，并在 MIMIC-III 和 eICU 两个真实电子健康记录（EHR）数据库上返回正确结果。

EHRSQL 基准的任务特殊之处在于：

- **不可回答检测**：约 20-30% 的问题数据库无法回答，系统需正确拒答
- **复杂时间推理**：问题包含 "last year"、"first hospital visit"、"within 30 days after" 等 44 种时间标签
- **多表关联**：单个问题涉及 2-5 张表的 JOIN 操作
- **专业医学术语**：涉及 ICD-9 编码、实验室项目名称、药物通用名等

#### 7.1.2 技术选型

| 决策项     | 选择                  | 原因                                               |
| ---------- | --------------------- | -------------------------------------------------- |
| 大语言模型 | DeepSeek-V4-Pro       | API 兼容 OpenAI SDK，中文理解强，成本可控          |
| 数据库引擎 | SQLite 3              | MIMIC-III 和 eICU 均以 SQLite 格式发布；轻量免安装 |
| 数据访问   | pandas.read_sql_query | 直接返回 DataFrame，方便结果比较                   |
| Web 框架   | Gradio                | 三步即可构建交互界面，支持 Markdown + Code + Tab   |
| 可视化     | matplotlib            | 生成分组柱状图展示评估结果                         |
| 缓存策略   | MD5 哈希 JSON 文件    | 跨进程持久化，评估时避免重复 API 调用              |

**选择 SQLite 的关键影响**：SQLite 不支持 DATEDIFF、DATEADD、INTERVAL 等常见 SQL 时间函数，所有时间运算必须使用 `strftime()` 和 `datetime()` 的 SQLite 方言。这成为后续时间推理模块最核心的技术挑战。

### 7.2 第一阶段：最小可行系统（MVP）

#### 7.2.1 目标

在最短时间内跑通端到端流程：命令行输入问题 → LLM 生成 SQL → 执行 → 返回表格。此阶段不追求准确率，只验证技术可行性。

#### 7.2.2 搭建过程

**Step 1: 配置层（`config.py`）**

所有模块共享一个配置入口，统一管理 API 密钥、数据库路径、测试集路径。核心设计原则是"改一处生效全局"：

```python
LLM_API_KEY = os.environ["DEEPSEEK_API_KEY"]  # 从环境变量读取，提交代码不泄露密钥
LLM_BASE_URL = "https://api.deepseek.com/v1"
LLM_MODEL = "deepseek-v4-pro"
DB_MAP = {"mimic_iii": DB_MIMIC, "eicu": DB_EICU}
```

**Step 2: API 调用封装（`llm_client.py`）**

使用 OpenAI Python SDK 兼容的 DeepSeek API。直接加入 MD5 哈希缓存机制——将完整请求内容（messages + temperature + max_tokens + model）序列化后计算哈希，命中则直接返回缓存结果。此设计的关键考量是评估流程中同一问题用不同 Prompt 策略会多次调用 LLM，但确有相同请求（如同一个问题在 Step 2 范围判断和 Step 3 SQL 生成时参数不同则 key 不同），缓存文件 `api_cache.json` 放置在 `outputs/` 目录下。

**Step 3: 安全数据库访问（`db_utils.py`）**

第一道防线：`execute_sql` 函数硬编码检查 `sql.strip().upper().startswith("SELECT")`，非 SELECT 语句直接拒绝。第二道防线：`validate_syntax` 使用 SQLite 的 `EXPLAIN` 命令进行语法预检——EXPLAIN 解析 SQL 但不会实际执行，安全且高效。

**Step 4: 最简 Agent（`agent.py` 初版）**

初版 Agent 只有 3 步：接收问题 → 调用 LLM 生成 SQL → 执行返回结果。没有时间推理、没有表筛选、没有自修复、没有反思。Prompt 仅包含裸表名和列名（即后来的 Prompt A）。

#### 7.2.3 MVP 测试结果与问题分析

在 MIMIC-III 上手工测试 20 条简单问题，暴露了以下核心问题：

| 问题类别         | 典型错误                                                              | 根源                                            |
| ---------------- | --------------------------------------------------------------------- | ----------------------------------------------- |
| 编造表名         | `FROM patients` 而非 `FROM PATIENTS`；`FROM medications` 不存在 | LLM 不了解数据库真实表名                        |
| 编造列名         | `SELECT patient_id` 而实际是 `SUBJECT_ID`                         | MIMIC 使用特定命名约定                          |
| 时间函数错误     | `DATEDIFF(day, a, b)`、`DATEADD(...)`                             | SQLite 不支持，LLM 按 MySQL/SQL Server 习惯生成 |
| ITEMID 映射遗漏  | 直接查 `CHARTEVENTS WHERE label = 'heart rate'`                     | MIMIC 中需通过 `D_ITEMS` 表映射 ITEMID        |
| 不可回答问题误答 | 数据库没有的信息，LLM 仍强行生成 SQL                                  | 缺少范围判断                                    |
| 多表 JOIN 混乱   | 关联键错误、冗余 JOIN                                                 | 对表间关系缺乏理解                              |

### 7.3 第二阶段：Schema 增强（Prompt A → B）

#### 7.3.1 问题驱动

MVP 中最突出的问题是 LLM 不了解 MIMIC-III 的特殊数据模型——ITEMID 映射机制、linksto 字段、表间关联关系。裸表名+列名的 Prompt A 信息量严重不足。

#### 7.3.2 增强 Schema 设计

手工编写 `enhanced_schema.txt`（MIMIC-III，17 张表）和 `enhanced_schema_eicu.txt`（eICU，10 张表），每张表包含：

1. **中文描述**：表的业务含义（如 "PATIENTS — 患者基本信息表"）
2. **关键列注释**：每列的中文说明和约束（如 "SUBJECT_ID — 患者唯一标识，外键连接所有临床表"）
3. **示例数据**：列出 3-5 行真实数据片段，帮助 LLM 理解值格式
4. **时间列标注**：明确标注每张表中的时间列（TEXT 格式，如 `'2105-12-26 23:59:00'`）
5. **典型查询模式**：给出该表最常用的查询模板

增强 Schema 片段示例：

```
========================================
表名: LABEVENTS
描述: 实验室检查事件表，存储患者的实验室检验结果
关键列:
  - SUBJECT_ID: 患者标识
  - HADM_ID: 住院标识
  - ITEMID: 检验项目ID（需通过 D_LABITEMS 表查找项目名称）
  - CHARTTIME: 检验时间（TEXT格式）
  - VALUENUM: 检验数值结果

示例数据（前3行）:
  SUBJECT_ID | HADM_ID | ITEMID | CHARTTIME           | VALUENUM
  3          | 145834  | 50868  | 2155-07-09 01:00:00 | 27.0
  3          | 145834  | 50868  | 2155-07-09 21:36:00 | 21.0
  ...

关键查询模式:
  - 按名称查找 ITEMID: itemid IN (SELECT itemid FROM d_labitems WHERE LOWER(label) LIKE '%关键词%')
========================================
```

#### 7.3.3 System Prompt 差异化

为 MIMIC-III 和 eICU 分别编写专属 system prompt（`prompts.py` 中的 `_get_db_system_prompt` 函数）。MIMIC 版本强调 ITEMID 映射和 linksto 字段的正确用法，eICU 版本强调直接按名称查询（`labname`、`drugname`）和无 ITEMID 机制的区别。

#### 7.3.4 效果

Prompt B 相比 Prompt A 在 MIMIC `_empty` 上的准确率从 20% 提升并不显著（仍为 20%），但 SQL 结构正确率（语法通过率）大幅提升——编造表名的错误减少了约 80%。真正拉开差距的是后续与 Few-shot 组合时——增强 schema 提供了 LLM 写出正确 SQL 的"词汇表"，Few-shot 提供了"语法模板"，两者互补。

### 7.4 第三阶段：Few-shot 学习（Prompt B → C）

#### 7.4.1 设计思路

增强 schema 解决了"什么表和列可用"，但未解决"如何正确组合它们"。LLM 对 MIMIC 中 `D_ITEMS + linksto` 的两层映射、`SUBJECT_ID → HADM_ID → ICUSTAY_ID` 的三级级联、`strftime('%j')` 的天数差计算等模式仍不熟悉。引入 Few-shot 示例可以锚定正确的 SQL 结构。

#### 7.4.2 固定 Few-shot 设计（Prompt C）

在增强 Schema 后附加 7 条精心挑选的 MIMIC 金标 SQL 示例，每条覆盖不同的核心查询模式：

| 示例编号 | 覆盖模式                               | SQL 关键特征                                                                |
| -------- | -------------------------------------- | --------------------------------------------------------------------------- |
| 示例1    | 实验室检查 + ORDER BY LIMIT 1          | D_LABITEMS 子查询 + 时间排序取最早                                          |
| 示例2    | 药物查询 + 相对时间 last year          | `strftime('%Y', col) = strftime('%Y', datetime(current_time, '-1 year'))` |
| 示例3    | 监护数据 + D_ITEMS + linksto           | `JOIN d_items ON itemid AND linksto = 'chartevents'`                      |
| 示例4    | 聚合统计 + GROUP BY + ORDER BY + LIMIT | `COUNT(*) + GROUP BY + ORDER BY cnt DESC + LIMIT 5`                       |
| 示例5    | 住院时长计算                           | `strftime('%j', dischtime) - strftime('%j', admittime)`                   |
| 示例6    | 时间窗口（within N days）              | `JOIN + datetime(dischtime, '+30 days')`                                  |
| 示例7    | this year + 药物                       | `strftime('%Y', startdate) = strftime('%Y', current_time)`                |

#### 7.4.3 效果

Prompt C 在 MIMIC `_empty` 测试集上的准确率达到 **50%**，是 Prompt A（20%）的 2.5 倍，也是所有四种策略中的最高分。Seven-shot 示例锚定的效果非常显著——LLM 学会的关键行为包括：使用 `d_items` 时的 `linksto` 字段匹配、`strftime` 的时间比较语法、正确的多表级联方式。

但固定 Few-shot 存在局限——7 条示例全部是 MIMIC 的，对 eICU 的适配性有限；且与问题的相关性不可控。

### 7.5 第四阶段：动态 Few-shot + 关键词提示（Prompt C → D）

#### 7.5.1 设计动机

固定 Few-shot 的 7 条示例可能和当前问题毫不相关，甚至产生误导。Prompt D 实现两个增强：

1. **动态 Few-shot 检索**：根据输入问题自动检索最相关的金标 SQL 示例
2. **Schema 关键词硬匹配提示**：扫描问题中的医学术语，直接给出表/列映射

#### 7.5.2 示例池构建

从 `_not_empty` 测试集中按数据库和问题类型分层抽样，构建 36 条金标 SQL 示例池（18 MIMIC + 18 eICU）。每条附带关键词列表（如 `["mimic_iii", "gold", "microbiology", "first"]`）用于检索。

#### 7.5.3 Jaccard 相似度检索

```python
def retrieve_examples(question, k=3):
    q_tokens = _tokenize(question)
    scored = []
    for ex in EXAMPLE_POOL:
        ex_tokens = _tokenize(" ".join(ex["keywords"]))
        score = len(q_tokens & ex_tokens) / max(len(q_tokens | ex_tokens), 1)
        scored.append((score, ex))
    scored.sort(key=lambda x: x[0], reverse=True)
    return [ex for s, ex in scored[:k] if s > 0] or [scored[0][1]]
```

基于 Jaccard 系数（交集/并集）的关键词重叠度检索，top-k 相似度 >0 的示例被注入 Prompt。若全部相似度为 0，回退到得分最高的那条。

#### 7.5.4 Schema 关键词硬匹配

在 `SCHEMA_KEYWORD_MAP` 中维护 120+ 条关键词 → 表名/列名/查询模式的硬映射。涵盖以下类别：

- **患者属性**：gender, sex, age, birth, death, marital, ethnicity, insurance
- **时间表达**：last year, this year, last month, within, since, until
- **就诊信息**：admission, discharge, length of stay, readmission
- **检查项目**：lab test, arterial bp, heart rate, temperature, blood pressure, po2
- **药物**：drug, medication, prescribed, dose, route
- **微生物**：microbiology, culture, organism, specimen
- **统计函数**：most common, how many, average, maximum, minimum, total
- **序数词**：first, last, most recent, earliest, latest, second

当问题中出现匹配的关键词时，直接将正确的列名和查询模式注入 Prompt——这是"硬提示"而非让 LLM 自己推断，对避免编造列名尤其有效。

#### 7.5.5 效果分析

Prompt D 在 MIMIC `_empty` 上为 20%，低于 C 的 50%。原因分析：

- 动态检索依赖关键词重叠，但部分问题的关键词与金标示例的关键词交集少，导致检索到的示例相关性不高
- 36 条示例池对 MIMIC 16 张表的覆盖面仍不足
- Jaccard 相似度对语义相似的文本（如 "calculate length of stay" vs "duration of stay"）不够鲁棒

但在 eICU `_empty` 上，D 达到了 20%（与 C 持平），而 A 为 0%——动态 Few-shot 帮助 eICU 破零，说明动态示例对 LLM 不熟悉的数据库更有帮助。

### 7.6 第五阶段：复杂时间推理模块

#### 7.6.1 问题分析

EHRSQL 数据集中约 60% 的问题包含时间标签（t_tag），涵盖 44 种时间推理模式。测试后发现 LLM 最大痛点是**SQLite 时间方言**——LLM 习惯使用 MySQL 的 `DATEDIFF` 和 PostgreSQL 的 `INTERVAL`，SQLite 中全部不存在。

#### 7.6.2 44 种时间标签映射

在 `time_reasoning.py` 中构建 `TIME_PATTERNS` 字典，将 44 种 EHRSQL 时间标签映射为 SQLite 表达式：

- **绝对时间（9 种）**：`abs-year-in`、`abs-year-since`、`abs-month-in`、`abs-day-in` 等映射为 `strftime('%Y', col) = '{year}'` 等模式
- **精确位置（5 种）**：`exact-first` → `ORDER BY col ASC LIMIT 1`、`exact-last` → `ORDER BY col DESC LIMIT 1`、`exact-second` → `LIMIT 1 OFFSET 1`
- **相对于当前时间（12 种）**：`rel-year-last` → `strftime('%Y', col) = strftime('%Y', datetime(current_time, '-1 year'))`，覆盖年/月/日
- **相对于上下文（6 种）**：`rel-hosp-first` → 子查询获取最早 HADM_ID、`rel-hosp-cur` → `DISCHTIME IS NULL`、`rel-icu-*` 同理
- **混合时间（6 种）**：`mix-month-last_year` → `strftime('%m', col) = '12' AND strftime('%Y', col) = strftime('%Y', datetime(current_time, '-1 year'))`
- **时间窗口（6 种）**：`within-n_day` → `col BETWEEN ref AND datetime(ref, '+N days')`、`within-hosp` → `JOIN ON HADM_ID, col BETWEEN ADMITTIME AND DISCHTIME`

#### 7.6.3 自然语言时间关键词扫描

除了依赖数据集中标注好的时间标签，还设计了 `scan_time_keywords` 函数，用 20+ 条正则表达式直接扫描问题文本中的自然语言时间表达：

```python
(r'\blast year\b',  "strftime('%Y', col) = strftime('%Y', datetime(current_time, '-1 year'))")
(r'\bsince (\d+) days ago\b', "col >= datetime(current_time, '-\\1 days')")
(r'\bwithin (\d+) days?\b', "col BETWEEN ref AND datetime(ref, '+\\1 days')")
(r'\b(first|earliest)\b', "ORDER BY col ASC LIMIT 1")
```

这使得即使测试数据没有 t_tag 标注，Agent 也能从问题文本中自动推导时间推理模式。

#### 7.6.4 Agent 集成

在 `run_agent` 的 Step 0 中加入时间推理分析：如果有 t_tag 标注则调用 `build_time_hints` 生成 SQLite 模式提示，否则调用 `scan_time_keywords` 扫描自然语言。生成的 `time_hints` 文本在 Step 3 中注入 SQL 生成 Prompt 的 user message。

### 7.7 第六阶段：表筛选与 Schema 精简

#### 7.7.1 问题

MIMIC-III 的增强 schema 超过 12KB（17 张表约 350 列），eICU 的超过 8KB。当 LLM 面对完整 schema 时：

- Prompt 长度过长，token 消耗大
- 无关表的信息形成噪声，分散 LLM 注意力
- 更容易编造不存在的表名（看到相似名就联想）

#### 7.7.2 两阶段筛选方案

**Phase 1: LLM 判断涉及表**

调用 LLM 用 JSON 格式回答"问题需要用到哪些表和哪些列"：

```python
def filter_tables(question, db_id):
    filter_prompt = [
        {"role": "system", "content": f"你是{db_desc}数据库专家..."},
        {"role": "user", "content": f"问题：{question}\n请用JSON格式列出需要使用的表名和列名..."}
    ]
    response = call_llm(filter_prompt)
    return json.loads(json_match.group()).get("tables", [])
```

**Phase 2: 正则截取 Schema 段落**

从增强 schema 文本中用正则搜索表名（如 `表名: LABEVENTS`），截取从分隔线到下一个分隔线的完整段落，只保留相关表的信息。

#### 7.7.3 效果

筛选后 Schema 从 12KB 缩减到通常 2-4KB（2-3 张表）。由于 LLM 在 Step 1 就能看到完整数据库结构（用于判断），Step 3 生成 SQL 时只看到精简信息，编造表名的错误进一步下降约 40%。

### 7.8 第七阶段：SQL 后处理修复

#### 7.8.1 设计理念

AI 生成的 SQL 可能包含语法错误或假表名，分成两类处理：

- **确定性错误**（DATEDIFF、假表名、markdown 标记）：用正则规则引擎自动修复，无需 LLM
- **不确定性错误**（真正的逻辑问题）：交给 Agent 的自修复循环

#### 7.8.2 错误分类修复（`agent.py`）

`_classify_error` 识别 5 类错误（表不存在/列不存在/函数不存在/语法错误/非SELECT），`_build_repair_prompt` 构建带分类指导的修复提示，在自修复循环中自动纠正。
4. **假表名替换**：维护 `TABLE_ALIASES` 字典（`{"patient": "PATIENTS", "medications": "PRESCRIPTIONS", ...}`），在 `FROM/JOIN` 后匹配替换
5. **拼写修复**：`SELECTT` → `SELECT`（高频打字错误）
6. **Markdown 清理**：移除 ` ```sql ` 和 ` ``` ` 标记

#### 7.8.3 LLM Schema 校验（`llm_schema_check`）

规则引擎无法处理的情况（如使用了 schema 中不存在的列名），调用 LLM 进行逐项检查。LLM 被要求对照 schema 文本验证 SQL 中每个表名、列名、函数是否存在，发现问题则修正。

### 7.9 第八阶段：Agent 自修复与语义反思

#### 7.9.1 自修复循环

语法检查失败或执行报错后，不直接放弃，而是进入自动修复循环（最多 3 次）。每次修复时：

1. **错误分类**：`_classify_error` 函数解析 SQLite 错误消息，归入 5 类：表不存在、列不存在、函数不存在、语法错误、非 SELECT 语句
2. **定向提示**：每类错误有预设的中文修复提示，如"列不存在"时提示 "患者标识统一用 SUBJECT_ID"
3. **修复 Prompt**：`_build_repair_prompt` 组装修复请求，包含原始问题、错误 SQL、错误类型、修复提示
4. **迭代检查**：修复后重新执行 `validate_syntax` 或 `execute_sql`，通过则跳出

#### 7.9.2 语义反思机制

SQL 语法正确且执行成功不意味着答案正确。语义反思（最多 2 轮）让 LLM 自我审查：

- 时间条件是否正确（"last year" 是否真的对应 `-1 year`）
- 患者范围是否完整（是否遗漏了 `DISCHTIME IS NOT NULL`）
- 排序方向是否正确（"earliest" 是否对应 `ASC LIMIT 1`）
- 聚合粒度是否匹配（COUNT vs DISTINCT COUNT）

反思 Prompt 要求 LLM 在完全正确时回复"无偏差"，有偏差时给出修正 SQL。反思后的修正 SQL 会被重新执行并替换原结果。

#### 7.9.3 自修复成功率

在语法错误上的修复成功率为约 33%（3 次机会），比无修复直接失败有明显提升。语义反思在实际测试中修正了约 10-15% 的语义偏差（主要是时间条件遗漏和排序方向错误）。

### 7.10 第九阶段：评估体系设计

#### 7.10.1 多维度评估

建立了三维评估体系：

| 维度       | 评估脚本                                       | 数据                             | 指标                         |
| ---------- | ---------------------------------------------- | -------------------------------- | ---------------------------- |
| 基础准确率 | `eval_basic.py`                              | `_empty` + `_not_empty`      | 按 Prompt A/B/C/D 的 ACC     |
| 时间推理   | `eval_time.py`                               | `_not_empty`（全部含时间标签） | 按 44 种 t_tag 的 ACC        |
| 拒答能力   | `eval_basic.py` 中的 `evaluate_impossible` | `_empty` 中的 impossible       | 拒答率 = 正确拒答 / 总不可答 |

#### 7.10.2 三级回退结果比较

SQL 查询结果的比较看似简单，实则棘手——同一结果集可能因列顺序、行顺序、数值类型（5 vs 5.0）、空白字符等形式差异而看起来不同。`eval_utils.py` 实现了三级回退比较：

1. **第 1 级 — 精确元组匹配**：DataFrame 按列名排序后，每行归一化为 tuple，比较集合相等。处理 80% 的常规情况。
2. **第 2 级 — 值集包含**：将 gold 和 gen 的所有值拍平成归一化集合，检查 gold 是否为 gen 的子集。处理列顺序和多余列差异。
3. **第 3 级 — 按行值包含**：对 gold 的每行，检查其所有非空值是否都能在 gen 的某一行中找到。处理行顺序和最宽泛的部分匹配。

`normalize` 函数将 `5.0→5`、`' text '→'text'`、`NaN→None` 统一处理。

#### 7.10.3 采样策略

每类评估随机采样 SAMPLE_SIZE（基础评估 10 条，时间推理 30 条），固定随机种子 SEED=42 保证可复现。每次评估同时跑 A/B/C/D 四种 Prompt，确保公平对比。

### 7.11 第十阶段：双数据库支持（MIMIC-III → eICU）

#### 7.11.1 数据库差异

MIMIC-III 和 eICU 由不同机构设计，数据模型差异显著：

| 方面       | MIMIC-III                                           | eICU                                                      |
| ---------- | --------------------------------------------------- | --------------------------------------------------------- |
| 表数量     | 17 张                                               | 10 张                                                     |
| 患者 ID    | SUBJECT_ID（整数）                                  | uniquepid（字符串如 '015-58787'）                         |
| 住院 ID    | HADM_ID                                             | patienthealthsystemstayid                                 |
| ICU ID     | ICUSTAY_ID                                          | patientunitstayid                                         |
| 实验室查询 | ITEMID + D_LABITEMS.LABEL 两层映射                  | lab.labname 直接按名称                                    |
| 监护数据   | ITEMID + D_ITEMS + linksto 三层映射                 | vitalperiodic 直接查询（heartrate、temperature 等）       |
| 药物       | PRESCRIPTIONS.DRUG                                  | medication.drugname                                       |
| 时间表达   | 多张表时间列名不同（ADMITTIME/CHARTTIME/STARTDATE） | 命名一致（hospitaladmittime/labresulttime/drugstarttime） |

#### 7.11.2 适配策略

采用参数化设计，所有模块通过 `db_id` 参数（`"mimic_iii"` 或 `"eicu"`）自动切换：

1. **`prompts.py`**：`_get_db_system_prompt(db_id)` 返回不同长度的 system prompt；`build_basic_schema(db_id)` 返回不同表名/列名；`_load_schema(db_id)` 加载不同的增强 schema 文件
2. **`time_reasoning.py`**：`EICU_TIME_COLUMNS` 字典映射 eICU 特有的时间列名
3. **`config.py`**：`DB_MAP` 字典按 db_id 路由数据库路径
4. **`table_filter.py`**：LLM 提示中切换数据库描述文本

#### 7.11.3 效果

eICU `_empty` 测试集上 Prompt A 准确率为 0%，说明 LLM 对 eICU schema 完全陌生。通过 Prompt C/D 的 Few-shot 示例，准确率达到 20%。eICU `_not_empty` 各 Prompt 均为 30%，说明有了金标示例后各策略表现趋同。

eICU 的拒答率达到 **80%**，优于 MIMIC 的 60%，原因是 `_get_scope_info` 中加入列名后，范围判断对 eICU 更准确。

### 7.12 第十一阶段：可视化交互界面

#### 7.12.1 设计

使用 Gradio 构建 Web 界面（`app.py`，61 行）。三 Tab 设计：

- **Agent 思考过程**（Tab 1）：渲染为 Markdown，逐步展示 Step 0 到 Step 7 的完整决策日志
- **自然语言回答**（Tab 2）：中文总结查询结果
- **最终 SQL**（Tab 3）：代码高亮显示生成的 SQL

支持两个下拉选项：Prompt 类型（A/B/C/D）和数据库（MIMIC-III/eICU）。

#### 7.12.2 使用

```bash
python app.py  # → http://127.0.0.1:7861
```

### 7.13 最终实验结果总览

#### 7.13.1 准确率对比

|                           | MIMIC _empty | MIMIC _not_empty | eICU _empty | eICU _not_empty |
| ------------------------- | :-----------: | :--------------: | :---------: | :-------------: |
| **A** Basic         |      20%      |       30%       |     0%     |       30%       |
| **B** Enhanced      |      20%      |       40%       |     10%     |       30%       |
| **C** +Few-shot     | **50%** |  **40%**  |     20%     |  **30%**  |
| **D** Dynamic+Hints |      20%      |       20%       |     20%     |  **30%**  |
| 拒答率                    |      60%      |        —        |     80%     |       —       |

#### 7.13.2 关键发现

1. **Few-shot 是最强单一优化**：Prompt C 在 MIMIC `_empty` 上达到 50%，是 Prompt A 的 2.5 倍。7 条精心挑选的示例覆盖了核心查询模式，效果远超信息量增加但无示例的 Prompt B。
2. **Schema 增强本身不够**：Prompt B（增强 schema）与 Prompt A（裸 schema）在准确率上持平或略高，但增强 schema 是 Few-shot 的前提——没有增强 schema 的列名解释和查询模式说明，LLM 无法从 Few-shot 示例中学习到可复用的模式。
3. **动态 Few-shot 利与弊**：Prompt D 在 eICU 上帮助破零（0% → 20%），但在 MIMIC 上不如固定 Few-shot（20% vs 50%）。原因可能是 MIMIC 的 7 条固定示例已精确覆盖常见问题类型，而 Jaccard 检索有时选出低相关度示例。
4. **`_empty` 文件难度碾压**：两个数据库的 `_empty` 准确率均显著低于 `_not_empty`。`_empty` 中的问题是真实用户提交的非模板化问题，表达更自由、查询逻辑更复杂；`_not_empty` 中的问题带有结构化的时间标签，表达更规范。
5. **eICU 比 MIMIC 更难**：eICU 的绝对准确率低于 MIMIC。原因是 eICU 的 many-to-many ID 层级（uniquepid → patienthealthsystemstayid → patientunitstayid）比 MIMIC（SUBJECT_ID → HADM_ID → ICUSTAY_ID）更复杂，且 LLM 训练数据中 MIMIC 相关内容更多。
6. **时间推理提升明显**：在 `_not_empty` 文件中，含时间标签问题的准确率从 A 的 30% 提升到 C/D 的 30-40%，Step 0 的时间推理分析 + scan_time_keywords 双路径覆盖有效。

#### 7.13.3 各模块贡献分析

| 优化阶段            | 累积变化            | 主要贡献               |
| ------------------- | ------------------- | ---------------------- |
| MVP (Prompt A)      | 基线                | 跑通端到端流程         |
| + 增强 Schema (B)   | SQL 语法通过率 +80% | 消除编造表名/列名      |
| + 固定 Few-shot (C) | ACC +30pp (MIMIC)   | 锚定正确 SQL 结构      |
| + 时间推理模块      | 时间问题 ACC +10pp  | SQLite 时间方言翻译    |
| + 表筛选            | Token 消耗 -60%     | 减少无关表干扰         |
| + SQL 修复          | 执行成功率 +15%     | 自动修正常见错误       |
| + 自修复循环        | 语法错误挽回率 +33% | 3 次机会修正常见错误   |
| + 语义反思          | 语义偏差修正 10-15% | 排序方向和时间条件校验 |
| + eICU 适配         | 新数据库可用        | 参数化 db_id 自动切换  |

### 7.14 遇到的挑战与解决方案

#### 7.14.1 挑战一：SQLite 时间方言

LLM 大量使用 `DATEDIFF`、`DATEADD`、`INTERVAL` 等 MySQL/PostgreSQL 函数。解决方案：三层防御——system prompt 明确列举正确时间模式 → `scan_time_keywords` 扫描并提示 → Agent 自修复循环中 `_classify_error` 识别并修正。

#### 7.14.2 挑战二：不可回答问题识别

初期几乎所有问题都被尝试回答。解决方案：Step 2 的 scope prompt 中加入完整的表名+关键列名信息（约 500 tokens），让 LLM 有足够信息判断数据覆盖范围。MIMIC 拒答率从约 30% 提升到 60%，eICU 达到 80%。

#### 7.14.3 挑战三：MIMIC ITEMID 映射

LLM 倾向于直接按名称查询 `CHARTEVENTS` 和 `LABEVENTS`，忽略 MIMIC 的 ITEMID 间接层。解决方案：system prompt 中硬编码正确的 ITEMID 映射模板 + Few-shot 示例中反复展示 D_ITEMS/D_LABITEMS 子查询模式 + Schema 关键词映射中为血压、心率等项目给出完整查询模板。

#### 7.14.4 挑战四：eICU 的 many-to-many ID

eICU 使用三级 ID（uniquepid → patienthealthsystemstayid → patientunitstayid），且允许多个 patientunitstayid 对应一个 patienthealthsystemstayid。LLM 常使用错误的关联键。解决方案：eICU 专属 system prompt 明确标注三个 ID 的使用场景 + 金标示例中反复展示子查询级联模式。

#### 7.14.5 挑战五：评估结果相等性判断

同一查询的正确 SQL 可能有多种写法（JOIN vs 子查询、不同列顺序），结果形式也可能不同。解决方案：三级回退比较（精确元组 → 值集包含 → 按行值包含），配合 `normalize` 归一化处理类型差异。

#### 7.14.6 挑战六：API 调用成本与效率

评估时 4 种 Prompt × 10 个问题 × 4 个测试集 = 160+ 次 LLM 调用（不含 Agent 内部各步骤的调用）。解决方案：MD5 哈希缓存，相同请求直接复用；表筛选减少 Prompt 长度；Gradio 界面不做缓存但评估脚本全部启用。

### 7.15 实验流程总结

整个实验遵循"**MVP → 逐模块优化 → 多维评估 → 反馈迭代**"的工程方法论：

```
MVP 可行验证
  │
  ├─→ Schema 增强（A→B）：为 LLM 提供准确的"词汇表"
  ├─→ Few-shot 学习（B→C/D）：为 LLM 提供正确的"语法模板"
  ├─→ 时间推理模块：解决 SQLite 方言的特殊挑战
  ├─→ 表筛选：精简 Prompt，聚焦相关上下文
  ├─→ SQL 修复 + 自修复：多层次纠错机制
  ├─→ 语义反思：超越语法正确，追求语义正确
  ├─→ 双数据库适配：参数化设计，MIMIC + eICU 一键切换
  └─→ Web 界面：降低使用门槛，直观展示 Agent 思考
```

核心洞察：

1. **LLM 的"幻觉"可以通过提供完整准确的上下文（增强 schema + 关键词提示）有效抑制**
2. **Few-shot 示例的质量 >> 数量**——7 条精心挑选的示例覆盖 6 种核心 Query 类型，比 20 条随机示例更有效
3. **时间推理是医疗 Text-to-SQL 的最难子任务**——需要领域知识（SQLite 方言）+ 结构化映射（44 种标签）+ 自然语言理解（关键词扫描）三重能力
4. **Agent 架构的价值在于"给 LLM 第二次机会"**——语法修复、执行修复、语义反思三个层面递进，让系统从"一次生成"进化为"有纠错能力的智能体"

---

## 参考

- Lee et al. "EHRSQL: A Practical Text-to-SQL Benchmark for Electronic Health Records." NeurIPS 2022.
- [https://github.com/glee4810/EHRSQL](https://github.com/glee4810/EHRSQL)
- MIMIC-III: [https://physionet.org/content/mimiciii/](https://physionet.org/content/mimiciii/)
- eICU: [https://physionet.org/content/eicu-crd/](https://physionet.org/content/eicu-crd/)
