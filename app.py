"""EHRSQL 医疗 NL2SQL — Gradio 前端"""
import sys, os, re
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gradio as gr
import traceback

run_agent = None
DB_MAP = None
try:
    from agent import run_agent
    from config import DB_MAP
    BACKEND_AVAILABLE = True
except Exception:
    BACKEND_AVAILABLE = False

# ====== 预置示例 ======
PRESET_QUESTIONS = {
    "mimic_iii": {
        "answerable": "What is the gender of patient with subject_id 269?",
        "impossible": "What eye drops can be prescribed for patients with dry eyes?",
        "self_repair": "Has patient 18677 been prescribed any medication last year?",
    },
    "eicu": {
        "answerable": "What are the methods of intake for clonidine?",
        "impossible": "What is the average delay time for appointments in the cardiology department?",
        "self_repair": "What was the heart rate of patient 002-14864 during their last vital check?",
    },
}

MOCK_RESULTS = {
    "mimic_iii": {
        PRESET_QUESTIONS["mimic_iii"]["answerable"]: {
            "answer": "患者 subject_id 为 269 的性别为**男性 (M)**。",
            "sql": "SELECT GENDER FROM PATIENTS WHERE SUBJECT_ID = 269;",
            "answerable": "可回答",
            "time_reasoning": "",
            "repair_count": 0,
            "reflection": "无偏差",
            "logs": [
                "### Step 1: 筛选相关表和列",
                "筛选结果：[{'name': 'patients', 'columns': ['subject_id', 'gender']}]",
                "✅ 筛选到 1 张相关表",
                "### Step 2: 问题范围判断",
                "判断结果：可回答",
                "✅ 问题在数据库范围内",
                "### Step 3: 生成 SQL（Prompt 类型: B）",
                "生成的 SQL：SELECT GENDER FROM PATIENTS WHERE SUBJECT_ID = 269;",
                "### Step 4: 语法检查",
                "✅ 语法检查通过",
                "### Step 5: 执行 SQL",
                "✅ 执行成功，返回 1 行数据",
                "### Step 6: 语义反思",
                "✅ 第1轮反思确认无偏差",
                "### Step 7: 生成自然语言回答",
            ],
        },
        PRESET_QUESTIONS["mimic_iii"]["impossible"]: {
            "answer": "抱歉，该问题超出了数据库能回答的范围。",
            "sql": "",
            "answerable": "不可回答：数据库中不包含眼科处方或眼药水相关数据",
            "time_reasoning": "",
            "repair_count": 0,
            "reflection": "",
            "logs": [
                "### Step 1: 筛选相关表和列",
                "筛选结果：[{'name': 'prescriptions', 'columns': ['drug', 'route']}]",
                "### Step 2: 问题范围判断",
                "判断结果：不可回答",
                "❌ 数据库仅包含住院处方记录，无眼科专科用药数据",
            ],
        },
        PRESET_QUESTIONS["mimic_iii"]["self_repair"]: {
            "answer": "患者 18677 在过去一年中曾被开具过药物处方。",
            "sql": "SELECT COUNT(*) > 0 FROM PRESCRIPTIONS WHERE SUBJECT_ID = 18677 AND strftime('%Y', STARTDATE) = strftime('%Y', datetime(current_time, '-1 year'));",
            "answerable": "可回答",
            "time_reasoning": "检测到 'last year' → strftime('%Y', col) = strftime('%Y', datetime(current_time, '-1 year'))",
            "repair_count": 1,
            "reflection": "修正了 DATEDIFF 错误，替换为 SQLite strftime 函数",
            "logs": [
                "### Step 3: 生成 SQL",
                "原始 SQL：SELECT COUNT(*) FROM PRESCRIPTIONS WHERE SUBJECT_ID = 18677 AND DATEDIFF(year, STARTDATE, GETDATE()) = 1;",
                "### Step 4: 语法检查",
                "❌ 错误: no such function: DATEDIFF",
                "### 自修复尝试 1/3",
                "错误分类：函数不存在 → 修复提示：SQLite中不存在DATEDIFF...",
                "修正后 SQL：SELECT COUNT(*) > 0 FROM PRESCRIPTIONS WHERE SUBJECT_ID = 18677 AND strftime('%Y', STARTDATE) = strftime('%Y', datetime(current_time, '-1 year'));",
                "✅ 修复成功",
                "### Step 5: 执行 SQL",
                "✅ 执行成功",
            ],
        },
    },
    "eicu": {
        PRESET_QUESTIONS["eicu"]["answerable"]: {
            "answer": "Clonidine 的给药途径包括：**oral**、**transdermal**、**epidural** 等。",
            "sql": "SELECT DISTINCT routeadmin FROM medication WHERE drugname = 'clonidine';",
            "answerable": "可回答",
            "time_reasoning": "",
            "repair_count": 0,
            "reflection": "无偏差",
            "logs": [
                "### Step 1: 筛选相关表和列",
                "筛选结果：[{'name': 'medication', 'columns': ['drugname', 'routeadmin']}]",
                "### Step 2: 问题范围判断",
                "判断结果：可回答",
                "✅ eICU medication 表含 drugname 和 routeadmin 列",
                "### Step 3: 生成 SQL（Prompt 类型: B）",
                "SQL：SELECT DISTINCT routeadmin FROM medication WHERE drugname = 'clonidine';",
                "### Step 4: 语法检查 ✅",
                "### Step 5: 执行 SQL ✅",
                "### Step 6: 语义反思 ✅",
                "### Step 7: 生成自然语言回答",
            ],
        },
        PRESET_QUESTIONS["eicu"]["impossible"]: {
            "answer": "抱歉，该问题超出了数据库能回答的范围。",
            "sql": "",
            "answerable": "不可回答：数据库中不包含门诊预约等待时间数据",
            "time_reasoning": "",
            "repair_count": 0,
            "reflection": "",
            "logs": [
                "### Step 2: 问题范围判断",
                "判断结果：不可回答",
                "❌ eICU 数据库仅含住院和 ICU 记录，无门诊预约系统数据",
            ],
        },
        PRESET_QUESTIONS["eicu"]["self_repair"]: {
            "answer": "患者 002-14864 最后一次生命体征检查时的心率为 **78 bpm**。",
            "sql": "SELECT heartrate FROM vitalperiodic WHERE patientunitstayid IN (SELECT patientunitstayid FROM patient WHERE uniquepid = '002-14864') ORDER BY observationtime DESC LIMIT 1;",
            "answerable": "可回答",
            "time_reasoning": "检测到 'last' → ORDER BY observationtime DESC LIMIT 1",
            "repair_count": 1,
            "reflection": "修正了表名 hallucination（vital_signs → vitalperiodic）",
            "logs": [
                "### Step 3: 生成 SQL",
                "原始 SQL：SELECT heartrate FROM vital_signs WHERE patient_id = '002-14864' ORDER BY observation_time DESC LIMIT 1;",
                "### Step 4: 语法检查",
                "❌ 错误: no such table: vital_signs",
                "### 自修复尝试 1/3",
                "错误分类：表不存在 → 修复提示：检查表名拼写...",
                "修正后 SQL：SELECT heartrate FROM vitalperiodic WHERE...",
                "✅ 修复成功",
            ],
        },
    },
}


def _call_backend(question, db_id, prompt_type="B"):
    """调真实 Agent，失败时返回 None"""
    if not BACKEND_AVAILABLE or run_agent is None or DB_MAP is None:
        return None
    try:
        state, answer = run_agent(
            question, DB_MAP[db_id], prompt_type=prompt_type,
            enable_reflection=True, db_id=db_id
        )
        time_info = ""
        for log in state.logs:
            if "时间" in log:
                time_info = log
                break
        return {
            "answer": answer,
            "sql": state.sql or "",
            "answerable": "可回答" if state.success else f"不可回答",
            "time_reasoning": time_info,
            "repair_count": state.repair_count,
            "reflection": "",
            "logs": state.logs,
        }
    except Exception as e:
        return {
            "answer": f"系统错误: {e}",
            "sql": "",
            "answerable": f"不可回答：系统错误",
            "time_reasoning": "",
            "repair_count": 0,
            "reflection": "",
            "logs": [str(e), traceback.format_exc()],
        }


def _get_or_mock(question, db_id, prompt_type="B"):
    """优先调后端，命中预置示例则直接用 mock（更快）"""
    mock_db = MOCK_RESULTS.get(db_id, {})
    if question in mock_db:
        return mock_db[question]
    backend = _call_backend(question, db_id, prompt_type)
    if backend is not None:
        return backend
    return {
        "answer": "(未连接后端，这是模拟回答) 请确保 DeepSeek API 可用。",
        "sql": "-- 无后端",
        "answerable": "未知",
        "time_reasoning": "",
        "repair_count": 0,
        "reflection": "",
        "logs": ["未检测到后端连接"],
    }


# ====== CSS ======
CSS = r"""
@import url('https://fonts.googleapis.com/css2?family=Georgia&family=Noto+Serif+SC:wght@400;600&display=swap');

:root {
  --bg: #f5f0e8;
  --surface: #fffaf2;
  --surface2: #f0ebe0;
  --text: #3a3530;
  --textDim: #8a8078;
  --accent: #c0392b;
  --accentDim: #a93226;
  --blue: #3a6d99;
  --green: #4a8c5c;
  --orange: #b87333;
  --border: #d5cec3;
  --mimic: #4a7fb5;
  --eicu: #5a9e8f;
  --fontBody: 'Georgia', 'Noto Serif SC', serif;
  --fontMono: 'JetBrains Mono', 'Fira Code', 'Consolas', monospace;
  --radius: 6px;
  --shadow: 4px 4px 0px rgba(0,0,0,0.08);
}

/* Noise texture background */
body {
  background-color: var(--bg) !important;
  font-family: var(--fontBody) !important;
}
.gradio-container {
  background:
    url("data:image/svg+xml,%3Csvg viewBox='0 0 256 256' xmlns='http://www.w3.org/2000/svg'%3E%3Cfilter id='n'%3E%3CfeTurbulence type='fractalNoise' baseFrequency='0.9' numOctaves='4' stitchTiles='stitch'/%3E%3C/filter%3E%3Crect width='100%25' height='100%25' filter='url(%23n)' opacity='0.08'/%3E%3C/svg%3E"),
    var(--bg) !important;
  max-width: 100% !important;
  animation: blurIn 0.6s ease-out;
}
@keyframes blurIn {
  from { filter: blur(8px); opacity: 0; }
  to   { filter: blur(0); opacity: 1; }
}

/* Header / DB toggle */
.db-toggle-row { display: flex; gap: 0; justify-content: center; margin-bottom: 24px; }
.db-btn {
  text-align: center; padding: 8px 40px; cursor: pointer;
  font-family: var(--fontBody); font-size: 14px; font-weight: 600;
  letter-spacing: 0.5px; border: 1px solid var(--border);
  background: var(--surface); color: var(--textDim);
  transition: all 0.2s;
}
.db-btn:first-child { border-radius: var(--radius) 0 0 var(--radius); }
.db-btn:last-child  { border-radius: 0 var(--radius) var(--radius) 0; }
.db-btn.active-mimic { background: var(--mimic); color: #fff; border-color: var(--mimic); }
.db-btn.active-eicu  { background: var(--eicu); color: #fff; border-color: var(--eicu); }

/* Main layout: sidebar + content */
.main-row { display: flex; gap: 20px; }
.sidebar {
  width: 260px; min-width: 260px; background: var(--surface);
  border: 1px solid var(--border); border-radius: var(--radius);
  padding: 16px; box-shadow: var(--shadow);
}
.sidebar h3 {
  font-size: 13px; letter-spacing: 2px; text-transform: uppercase;
  color: var(--textDim); margin: 0 0 12px 0; font-weight: 400;
}
.content { flex: 1; min-width: 0; }

/* Result card */
.result-card {
  background: var(--surface); border: 1px solid var(--border);
  border-radius: var(--radius); padding: 24px; margin-bottom: 16px;
  box-shadow: var(--shadow); position: relative;
}
.result-card:nth-child(even) { margin-left: -4px; }
.result-card:nth-child(odd)  { margin-right: -4px; }

/* Tags / badges */
.tag {
  display: inline-block; padding: 3px 10px; border-radius: var(--radius);
  font-size: 12px; font-weight: 600; letter-spacing: 0.5px;
  margin-right: 8px;
}
.tag-db     { background: var(--surface2); color: var(--blue); border: 1px solid var(--blue); }
.tag-ok     { background: #d4edda; color: #2d6a3f; }
.tag-no     { background: #fce4e4; color: var(--accent); }
.tag-repair { background: #fef3e0; color: #8a5c1a; }

/* SQL block */
.sql-block {
  background: #e8e2d8; border: 1px solid var(--border); border-radius: var(--radius);
  padding: 16px; margin: 12px 0; font-family: var(--fontMono); font-size: 13px;
  color: var(--text); overflow-x: auto; position: relative;
}

/* Collapsible */
.collapse-header {
  cursor: pointer; padding: 8px 0; color: var(--textDim);
  font-size: 13px; border-bottom: 1px solid var(--border);
  user-select: none;
}
.collapse-content { padding: 12px 0; font-size: 13px; color: var(--textDim); }

/* Agent log timeline */
.log-timeline { margin-top: 12px; }
.log-step {
  padding: 12px 16px; margin-bottom: 1px;
  background: var(--surface2); border-left: 2px solid var(--border);
  font-family: var(--fontMono); font-size: 12px; color: var(--textDim);
}
.log-step:first-child { border-radius: var(--radius) var(--radius) 0 0; }
.log-step:last-child  { border-radius: 0 0 var(--radius) var(--radius); }
.log-step:only-child  { border-radius: var(--radius); }
.log-step.step-main   { border-left-color: var(--blue); color: var(--text); }
.log-step.step-repair { border-left-color: var(--orange); background: #fef7ed; }
.log-step.step-ok     { border-left-color: var(--green); }
.log-step.step-fail   { border-left-color: var(--accent); }
.log-step-content { padding-left: 16px; margin-top: 6px; }
.log-step-content div { padding: 2px 0; }

/* History item */
.history-item {
  padding: 10px 12px; border-radius: var(--radius); cursor: pointer;
  margin-bottom: 6px; font-size: 13px; color: var(--textDim);
  background: var(--surface2); border: 1px solid transparent;
  transition: all 0.15s;
}
.history-item:hover  { border-color: var(--border); color: var(--text); }
.history-item.active { border-color: var(--accent); color: var(--text); background: var(--surface); }

/* Input area */
.input-row {
  display: flex; gap: 8px; background: var(--surface);
  border: 1px solid var(--border); border-radius: var(--radius);
  padding: 8px; box-shadow: var(--shadow);
}

/* Repair banner */
.repair-banner {
  background: linear-gradient(90deg, #fef3e0 0%, transparent 100%);
  border-left: 3px solid var(--orange); padding: 8px 12px;
  border-radius: var(--radius); margin-bottom: 12px; font-size: 13px;
}

/* Hide Gradio default stuff */
footer { display: none !important; }
"""

# ====== Build UI ======
with gr.Blocks(css=CSS, title="EHRSQL — 医疗 NL2SQL 智能体") as demo:

    # State
    current_db = gr.State("mimic_iii")
    history_map = gr.State({})

    # === Header ===
    gr.HTML("""
    <div style="text-align:center;margin-bottom:32px;">
      <h1 style="font-size:36px;font-weight:400;letter-spacing:1px;color:#3a3530;margin:0;">
        EHRSQL <span style="color:#c0392b;">·</span> 医疗自然语言查询
      </h1>
      <p style="color:#8a8078;font-size:14px;margin:8px 0 0;">
        MIMIC-III & eICU · DeepSeek · 复杂时间推理
      </p>
    </div>
    """)

    # === DB Toggle ===
    gr.HTML("""
    <div class="db-toggle-row">
      <div id="btn-mimic" class="db-btn active-mimic" onclick="
        document.getElementById('btn-mimic').className='db-btn active-mimic';
        document.getElementById('btn-eicu').className='db-btn';
      ">MIMIC-III</div>
      <div id="btn-eicu" class="db-btn" onclick="
        document.getElementById('btn-eicu').className='db-btn active-eicu';
        document.getElementById('btn-mimic').className='db-btn';
      ">eICU</div>
    </div>
    """)

    # === Main Row ===
    with gr.Row(elem_classes="main-row"):
        # Content (left)
        with gr.Column(scale=3, elem_classes="content"):
            # Result area
            result_html = gr.HTML("""
            <div style="text-align:center;padding:60px 0;color:#8a8078;">
              <p style="font-size:15px;margin:0;">输入自然语言医疗问题，生成 SQL 查询</p>
            </div>
            """)

            # Input area
            with gr.Row(elem_classes="input-row"):
                question_input = gr.Textbox(
                    placeholder="请输入医疗问题，例如：What is the gender of patient with subject_id 269?",
                    show_label=False, scale=5, lines=2, container=False,
                    elem_id="question-input",
                )
                submit_btn = gr.Button(
                    "生成 SQL", variant="primary", scale=1,
                    elem_id="submit-btn",
                )

            # Prompt type selector below input
            with gr.Accordion("⚙️ 高级设置", open=False):
                prompt_radio = gr.Radio(
                    choices=["基础 Schema (A)", "增强 Schema (B)", "增强 + Few-shot (C)", "动态 Few-shot + 提示 (D)"],
                    value="增强 Schema (B)", label="Prompt 策略",
                )

        # Sidebar (right)
        with gr.Column(scale=1, elem_classes="sidebar"):
            gr.HTML('<h3>📋 历史查询</h3>')
            history_radio = gr.Radio(
                choices=[],
                value=None,
                show_label=False,
                interactive=True,
                elem_id="history-radio",
            )

    # ====== Callback ======
    def on_submit(question, db_id, prompt_label, hm):
        if not question or not question.strip():
            return _render_empty(), gr.update(), hm

        db_id = db_id or "mimic_iii"
        prompt_map = {"基础 Schema (A)": "A", "增强 Schema (B)": "B", "增强 + Few-shot (C)": "C", "动态 Few-shot + 提示 (D)": "D"}
        ptype = prompt_map.get(prompt_label, "B")
        question = question.strip()

        result = _get_or_mock(question, db_id, ptype)

        # Store question + result in history
        label = question[:50] + ("..." if len(question) > 50 else "")
        hm = dict(hm)  # make mutable copy
        hm[label] = {"question": question, "result": result, "db_id": db_id}
        labels = [label] + [k for k in hm if k != label][:19]
        return _render_result(result, db_id, question), gr.update(choices=labels, value=None), hm

    def on_history_select(selected_label, db_id, hm):
        if not selected_label or selected_label not in hm:
            return _render_empty()
        entry = hm[selected_label]
        return _render_result(entry["result"], entry["db_id"], entry["question"])

    def clear_input():
        return ""

    submit_btn.click(
        fn=on_submit,
        inputs=[question_input, current_db, prompt_radio, history_map],
        outputs=[result_html, history_radio, history_map],
    ).then(fn=clear_input, outputs=[question_input])

    history_radio.change(
        fn=on_history_select,
        inputs=[history_radio, current_db, history_map],
        outputs=[result_html],
    )

    question_input.submit(
        fn=on_submit,
        inputs=[question_input, current_db, prompt_radio, history_map],
        outputs=[result_html, history_radio, history_map],
    ).then(fn=clear_input, outputs=[question_input])

    # ====== Render helpers ======
    def _render_empty():
        return """
        <div style="text-align:center;padding:60px 0;color:#8a8078;">
          <p style="font-size:15px;margin:0;">输入自然语言医疗问题，生成 SQL 查询</p>
        </div>"""

    def _render_result(r, db_id, question):
        html = '<div class="result-card">'

        # Question
        html += f'<span style="font-size:15px;color:#3a3530;">{question}</span>'

        # Answerability
        answerable = r.get("answerable", "可回答")
        if "不可回答" in answerable:
            reason = answerable.replace("不可回答", "").replace("：", "").replace(":", "").strip()
            html += f'<div style="margin-top:12px;"><span class="tag tag-no">❌ 不可回答</span>'
            if reason:
                html += f'<span style="font-size:13px;color:#c0392b;margin-left:4px;">{reason}</span>'
            html += '</div>'
        else:
            html += f'<div style="margin-top:12px;"><span class="tag tag-ok">✓ 可回答</span></div>'

        # Repair banner
        if r.get("repair_count", 0) > 0:
            html += f'''
            <div class="repair-banner" style="margin-top:12px;">
              ⚠️ 已自我修正 <b>{r["repair_count"]}</b> 次
            </div>'''

        # SQL block
        sql = r.get("sql", "")
        if sql:
            escaped_sql = sql.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
            html += f'''
            <div class="sql-block">
              <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:8px;">
                <span style="font-size:11px;letter-spacing:1px;color:#8a8078;">SQL</span>
              </div>
              <code style="font-family:var(--fontMono);font-size:13px;white-space:pre-wrap;">{escaped_sql}</code>
            </div>'''

        # Time reasoning
        time_info = r.get("time_reasoning", "")
        if time_info:
            html += f'''
            <details style="margin-top:8px;">
              <summary class="collapse-header">🔍 时间推理</summary>
              <div class="collapse-content">{time_info}</div>
            </details>'''

        # Reflection
        reflection = r.get("reflection", "")
        if reflection:
            html += f'''
            <details style="margin-top:4px;">
              <summary class="collapse-header">💭 反思过程</summary>
              <div class="collapse-content">{reflection}</div>
            </details>'''

        # Agent logs — grouped by step, collapsible
        logs = r.get("logs", [])
        if logs:
            html += '''
            <details style="margin-top:8px;">
              <summary class="collapse-header">📝 Agent 决策日志</summary>
            <div class="log-timeline">'''
            in_step = False
            for line in logs:
                line_clean = re.sub(r'^###\s*', '', line)
                line_esc = line_clean.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
                # Strip redundant ✓/✗ when ✅/❌ already present
                line_esc = re.sub(r'^✓\s*', '', line_esc)
                line_esc = re.sub(r'^✗\s*', '', line_esc)
                # Step header
                if line_clean.startswith("Step") or "自修复尝试" in line_clean:
                    if in_step:
                        html += '</div></div>'  # close content + close previous step
                    css = "step-main" if "Step" in line_clean else "step-repair"
                    html += f'<div class="log-step {css}"><b>{line_esc}</b><div class="log-step-content">'
                    in_step = True
                else:
                    if not in_step:
                        html += '<div class="log-step"><div class="log-step-content">'
                        in_step = True
                    if line_esc.strip():
                        html += f'<div>{line_esc}</div>'
            if in_step:
                html += '</div></div>'  # close last step
            html += '</div></details>'

        # Answer
        answer = r.get("answer", "")
        if answer:
            html += f'''
            <div style="margin-top:16px;padding:12px;background:#e6f0e6;border-radius:6px;border-left:3px solid #4a8c5c;">
              <span style="font-size:14px;color:#3a3530;">{answer}</span>
            </div>'''

        html += '</div>'
        return html



if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", server_port=7861)
