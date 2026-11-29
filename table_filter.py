
import json
import re
from llm_client import call_llm
from prompts import _load_schema


def filter_tables(question, db_id="mimic_iii"):
    """调用 LLM 判断问题涉及哪些表，返回 [{"name": ..., "columns": [...]}]"""
    db_desc = "MIMIC-III" if db_id == "mimic_iii" else "eICU"
    filter_prompt = [
        {"role": "system", "content": f"你是一个{db_desc}数据库专家。根据问题判断需要用到哪些表。"},
        {"role": "user", "content": f"问题：{question}\n\n请用JSON格式列出需要使用的表名和列名，"
         f"格式：{{\"tables\": [{{\"name\": \"表名\", \"columns\": [\"列1\", \"列2\"]}}]}}"}
    ]
    response = call_llm(filter_prompt)
    tables = []
    try:
        json_match = re.search(r'\{[\s\S]*\}', response)
        if json_match:
            data = json.loads(json_match.group())
            tables = data.get("tables", [])
    except (json.JSONDecodeError, AttributeError):
        print(f"WARN: Failed to parse table filter JSON from LLM response: {response[:100]}...")
    return tables


def build_filtered_schema(tables, db_id="mimic_iii", prompt_type="B"):
    """根据筛选出的表名构建精简schema文本"""
    if not tables:
        return None

    if prompt_type == "A":
        lines = ["数据库包含以下相关表（只列出表名和列名）："]
        for t in tables:
            name = t.get("name", "").upper()
            cols = [c.upper() for c in t.get("columns", [])]
            if name and cols:
                lines.append(f"{name}({', '.join(cols)})")
        return "\n".join(lines)
    else:
        full_schema = _load_schema(db_id)
        selected = []
        for t in tables:
            name = t.get("name", "").upper()
            if not name:
                continue
            pattern = rf'表名: {re.escape(name)}\n'
            start = full_schema.find(pattern)
            if start >= 0:
                next_start = full_schema.find("\n========================================", start + len(pattern))
                if next_start < 0:
                    next_start = len(full_schema)
                block_start = full_schema.rfind("========================================", 0, start)
                if block_start < 0:
                    block_start = start
                selected.append(full_schema[block_start:next_start].strip())
        if selected:
            return "数据库包含以下相关表。\n\n" + "\n\n".join(selected)
        return None
