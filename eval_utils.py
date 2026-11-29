
import json
import pandas as pd


def load_questions(file_path):
    with open(file_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, list):
        return data
    return data.get("possible_examples", [])


def normalize(val):
    """归一化值：整数化浮点数，统一字符串/数字类型，去空白"""
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return None
    if isinstance(val, float) and val == int(val):
        return int(val)
    if isinstance(val, str):
        s = val.strip()
        try:
            n = float(s)
            return int(n) if n == int(n) else n
        except ValueError:
            return s
    return val


def to_normalized_tuples(df):
    """将 DataFrame 每行归一化后转为 tuple"""
    tuples = []
    for _, row in df.sort_values(by=list(df.columns)).iterrows():
        tuples.append(tuple(normalize(v) for v in row))
    return tuples


def to_value_set(df):
    """将 DataFrame 所有值拍平成归一化集合"""
    vals = set()
    for _, row in df.iterrows():
        for v in row:
            nv = normalize(v)
            if nv is not None:
                vals.add(nv)
    return vals


def results_equal(df_gold, df_gen):
    """
    三级回退比较：精确元组 → 值集包含 → 按行值包含
    """
    if len(df_gold) == 0 and len(df_gen) == 0:
        return True
    if len(df_gold) == 0 or len(df_gen) == 0:
        return False

    gold_tuples = to_normalized_tuples(df_gold)
    gen_tuples = to_normalized_tuples(df_gen)

    # 第一级：精确元组匹配
    if set(gold_tuples) == set(gen_tuples):
        return True

    # 第二级：值集包含（gold 所有值是否都在 gen 中）
    gold_vals = to_value_set(df_gold)
    gen_vals = to_value_set(df_gen)
    if gold_vals.issubset(gen_vals):
        return True

    # 第三级：按行值包含（gold 每行的值都能在 agent 的某行中找到）
    gen_val_per_row = [set(t) for t in gen_tuples]
    for gold_tup in gold_tuples:
        gold_row_vals = set(v for v in gold_tup if v is not None)
        if not any(gold_row_vals.issubset(gen_row_vals) for gen_row_vals in gen_val_per_row):
            return False
    return True
