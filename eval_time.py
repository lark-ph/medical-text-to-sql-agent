"""时间推理加分评估：_not_empty 文件 — 按时间标签分类评估"""
import random
import time
import pandas as pd
from collections import defaultdict
from config import DB_MAP, TEST_MIMIC_NOT_EMPTY, TEST_EICU_NOT_EMPTY, OUTPUT_DIR
from db_utils import get_connection, execute_sql
from agent import run_agent
from eval_utils import results_equal, load_questions
from time_reasoning import extract_time_tags

PROMPT_TYPES = ["A", "B", "C", "D"]
SAMPLE_SIZE = 30
SEED = 42


def evaluate_time_reasoning(questions, db_id, db_path):
    """评估有时间标签的问题，按标签类型分组统计"""
    # 按时间标签分组
    by_tag = defaultdict(list)
    for q in questions:
        tags = extract_time_tags(q)
        for tag in tags:
            by_tag[tag].append(q)

    print(f"  Time tag types: {len(by_tag)}")
    for tag, qs in sorted(by_tag.items(), key=lambda x: -len(x[1])):
        print(f"    {tag}: {len(qs)} questions")

    # 随机采样
    if len(questions) > SAMPLE_SIZE:
        random.seed(SEED)
        sampled = random.sample(questions, SAMPLE_SIZE)
    else:
        sampled = questions
    print(f"\n  Evaluating {len(sampled)} sampled questions")

    conn = get_connection(db_path)
    results = []

    for i, q in enumerate(sampled):
        question = q["question"]
        gold_sql = q["query"]
        qid = q.get("id", f"q{i}")
        time_tags = extract_time_tags(q)

        gold_ok, gold_result = execute_sql(conn, gold_sql)
        if not gold_ok:
            print(f"  WARN: Gold SQL failed for {qid[:8]}...")
            continue

        for ptype in PROMPT_TYPES:
            print(f"  [{i+1}/{len(sampled)}] {qid[:8]}... Tags: {time_tags} Prompt {ptype}")
            try:
                state, _ = run_agent(
                    question, db_path, prompt_type=ptype,
                    enable_reflection=True, db_id=db_id, time_tags=time_tags
                )
            except Exception as e:
                print(f"    -> ERROR: {e}")
                results.append({
                    "question_id": qid, "db_id": db_id, "prompt_type": ptype,
                    "correct": False, "time_tags": ",".join(time_tags),
                })
                continue

            correct = False
            if state.success and state.result is not None and len(state.result) > 0:
                try:
                    correct = results_equal(gold_result, state.result)
                except Exception:
                    correct = False

            results.append({
                "question_id": qid, "db_id": db_id, "prompt_type": ptype,
                "correct": correct, "time_tags": ",".join(time_tags),
                "generated_sql": state.sql,
            })
            print(f"    -> {'OK' if correct else 'FAIL'}")
            time.sleep(0.1)

    conn.close()
    return pd.DataFrame(results)


def main():
    print("=" * 60)
    print("时间推理加分评估（_not_empty 文件）")
    print("=" * 60)

    all_results = []

    for db_id, test_file in [("mimic_iii", TEST_MIMIC_NOT_EMPTY), ("eicu", TEST_EICU_NOT_EMPTY)]:
        print(f"\n{'='*40}")
        print(f"Database: {db_id}")
        print(f"{'='*40}")
        questions = load_questions(test_file)
        print(f"Total questions: {len(questions)}")
        db_path = DB_MAP[db_id]

        df = evaluate_time_reasoning(questions, db_id, db_path)
        if len(df) > 0:
            all_results.append(df)

            # 按 prompt 汇总
            print(f"\n  === Overall by Prompt ===")
            for ptype in PROMPT_TYPES:
                sub = df[df["prompt_type"] == ptype]
                if len(sub) > 0:
                    acc = sub["correct"].sum() / len(sub) * 100
                    print(f"  Prompt {ptype}: {int(sub['correct'].sum())}/{len(sub)} = {acc:.1f}%")

            # 按时间标签汇总
            print(f"\n  === By Time Tag (Prompt D) ===")
            sub_d = df[df["prompt_type"] == "D"]
            if len(sub_d) > 0:
                tag_stats = sub_d.groupby("time_tags")["correct"].agg(["count", "sum", "mean"])
                for tag, row in tag_stats.sort_values("count", ascending=False).iterrows():
                    if tag:
                        print(f"  {tag}: {int(row['sum'])}/{int(row['count'])} = {row['mean']*100:.1f}%")

    # Save
    if all_results:
        full = pd.concat(all_results, ignore_index=True)
        csv_path = f"{OUTPUT_DIR}/time_reasoning_evaluation.csv"
        full.to_csv(csv_path, index=False, encoding="utf-8-sig")
        print(f"\nResults saved to {csv_path}")


if __name__ == "__main__":
    main()
