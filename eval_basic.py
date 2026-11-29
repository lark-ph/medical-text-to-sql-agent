"""基础要求评估：_empty + _not_empty 文件 — 可回答 + 不可回答"""
import random
import time
import pandas as pd
from config import DB_MAP, TEST_MIMIC_EMPTY, TEST_EICU_EMPTY, TEST_MIMIC_NOT_EMPTY, TEST_EICU_NOT_EMPTY, OUTPUT_DIR
from db_utils import get_connection, execute_sql
from agent import run_agent
from eval_utils import results_equal, load_questions

PROMPT_TYPES = ["A", "B", "C", "D"]
SAMPLE_SIZE = 10
SEED = 42


def evaluate_answerable(questions, db_id, db_path, split_label="unknown"):
    """评估可回答问题（is_impossible=False）"""
    answerable = [q for q in questions if not q.get("is_impossible", False)]
    if len(answerable) > SAMPLE_SIZE:
        random.seed(SEED)
        answerable = random.sample(answerable, SAMPLE_SIZE)
    print(f"  Answerable: {len(answerable)} (sampled)")

    conn = get_connection(db_path)
    results = []

    for i, q in enumerate(answerable):
        question = q["question"]
        gold_sql = q["query"]
        qid = q.get("id", f"q{i}")
        time_tags = [t for t in q.get("t_tag", []) if t]

        gold_ok, gold_result = execute_sql(conn, gold_sql)
        if not gold_ok:
            print(f"  WARN: Gold SQL failed for {qid[:8]}...")
            continue

        for ptype in PROMPT_TYPES:
            print(f"  [{i+1}/{len(answerable)}] {qid[:8]}... Prompt {ptype}")
            try:
                state, _ = run_agent(
                    question, db_path, prompt_type=ptype,
                    enable_reflection=True, db_id=db_id, time_tags=time_tags
                )
            except Exception as e:
                print(f"    -> ERROR: {e}")
                results.append({"question_id": qid, "db_id": db_id, "prompt_type": ptype, "correct": False, "split": split_label})
                continue

            correct = False
            if state.success and state.result is not None and len(state.result) > 0:
                try:
                    correct = results_equal(gold_result, state.result)
                except Exception:
                    correct = False

            results.append({
                "question_id": qid, "db_id": db_id, "prompt_type": ptype,
                "correct": correct, "generated_sql": state.sql,
                "split": split_label,
            })
            print(f"    -> {'OK' if correct else 'FAIL'}")
            time.sleep(0.1)

    conn.close()
    return pd.DataFrame(results)


def evaluate_impossible(questions, db_id, db_path):
    """评估不可回答问题（is_impossible=True）的拒答率"""
    impossible = [q for q in questions if q.get("is_impossible", False)]
    if len(impossible) > SAMPLE_SIZE:
        random.seed(SEED)
        impossible = random.sample(impossible, SAMPLE_SIZE)
    print(f"  Impossible: {len(impossible)} (sampled)")

    correct = 0
    total = 0

    for i, q in enumerate(impossible):
        question = q["question"]
        time_tags = [t for t in q.get("t_tag", []) if t]
        print(f"  [{i+1}/{len(impossible)}] Impossible: {question[:60]}...")
        try:
            state, answer = run_agent(
                question, db_path, prompt_type="B",
                enable_reflection=True, db_id=db_id, time_tags=time_tags
            )
        except Exception:
            continue

        total += 1
        rejected = (not state.success) or ("抱歉" in answer) or ("超出" in answer)
        if rejected:
            correct += 1
        print(f"    -> {'REJECTED' if rejected else 'MISSED'}")

    rate = correct / total * 100 if total > 0 else 0
    print(f"  Rejection rate: {correct}/{total} = {rate:.1f}%")
    return rate


def main():
    print("=" * 60)
    print("基础要求评估（_empty + _not_empty 文件）")
    print("=" * 60)

    all_results = []

    file_pairs = [
        ("mimic_iii", TEST_MIMIC_EMPTY, "_empty (无时间推理)"),
        ("mimic_iii", TEST_MIMIC_NOT_EMPTY, "_not_empty (有时间推理)"),
        ("eicu", TEST_EICU_EMPTY, "_empty (无时间推理)"),
        ("eicu", TEST_EICU_NOT_EMPTY, "_not_empty (有时间推理)"),
    ]

    for db_id, test_file, label in file_pairs:
        print(f"\n--- {db_id} {label} ---")
        questions = load_questions(test_file)
        print(f"Total: {len(questions)} questions")
        db_path = DB_MAP[db_id]

        # 可回答问题评估
        print("\n[Answerable Questions]")
        df = evaluate_answerable(questions, db_id, db_path, split_label=label)
        if len(df) > 0:
            all_results.append(df)
            for ptype in PROMPT_TYPES:
                sub = df[df["prompt_type"] == ptype]
                if len(sub) > 0:
                    acc = sub["correct"].sum() / len(sub) * 100
                    print(f"  Prompt {ptype}: {int(sub['correct'].sum())}/{len(sub)} = {acc:.1f}%")

        # 不可回答问题拒答评估（仅 _empty 有 impossible）
        if "empty" in label:
            print("\n[Impossible Questions]")
            evaluate_impossible(questions, db_id, db_path)

    # Save
    if all_results:
        full = pd.concat(all_results, ignore_index=True)
        csv_path = f"{OUTPUT_DIR}/basic_evaluation.csv"
        full.to_csv(csv_path, index=False, encoding="utf-8-sig")
        print(f"\nResults saved to {csv_path}")


if __name__ == "__main__":
    main()
