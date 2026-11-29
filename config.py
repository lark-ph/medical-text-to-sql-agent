# config.py
import os

LLM_API_KEY = os.environ.get("DEEPSEEK_API_KEY", "").strip()
if not LLM_API_KEY:
    raise RuntimeError(
        "DEEPSEEK_API_KEY is not set. Copy .env.example or configure the "
        "environment variable before starting the application."
    )
LLM_BASE_URL = "https://api.deepseek.com/v1"
LLM_MODEL = "deepseek-v4-pro"

# 数据库路径
DB_MIMIC = "EHRSQL/mimic_iii.sqlite"
DB_EICU = "EHRSQL/eicu.sqlite"

# 测试集路径
TEST_MIMIC_EMPTY = "EHRSQL/测试集/mimic_iii_test_empty.json"        # 基础要求（无时间推理）
TEST_MIMIC_NOT_EMPTY = "EHRSQL/测试集/mimic_iii_test_not_empty.json"  # 时间推理加分
TEST_EICU_EMPTY = "EHRSQL/测试集/eicu_test_empty.json"
TEST_EICU_NOT_EMPTY = "EHRSQL/测试集/eicu_test_not_empty.json"

# 增强 Schema 文件
SCHEMA_MIMIC = "enhanced_schema.txt"
SCHEMA_EICU = "enhanced_schema_eicu.txt"

OUTPUT_DIR = "outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# DB id → 路径映射
DB_MAP = {"mimic_iii": DB_MIMIC, "eicu": DB_EICU}
