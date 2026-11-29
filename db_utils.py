import sqlite3
import pandas as pd

def get_connection(db_path):
    """获取数据库连接，并启用结果字典访问"""
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    return conn

def execute_sql(conn, sql):
    """
    安全执行 SELECT 语句
    返回 (成功标志, 结果DataFrame 或 错误信息字符串)
    """
    # 只允许 SELECT 开头，防止修改数据
    if not sql.strip().upper().startswith("SELECT"):
        return False, "安全限制：仅允许执行 SELECT 语句"
    try:
        df = pd.read_sql_query(sql, conn)
        return True, df
    except Exception as e:
        return False, str(e)

def validate_syntax(conn, sql):
    """
    使用 SQLite 的 EXPLAIN 进行真实语法检查（不实际执行）
    返回 (通过标志, 说明信息)
    """
    # 仅允许 SELECT 语句，安全第一
    if not sql.strip().upper().startswith("SELECT"):
        return False, "只允许执行 SELECT 查询语句"
    try:
        # SQLite 的 EXPLAIN 会检查语法但不会修改数据
        conn.execute(f"EXPLAIN {sql}")
        return True, "语法检查通过"
    except Exception as e:
        return False, f"语法错误: {str(e)}"