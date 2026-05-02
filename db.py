import os
import oracledb  # pip: oracledb
from dotenv import load_dotenv

load_dotenv()

def get_connection():
    os.environ.setdefault("NLS_LANG", "KOREAN_KOREA.AL32UTF8")
    return oracledb.connect(
        user=os.environ["ORACLE_USER"],
        password=os.environ["ORACLE_PASSWORD"],
        dsn=os.environ["ORACLE_DSN"],
    )

def execute_query(sql: str) -> tuple[list[str], list[tuple]]:
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(sql)
            columns = [col[0] for col in cur.description]
            rows = cur.fetchall()
    return columns, rows

def get_schema_metadata() -> str:
    sql = """
        SELECT
            c.table_name,
            c.column_name,
            c.data_type,
            c.nullable,
            cc.comments
        FROM user_tab_columns c
        LEFT JOIN user_col_comments cc
            ON c.table_name = cc.table_name
            AND c.column_name = cc.column_name
        ORDER BY c.table_name, c.column_id
    """
    columns, rows = execute_query(sql)

    schema = {}
    for row in rows:
        table, col, dtype, nullable, comment = row
        if table not in schema:
            schema[table] = []
        entry = f"  - {col} ({dtype}{'  -- ' + comment if comment else ''})"
        schema[table].append(entry)

    lines = []
    for table, cols in schema.items():
        lines.append(f"[{table}]")
        lines.extend(cols)
        lines.append("")
    return "\n".join(lines)
