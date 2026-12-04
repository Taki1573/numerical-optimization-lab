"""课程实验 CSV：一行对应一次运行；数值、布尔值与结构化字段用 JSON 表示。"""

import csv
import json
from pathlib import Path

from constrained_model import bound_slacks, equality, inequalities, max_violation


_CONFIG = Path(__file__).resolve().parent / "configs" / "experiments.json"
_CONSTRAINT_FIELDS = ("inequality_slacks", "equality_residual", "bound_slacks", "max_violation")
_TEXT_FIELDS = {"case_id", "function", "start_id", "method", "gradient_mode", "step_mode", "stop_reason"}


def fieldnames():
    """按共享配置顺序返回基础列，再附加四列约束诊断。"""
    base = json.loads(_CONFIG.read_text(encoding="utf-8"))["result_fields"]
    return tuple(base) + _CONSTRAINT_FIELDS


def constraint_fields(x_final):
    """从式 (1.3) 的终点计算三条不等式、等式、四条边界及最大违反量。"""
    point = tuple(x_final)
    return {
        "inequality_slacks": list(inequalities(point)),
        "equality_residual": equality(point),
        "bound_slacks": list(bound_slacks(point)),
        "max_violation": max_violation(point),
    }


def append_record(path, row):
    """追加一条实验记录到 CSV；未测值传 None 或省略对应键。

    约定：case_id 与 method 非空；SLSQP 的 stationary_postcheck 留空；
    NumPy 标量/数组调用方先转为 Python 基本类型。
    """
    fields = fieldnames()
    extra = set(row).difference(fields)
    if extra:
        raise ValueError(f"未定义的列：{sorted(extra)}")
    encoded = [
        value if (value is None or field in _TEXT_FIELDS)
        else json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        for field in fields
        for value in (row.get(field),)
    ]

    path = Path(path)
    need_header = not path.exists() or path.stat().st_size == 0
    with path.open("a", encoding="utf-8", newline="") as output:
        writer = csv.writer(output)
        if need_header:
            writer.writerow(fields)
        writer.writerow(encoded)


def read_records(path):
    """读取共用实验 CSV，返回逐行的 dict 列表；空单元格读为 None。"""
    fields = fieldnames()
    with Path(path).open(encoding="utf-8-sig", newline="") as source:
        reader = csv.reader(source)
        header = tuple(next(reader, []))
        records = []
        for values in reader:
            record = dict.fromkeys(fields)
            for key, cell in zip(header, values):
                if cell:
                    record[key] = cell if key in _TEXT_FIELDS else json.loads(cell)
            records.append(record)
        return records
