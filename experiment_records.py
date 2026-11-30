"""课程实验 CSV：一行对应一次运行；数值、布尔值与结构化字段用 JSON 表示。"""

import csv
import json
from pathlib import Path

from constrained_model import bound_slacks, equality, inequalities, max_violation


_CONFIG = Path(__file__).resolve().parent / "configs" / "experiments.json"
_CONSTRAINT_FIELDS = ("inequality_slacks", "equality_residual", "bound_slacks", "max_violation")
_TEXT_FIELDS = {"case_id", "function", "start_id", "method", "gradient_mode", "step_mode", "stop_reason"}
_BOOLEAN_FIELDS = {"native_success", "stationary_postcheck"}


def fieldnames():
    """按 A 的配置顺序返回基础列，再附加四列约束诊断。"""
    base = json.loads(_CONFIG.read_text(encoding="utf-8"))["result_fields"]
    fields = tuple(base) + _CONSTRAINT_FIELDS
    if len(set(fields)) != len(fields):
        raise ValueError("实验记录列名重复，请核对 result_fields")
    return fields


def constraint_fields(x_final):
    """从式 (1.3) 的一个实际点计算三条不等式、等式、四条边界及最大违反量。"""
    point = tuple(x_final)
    return {
        "inequality_slacks": list(inequalities(point)),
        "equality_residual": equality(point),
        "bound_slacks": list(bound_slacks(point)),
        "max_violation": max_violation(point),
    }


def _check_record(row):
    for key in ("case_id", "method"):
        if not isinstance(row.get(key), str) or not row[key].strip():
            raise ValueError(f"{key} 必须标明")
    for key in _BOOLEAN_FIELDS:
        if row.get(key) is not None and not isinstance(row[key], bool):
            raise ValueError(f"{key} 仅可填写 true、false 或留空")
    if row["method"].strip().upper() == "SLSQP" and row.get("stationary_postcheck") is not None:
        raise ValueError("SLSQP 的 stationary_postcheck 须留空；此项是无约束梯度复核")


def append_record(path, row):
    """追加一个 dict 到新文件或完整模板；未测值传 None 或省略对应键。

    NumPy 数组用 .tolist()，NumPy 标量用 .item() 或 float/int/bool 转为
    Python 值。parameters 使用 dict。非有限结果可将指标留空，在 stop_reason
    中记录异常并保留已测调用次数。x_final 有效时可并入 constraint_fields(x_final)。
    """
    fields = fieldnames()
    extra = set(row).difference(fields)
    if extra:
        raise ValueError(f"未定义的列：{sorted(extra)}")
    _check_record(row)
    encoded = []
    for field in fields:
        value = row.get(field)
        if value is None or field in _TEXT_FIELDS:
            encoded.append(value)
        else:
            encoded.append(json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":")))

    path = Path(path)
    with path.open("a+", encoding="utf-8", newline="") as output:
        output.seek(0)
        existing = next(csv.reader(output), None)
        if existing:
            existing[0] = existing[0].lstrip("\ufeff")
        if existing is not None and tuple(existing) != fields:
            raise ValueError("表头不匹配；请使用完整的实验记录模板")
        output.seek(0, 2)
        writer = csv.writer(output)
        if existing is None:
            writer.writerow(fields)
        else:
            # CSV 最后一行允许没有换行；追加前要确保本次记录另起一行。
            with path.open("rb") as raw:
                raw.seek(-1, 2)
                if raw.read(1) not in (b"\r", b"\n"):
                    output.write("\r\n")
        writer.writerow(encoded)


def read_records(path):
    """返回逐行的 dict 列表。空单元格读为 None；也可读仅含 A 原始列的 CSV。"""
    fields = fieldnames()
    base = fields[:-len(_CONSTRAINT_FIELDS)]
    with Path(path).open(encoding="utf-8-sig", newline="") as source:
        reader = csv.reader(source, strict=True)
        header = tuple(next(reader, []))
        if header not in (fields, base):
            raise ValueError("表头不匹配：列的名称和顺序须与配置一致")
        records = []
        for values in reader:
            if len(values) != len(header):
                raise ValueError(f"CSV 第 {reader.line_num} 行的列数不符")
            record = dict.fromkeys(fields)
            for key, cell in zip(header, values):
                if cell:
                    if key in _TEXT_FIELDS:
                        record[key] = cell
                    else:
                        # 兼容 csv.DictWriter 直接写入 Python 布尔值的大小写。
                        record[key] = json.loads(cell.lower() if key in _BOOLEAN_FIELDS else cell)
            _check_record(record)
            records.append(record)
        return records
