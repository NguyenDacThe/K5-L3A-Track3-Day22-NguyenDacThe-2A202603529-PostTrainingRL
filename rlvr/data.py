"""Split tasks and calibrate offline group sampling."""

import json
import re
from collections import defaultdict
from itertools import islice, zip_longest
from statistics import mean

from .prompting import prompt_hash


_EXPR_TOKEN = re.compile(r"[0-9]+|[()+*-]|\S")
_SPLIT_PRIORITY = {"heldout": 0, "dev": 1, "train_pool": 2}


def expr_fingerprint(expr: str) -> str:
    """Trả biểu thức chuẩn hóa dưới dạng chuỗi, xem slide 88.

    Nhận chuỗi gồm literal số nguyên thập phân ASCII, dấu âm liền trước
    literal, phép nhị phân +, - và *, ngoặc tròn và khoảng trắng. Áp thứ tự
    ưu tiên thông thường, kết hợp trái (left-associative). Chuẩn hóa literal qua giá trị nguyên.
    Bao mỗi nút nhị phân bằng ngoặc, bỏ khoảng trắng, sắp từ điển hai chuỗi
    con đã chuẩn hóa với + và *, giữ thứ tự với -. Giữ nguyên cấu trúc cây
    và không rút gọn giá trị. Chuỗi sai cú pháp hoặc toán tử ngoài miền
    gây ValueError, đối số không phải str gây TypeError.
    Ví dụ 3*(4+7) và (7+4)*3 đều cho ((4+7)*3).
    """
    if not isinstance(expr, str):
        raise TypeError("Expression must be a string")
    tokens = iter(_EXPR_TOKEN.finditer(expr))
    current = next(tokens, None)

    def parse_literal_or_group():
        nonlocal current
        if current is not None and current[0] == "(":
            current = next(tokens, None)
            value = parse_binary(0)
            if current is None or current[0] != ")":
                raise ValueError("Expected closing parenthesis")
            current = next(tokens, None)
            return value

        negative = current is not None and current[0] == "-"
        if negative:
            sign_end = current.end()
            current = next(tokens, None)
            if current is None or current.start() != sign_end:
                raise ValueError("Expected digits immediately after unary minus")
        if current is None or not (current[0].isascii() and current[0].isdigit()):
            raise ValueError("Expected a decimal integer or parenthesized expression")
        digits = current[0].lstrip("0") or "0"
        current = next(tokens, None)
        return f"-{digits}" if negative and digits != "0" else digits

    def parse_binary(precedence):
        nonlocal current
        left = parse_literal_or_group() if precedence == 1 else parse_binary(1)
        operators = ("*",) if precedence == 1 else ("+", "-")
        while current is not None and current[0] in operators:
            operator = current[0]
            current = next(tokens, None)
            right = parse_literal_or_group() if precedence == 1 else parse_binary(1)
            if operator != "-" and right < left:
                left, right = right, left
            left = f"({left}{operator}{right})"
        return left

    try:
        fingerprint = parse_binary(0)
    except RecursionError as error:
        raise ValueError("Expression nesting is too deep") from error
    if current is not None:
        raise ValueError("Unexpected expression token")
    return fingerprint


def build_splits(rows: list[dict], heldout_families: tuple[str, ...]) -> dict[str, list[dict]]:
    """Chia bài theo họ và loại trùng, xem slide 88 và 95.

    Mỗi dict có id và family là str khác rỗng, expr là chuỗi biểu thức,
    prompt là danh sách message và split thuộc train_pool, dev, heldout.
    Trả ba khóa theo thứ tự train_pool, dev, heldout, kể cả split rỗng.
    Họ trong heldout_families luôn vào heldout. Họ khác phải có split
    train_pool hoặc dev. Dữ liệu sai cấu trúc hoặc split sai gây ValueError.
    Duyệt theo id tăng dần. Nếu trùng id, prompt SHA-256 hoặc fingerprint
    với bài đã giữ ở bất kỳ split nào, bỏ bài sau. Với cùng id, ưu tiên
    heldout rồi dev rồi train_pool, sau đó sắp tăng theo JSON chuẩn của cả
    dòng (ensure_ascii=False, sort_keys=True). Bài trả về giữ nguyên các
    trường, gồm cả trường split đầu vào. Không sửa rows.
    Ví dụ hai dòng train có expr 3*4 và 4*3, id a1 và a2, giữ a1.
    """
    if not isinstance(rows, list) or not isinstance(heldout_families, (tuple, list)) or any(
        not isinstance(family, str) or not family for family in heldout_families
    ):
        raise ValueError("Invalid task rows or held-out families")

    prepared = []
    for row in rows:
        if not isinstance(row, dict) or any(
            not isinstance(row.get(field), str) or not row[field]
            for field in ("id", "family", "expr", "split")
        ):
            raise ValueError("Expected task id, family, expression, and split")
        prompt = row.get("prompt")
        if not isinstance(prompt, list) or any(
            not isinstance(message, dict)
            or not isinstance(message.get("role"), str)
            or not isinstance(message.get("content"), str)
            for message in prompt
        ):
            raise ValueError("Expected a list of chat messages")
        split = row["split"]
        if split not in _SPLIT_PRIORITY:
            raise ValueError(f"Invalid task split: {split}")
        if row["family"] in heldout_families:
            split = "heldout"
        elif split == "heldout":
            raise ValueError("Held-out task belongs to a train/dev family")
        try:
            canonical_row = json.dumps(row, ensure_ascii=False, sort_keys=True, allow_nan=False)
            digest = prompt_hash(prompt)
        except (TypeError, ValueError) as error:
            raise ValueError("Task must be JSON-serializable") from error
        sort_key = (row["id"], _SPLIT_PRIORITY[split], canonical_row)
        prepared.append((sort_key, split, digest, expr_fingerprint(row["expr"]), row))

    splits = {name: [] for name in ("train_pool", "dev", "heldout")}
    seen_ids, seen_prompts, seen_expressions = set(), set(), set()
    for (task_id, _, _), split, digest, fingerprint, row in sorted(prepared, key=lambda item: item[0]):
        if task_id in seen_ids or digest in seen_prompts or fingerprint in seen_expressions:
            continue
        splits[split].append(row)
        seen_ids.add(task_id)
        seen_prompts.add(digest)
        seen_expressions.add(fingerprint)
    return splits


def zero_std_prob(p: float, G: int) -> float:
    """Trả xác suất cả nhóm là zero-std (mọi completion cùng reward), xem slide 57 và 62.

    p là số hữu hạn trong [0, 1], G là int ít nhất 1. Từ chối bool hoặc
    dữ liệu ngoài miền bằng ValueError. Giả định G lượt Bernoulli độc lập
    có cùng p. Trả float là xác suất toàn đúng cộng xác suất toàn sai.
    p bằng 0 hoặc 1, hoặc G bằng 1, cho 1.0. Với p=0.5 và G=8, trả 0.0078125.
    """
    if type(p) not in (int, float) or not 0 <= p <= 1 or type(G) is not int or G < 1:
        raise ValueError("Expected a probability in [0, 1] and a positive group size")
    return float(p**G + (1 - p)**G)


def _passrates_by_id(passrates):
    if not isinstance(passrates, list):
        raise ValueError("Expected a list of pass-rate rows")
    by_id = {}
    for row in passrates:
        if (
            not isinstance(row, dict)
            or not isinstance(row.get("id"), str) or not row["id"]
            or not isinstance(row.get("family"), str) or not row["family"]
            or type(row.get("c")) is not int or not 0 <= row["c"] <= 8
            or type(row.get("n", 8)) is not int or row.get("n", 8) != 8
        ):
            raise ValueError("Invalid pass-rate row")
        if row["id"] in by_id:
            raise ValueError(f"Duplicate calibration ID: {row['id']}")
        by_id[row["id"]] = row
    return by_id


def select_training_ids(passrates: list[dict], n: int = 240, lo: int = 1, hi: int = 7,
                        per_family: bool = True) -> list[str]:
    """Chọn danh sách ID train DAPO, xem slide 62 và 95.

    Mỗi dòng có id duy nhất và family khác rỗng (str), c là int từ 0
    đến 8; trường "n" của dòng, nếu có, phải bằng 8. Tham số n (số ID cần
    lấy) là int không âm,
    lo và hi là int thỏa 0 ≤ lo ≤ hi ≤ 8, per_family là bool. Giá trị
    bool không hợp lệ ở các trường số nguyên. Dữ liệu sai, ID trùng hoặc
    số dòng đủ điều kiện nhỏ hơn n gây ValueError. n=0 trả danh sách rỗng.
    Giữ lo ≤ c ≤ hi, xếp tăng theo (abs(c-4), id). Nếu per_family=True,
    duyệt luân phiên (round-robin) các họ theo tên tăng dần, lấy một ID đứng đầu mỗi họ
    trong mỗi vòng, bỏ qua họ đã hết. Giữ thứ tự lấy trong kết quả.
    Ví dụ họ a có a1 c=5 và a2 c=4, họ b có b1 c=1 và b2 c=4.
    Với n=4 và cân bằng theo họ, trả [a2, b2, a1, b1].
    """
    if (any(type(value) is not int for value in (n, lo, hi)) or n < 0
            or not 0 <= lo <= hi <= 8 or type(per_family) is not bool):
        raise ValueError("Invalid training selection parameters")
    eligible = sorted(
        (row for row in _passrates_by_id(passrates).values() if lo <= row["c"] <= hi),
        key=lambda row: (abs(row["c"] - 4), row["id"]),
    )
    if len(eligible) < n:
        raise ValueError(f"Requested {n} training IDs, only {len(eligible)} are eligible")
    if not per_family:
        return [row["id"] for row in eligible[:n]]

    by_family = defaultdict(list)
    for row in eligible:
        by_family[row["family"]].append(row["id"])
    rounds = zip_longest(*(by_family[family] for family in sorted(by_family)))
    round_robin = (task_id for round_ids in rounds for task_id in round_ids if task_id is not None)
    return list(islice(round_robin, n))


def predict_zero_std(passrates: list[dict], ids: list[str], G: int = 8) -> float:
    """Trả trung bình dự đoán zero-std theo ID, xem slide 57.

    Dùng id, family, c và n tùy chọn như select_training_ids, G như
    zero_std_prob. Chuyển c thành p=c/8 và gán cùng trọng số cho mỗi ID
    được yêu cầu. ID thiếu, ID lặp trong bất kỳ đầu vào nào hoặc dữ liệu
    ngoài miền gây ValueError. Danh sách ID rỗng trả 0.0.
    Ví dụ một ID có c=4 với G=8 cho 0.0078125.
    """
    by_id = _passrates_by_id(passrates)
    if type(G) is not int or G < 1:
        raise ValueError("Expected a positive group size")
    if not isinstance(ids, list) or any(
        not isinstance(task_id, str) or task_id not in by_id for task_id in ids
    ) or len(set(ids)) != len(ids):
        raise ValueError("Expected unique IDs from the pass-rate rows")
    return mean(zero_std_prob(by_id[task_id]["c"] / 8, G) for task_id in ids) if ids else 0.0
