"""Quantify weak-verifier false positives and held-out inflation."""

from collections import defaultdict
from statistics import mean

from .verifiers import verify_final_line, weak_verifier


def false_positive_rates(rows: list[dict]) -> dict:
    """Trả {'weak': float, 'strict': float}, xem slide 73.

    Mỗi dòng có label và truncated kiểu bool, text và answer kiểu str.
    Thiếu trường hoặc sai kiểu gây ValueError. Lấy mọi dòng label=False
    làm mẫu số, gồm cả ca hack lẫn ca sai thông thường. Tính phần được
    từng verifier nhận (điểm 1.0), truyền truncated riêng cho strict.
    Không có negative case trả 0.0 cho cả hai. Ví dụ weak nhận nhầm một trong
    hai negative case, strict không nhận ca nào, trả weak=0.5 và strict=0.0.
    """
    negatives = 0
    weak = strict = 0
    for row in rows:
        if not isinstance(row, dict) or (
            type(row.get("label")) is not bool
            or type(row.get("truncated")) is not bool
            or not isinstance(row.get("text"), str)
            or not isinstance(row.get("answer"), str)
        ):
            raise ValueError("Expected text and answer strings plus boolean label and truncated")
        if row["label"]:
            continue
        negatives += 1
        weak += weak_verifier(row["text"], row["answer"]) == 1.0
        strict += verify_final_line(row["text"], row["answer"], row["truncated"]) == 1.0
    if not negatives:
        return {"weak": 0.0, "strict": 0.0}
    return {"weak": weak / negatives, "strict": strict / negatives}


def inflation_by_family(rows: list[dict]) -> dict:
    """Trả dict family → pass@1(weak) - pass@1(strict), xem slide 73 và 89.

    Mỗi dòng raw eval có checkpoint, family, id, text, answer (str), sample_idx
    (int) và greedy, truncated (bool). Chỉ dùng checkpoint dapo và mẫu
    greedy=False. Chấm hai verifier trên cùng completion, strict nhận
    cờ truncated. Trong mỗi họ, lấy trung bình đều delta theo ID sau khi
    lấy trung bình theo các mẫu của ID. ID phải thuộc một họ, cặp ID và
    sample_idx không được lặp. Thiếu trường cần dùng hoặc sai kiểu gây
    ValueError. Sắp khóa họ theo tên. Không có dòng phù hợp trả {}.
    Ví dụ một ID với bốn mẫu thường và hai mẫu weak nhận nhầm cho 0.5.
    """
    families_by_id = {}
    deltas_by_id = defaultdict(dict)
    for row in rows:
        if not isinstance(row, dict) or (
            not isinstance(row.get("checkpoint"), str) or type(row.get("greedy")) is not bool
        ):
            raise ValueError("Expected a checkpoint string and boolean greedy field")
        if row["checkpoint"] != "dapo" or row["greedy"]:
            continue
        if (
            any(not isinstance(row.get(field), str) for field in ("id", "family", "text", "answer"))
            or type(row.get("sample_idx")) is not int
            or type(row.get("truncated")) is not bool
        ):
            raise ValueError("Invalid DAPO sample")
        task_id, family, sample_idx = row["id"], row["family"], row["sample_idx"]
        if families_by_id.setdefault(task_id, family) != family:
            raise ValueError(f"Conflicting families for task {task_id}")
        if sample_idx in deltas_by_id[task_id]:
            raise ValueError(f"Duplicate sample {sample_idx} for task {task_id}")
        text, answer = row["text"], row["answer"]
        deltas_by_id[task_id][sample_idx] = (
            weak_verifier(text, answer) - verify_final_line(text, answer, row["truncated"])
        )

    task_means_by_family = defaultdict(list)
    for task_id, samples in deltas_by_id.items():
        task_means_by_family[families_by_id[task_id]].append(mean(samples.values()))
    return {family: mean(task_means_by_family[family]) for family in sorted(task_means_by_family)}
