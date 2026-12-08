"""Pass-at-k and paired, family-stratified intervals."""

from collections import defaultdict
from collections.abc import Sequence
from math import ceil, comb, fsum
from random import Random
from statistics import mean

from .objectives import _finite_number


def pass_at_k(n: int, c: int, k: int) -> float:
    """Trả ước lượng pass@k, xem slide 89–90.

    n, c, k là int, không nhận bool. Đòi 1 ≤ k ≤ n và 0 ≤ c ≤ n,
    ngoài miền gây ValueError. Lấy một trừ xác suất rút k mẫu sai
    không hoàn lại trong n mẫu có c đúng, xác suất đó bằng 0 khi n-c < k.
    Trả float. Ví dụ n=4, c=2, k=2 cho 5/6.
    """
    if any(type(value) is not int for value in (n, c, k)) or not (1 <= k <= n and 0 <= c <= n):
        raise ValueError("Expected 1 <= k <= n and 0 <= c <= n")
    total = comb(n, k)
    return (total - comb(n - c, k)) / total


def paired_bootstrap(a: dict[str, float], b: dict[str, float], families: dict[str, str],
                     iters: int = 2000, seed: int = 2209) -> tuple[float, float, float]:
    """Trả (mean(a-b), lo 95%, hi 95%), xem slide 90 và 93.

    Ba dict phải có cùng tập ID str khác rỗng và ít nhất một ID. a và b
    chứa số hữu hạn, families chứa tên họ str khác rỗng. iters là int
    dương, seed là int, không nhận bool cho tham số số. Đầu vào sai gây
    ValueError. Sắp họ rồi ID theo thứ tự từ điển. Trong mỗi vòng, từ
    cùng một random.Random(seed), mỗi họ m ID lấy m lần với hoàn lại
    bằng randrange(m), dùng cùng ID cho a và b. Tính trung bình delta
    trên toàn bộ ID đã lấy, nên họ góp theo số ID của nó. Điểm ước lượng
    dùng toàn bộ cặp gốc, không lấy trung bình các vòng.
    Sắp các trung bình vòng, dùng chỉ số zero-based ceil(p*iters)-1 với
    p=0.025 và 0.975, không nội suy hay làm tròn giá trị trả về. Với
    2000 vòng, chỉ số là 49 và 1949. Nếu mọi delta là 0.25, cả ba số
    trả về đều bằng 0.25, kể cả họ một phần tử.
    """
    if (not all(isinstance(value, dict) for value in (a, b, families))
            or not a or a.keys() != b.keys() or a.keys() != families.keys()
            or type(iters) is not int or iters <= 0 or type(seed) is not int):
        raise ValueError("Expected matching nonempty ID maps, positive iterations, and integer seed")
    if any(
        not isinstance(task_id, str) or not task_id
        or not isinstance(families[task_id], str) or not families[task_id]
        or not _finite_number(a[task_id]) or not _finite_number(b[task_id])
        for task_id in a
    ):
        raise ValueError("Expected nonempty task and family names and finite scores")

    by_family = defaultdict(list)
    for task_id in sorted(a):
        by_family[families[task_id]].append(a[task_id] - b[task_id])
    strata = [(by_family[family], len(by_family[family])) for family in sorted(by_family)]
    rng = Random(seed)
    replicates = sorted(
        fsum(deltas[rng.randrange(size)] for deltas, size in strata for _ in range(size)) / len(a)
        for _ in range(iters)
    )
    estimate = fsum(delta for deltas, _ in strata for delta in deltas) / len(a)
    return estimate, replicates[ceil(0.025 * iters) - 1], replicates[ceil(0.975 * iters) - 1]


def _task_metrics(tasks, k_list):
    sampled_counts = []
    greedy = []
    rows = []
    for task_rows in tasks:
        ordinary = [row for row in task_rows if not row["greedy"]]
        greedy_rows = [row for row in task_rows if row["greedy"]]
        if not ordinary or len(greedy_rows) != 1 or any(k > len(ordinary) for k in k_list):
            raise ValueError("Each task needs one greedy row and enough sampled completions")
        sampled_counts.append((len(ordinary), sum(row["correct"] for row in ordinary)))
        greedy.append(greedy_rows[0]["correct"])
        rows.extend(task_rows)

    result = {
        f"pass_at_{k}": mean(pass_at_k(n, c, k) for n, c in sampled_counts)
        for k in k_list
    }
    result["greedy_accuracy"] = sum(greedy) / len(greedy)
    for name, key in (("format_rate", "formatted"), ("truncation_rate", "truncated"), ("mean_length", "length")):
        result[name] = sum(row[key] for row in rows) / len(rows)
    return result


def summarize(rows: list[dict], k_list=(1, 4)) -> dict:
    """Gộp completion đã chấm theo checkpoint và họ, xem slide 87–91.

    Mỗi dòng có checkpoint, family, id là str khác rỗng, sample_idx
    int không âm, greedy/formatted/truncated là bool, correct là int 0
    hoặc 1, length là int không âm. Mỗi cặp checkpoint và id có một họ,
    ít nhất một mẫu thường và đúng một greedy. Không trùng sample_idx
    trong cặp. k_list là dãy int dương duy nhất, k ≤ số mẫu thường của
    mọi cặp. Schema hoặc miền sai gây ValueError. Rows rỗng trả {}.
    Trả dict checkpoint theo thứ tự tên. Mỗi checkpoint có pass_at_<k>
    (trung bình đều pass@k của từng id trên mẫu thường), greedy_accuracy
    (trung bình correct trên greedy), format_rate, truncation_rate và
    mean_length (trung bình đều trên mọi dòng gồm greedy), và by_family.
    by_family sắp theo tên họ và dùng các khóa số tương tự trên mỗi họ.
    Không làm tròn. Ví dụ bốn mẫu thường, hai correct, một greedy đúng
    có pass_at_1=0.5, pass_at_4=1.0 và greedy_accuracy=1.0.
    """
    if (not isinstance(rows, list) or not isinstance(k_list, Sequence)
            or isinstance(k_list, (str, bytes, bytearray))
            or any(type(k) is not int or k < 1 for k in k_list) or len(set(k_list)) != len(k_list)):
        raise ValueError("Expected scored rows and unique positive k values")

    checkpoints = defaultdict(lambda: defaultdict(dict))
    for row in rows:
        if (
            not isinstance(row, dict)
            or any(not isinstance(row.get(key), str) or not row[key] for key in ("checkpoint", "family", "id"))
            or any(type(row.get(key)) is not bool for key in ("greedy", "formatted", "truncated"))
            or any(type(row.get(key)) is not int or row[key] < 0 for key in ("sample_idx", "length", "correct"))
            or row["correct"] > 1
        ):
            raise ValueError("Invalid scored completion")
        samples = checkpoints[row["checkpoint"]][row["id"]]
        if row["sample_idx"] in samples:
            raise ValueError("Duplicate sample index for a checkpoint and task")
        samples[row["sample_idx"]] = row

    summaries = {}
    for checkpoint in sorted(checkpoints):
        tasks = []
        by_family = defaultdict(list)
        for samples in checkpoints[checkpoint].values():
            task_rows = list(samples.values())
            family = task_rows[0]["family"]
            if any(row["family"] != family for row in task_rows):
                raise ValueError("Conflicting families for a checkpoint and task")
            tasks.append(task_rows)
            by_family[family].append(task_rows)
        result = _task_metrics(tasks, k_list)
        result["by_family"] = {family: _task_metrics(by_family[family], k_list) for family in sorted(by_family)}
        summaries[checkpoint] = result
    return summaries
