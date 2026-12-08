"""Pass-at-k and paired, family-stratified intervals."""

import math
import random


def _is_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _is_nonempty_str(value) -> bool:
    return isinstance(value, str) and bool(value.strip())


def pass_at_k(n: int, c: int, k: int) -> float:
    """Trả ước lượng pass@k, xem slide 89–90.

    n, c, k là int, không nhận bool. Đòi 1 ≤ k ≤ n và 0 ≤ c ≤ n,
    ngoài miền gây ValueError. Lấy một trừ xác suất rút k mẫu sai
    không hoàn lại trong n mẫu có c đúng, xác suất đó bằng 0 khi n-c < k.
    Trả float. Ví dụ n=4, c=2, k=2 cho 5/6.
    """
    if not (_is_int(n) and _is_int(c) and _is_int(k)):
        raise ValueError("n, c, k phải là int.")
    if not (1 <= k <= n and 0 <= c <= n):
        raise ValueError("Yêu cầu 1 <= k <= n và 0 <= c <= n.")
    if n - c < k:
        return 1.0
    return float(1.0 - math.comb(n - c, k) / math.comb(n, k))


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
    if not (isinstance(a, dict) and isinstance(b, dict) and isinstance(families, dict)):
        raise ValueError("a, b và families phải là dict.")
    if not _is_int(iters) or iters < 1:
        raise ValueError("iters phải là int dương.")
    if not _is_int(seed):
        raise ValueError("seed phải là int.")
    if not a:
        raise ValueError("Cần ít nhất một ID.")

    keys_a = set(a.keys())
    if keys_a != set(b.keys()) or keys_a != set(families.keys()):
        raise ValueError("a, b và families phải có cùng tập ID.")

    by_family: dict[str, list[str]] = {}
    deltas: dict[str, float] = {}
    for task_id in sorted(keys_a):
        if not _is_nonempty_str(task_id):
            raise ValueError("Mỗi ID phải là str khác rỗng.")
        val_a = a[task_id]
        val_b = b[task_id]
        fam = families[task_id]
        if not (_is_finite_number(val_a) and _is_finite_number(val_b)):
            raise ValueError("Giá trị trong a và b phải là số hữu hạn.")
        if not _is_nonempty_str(fam):
            raise ValueError("Tên họ phải là str khác rỗng.")
        deltas[task_id] = float(val_a) - float(val_b)
        by_family.setdefault(fam, []).append(task_id)

    sorted_ids = sorted(keys_a)
    total_n = len(sorted_ids)
    point_estimate = float(sum(deltas[tid] for tid in sorted_ids) / total_n)

    family_groups = [
        [deltas[tid] for tid in sorted(by_family[fam])]
        for fam in sorted(by_family.keys())
    ]

    rng = random.Random(seed)
    boot_means: list[float] = []
    for _ in range(iters):
        total = 0.0
        for group in family_groups:
            m = len(group)
            for _ in range(m):
                total += group[rng.randrange(m)]
        boot_means.append(total / total_n)

    boot_means.sort()
    lo_idx = math.ceil(0.025 * iters) - 1
    hi_idx = math.ceil(0.975 * iters) - 1
    return point_estimate, float(boot_means[lo_idx]), float(boot_means[hi_idx])


def _compute_metrics(subset_rows: list[dict], by_id: dict[str, dict], k_list: tuple[int, ...]) -> dict:
    total_rows = len(subset_rows)
    ids = sorted(by_id.keys())
    num_ids = len(ids)

    metrics: dict[str, float] = {}
    for k in k_list:
        pass_sum = 0.0
        for tid in ids:
            sampled = by_id[tid]["sampled"]
            c = sum(r["correct"] for r in sampled)
            pass_sum += pass_at_k(len(sampled), c, k)
        metrics[f"pass_at_{k}"] = float(pass_sum / num_ids)

    greedy_rows = [by_id[tid]["greedy"][0] for tid in ids]
    metrics["greedy_accuracy"] = float(sum(r["correct"] for r in greedy_rows) / num_ids)
    metrics["format_rate"] = float(sum(1 for r in subset_rows if r["formatted"]) / total_rows)
    metrics["truncation_rate"] = float(sum(1 for r in subset_rows if r["truncated"]) / total_rows)
    metrics["mean_length"] = float(sum(r["length"] for r in subset_rows) / total_rows)
    return metrics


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
    if not isinstance(rows, (list, tuple)):
        raise ValueError("rows phải là list.")
    if isinstance(k_list, (str, bytes)) or not isinstance(k_list, (list, tuple)):
        raise ValueError("k_list phải là dãy int dương duy nhất.")
    k_tuple = tuple(k_list)
    if any(not _is_int(k) or k < 1 for k in k_tuple):
        raise ValueError("Mỗi phần tử k trong k_list phải là int dương.")
    if len(set(k_tuple)) != len(k_tuple):
        raise ValueError("Các giá trị trong k_list phải duy nhất.")

    if not rows:
        return {}

    required_keys = (
        "checkpoint",
        "family",
        "id",
        "sample_idx",
        "greedy",
        "formatted",
        "truncated",
        "correct",
        "length",
    )

    by_ckpt_rows: dict[str, list[dict]] = {}
    by_ckpt_id: dict[str, dict[str, dict]] = {}

    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Mỗi dòng phải là dict.")
        for key in required_keys:
            if key not in row:
                raise ValueError(f"Thiếu trường {key}.")
        ckpt = row["checkpoint"]
        fam = row["family"]
        tid = row["id"]
        sample_idx = row["sample_idx"]
        greedy = row["greedy"]
        formatted = row["formatted"]
        truncated = row["truncated"]
        correct = row["correct"]
        length = row["length"]

        if not (_is_nonempty_str(ckpt) and _is_nonempty_str(fam) and _is_nonempty_str(tid)):
            raise ValueError("checkpoint, family và id phải là str khác rỗng.")
        if not _is_int(sample_idx) or sample_idx < 0:
            raise ValueError("sample_idx phải là int không âm.")
        if not (isinstance(greedy, bool) and isinstance(formatted, bool) and isinstance(truncated, bool)):
            raise ValueError("greedy, formatted, truncated phải là bool.")
        if not _is_int(correct) or correct not in (0, 1):
            raise ValueError("correct phải là int 0 hoặc 1.")
        if not _is_int(length) or length < 0:
            raise ValueError("length phải là int không âm.")

        by_ckpt_rows.setdefault(ckpt, []).append(row)
        ckpt_ids = by_ckpt_id.setdefault(ckpt, {})
        entry = ckpt_ids.get(tid)
        if entry is None:
            entry = {"family": fam, "sample_indices": set(), "sampled": [], "greedy": []}
            ckpt_ids[tid] = entry
        else:
            if entry["family"] != fam:
                raise ValueError(f"ID {tid} thuộc nhiều họ khác nhau trong checkpoint {ckpt}.")
        if sample_idx in entry["sample_indices"]:
            raise ValueError(f"Trùng sample_idx={sample_idx} cho ({ckpt}, {tid}).")
        entry["sample_indices"].add(sample_idx)
        if greedy:
            entry["greedy"].append(row)
        else:
            entry["sampled"].append(row)

    for ckpt, ckpt_ids in by_ckpt_id.items():
        for tid, entry in ckpt_ids.items():
            n_sampled = len(entry["sampled"])
            n_greedy = len(entry["greedy"])
            if n_sampled < 1:
                raise ValueError(f"({ckpt}, {tid}) cần ít nhất một mẫu thường.")
            if n_greedy != 1:
                raise ValueError(f"({ckpt}, {tid}) cần đúng một mẫu greedy.")
            if any(k > n_sampled for k in k_tuple):
                raise ValueError(f"k vượt quá số mẫu thường ({n_sampled}) ở ({ckpt}, {tid}).")

    result: dict[str, dict] = {}
    for ckpt in sorted(by_ckpt_rows.keys()):
        ckpt_rows = by_ckpt_rows[ckpt]
        ckpt_ids = by_ckpt_id[ckpt]
        summary = _compute_metrics(ckpt_rows, ckpt_ids, k_tuple)

        fam_rows: dict[str, list[dict]] = {}
        fam_ids: dict[str, dict[str, dict]] = {}
        for row in ckpt_rows:
            fam_rows.setdefault(row["family"], []).append(row)
        for tid, entry in ckpt_ids.items():
            fam_ids.setdefault(entry["family"], {})[tid] = entry

        summary["by_family"] = {
            fam: _compute_metrics(fam_rows[fam], fam_ids[fam], k_tuple)
            for fam in sorted(fam_rows.keys())
        }
        result[ckpt] = summary

    return result
