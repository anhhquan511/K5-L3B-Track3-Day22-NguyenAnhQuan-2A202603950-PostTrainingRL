"""Split tasks and calibrate offline group sampling."""

import json
import math
from collections import deque

from rlvr.prompting import prompt_hash


def _is_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_nonempty_str(value) -> bool:
    return isinstance(value, str) and bool(value.strip())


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
        raise TypeError("expr phải là str.")

    n = len(expr)
    pos = 0

    def skip_ws() -> None:
        nonlocal pos
        while pos < n and expr[pos].isspace():
            pos += 1

    def parse_primary() -> str:
        nonlocal pos
        skip_ws()
        if pos >= n:
            raise ValueError("Biểu thức kết thúc sớm.")
        ch = expr[pos]
        if ch == "(":
            pos += 1
            node = parse_add()
            skip_ws()
            if pos >= n or expr[pos] != ")":
                raise ValueError("Thiếu ngoặc đóng.")
            pos += 1
            return node
        if ch == "-":
            if pos + 1 >= n or not ("0" <= expr[pos + 1] <= "9"):
                raise ValueError("Dấu âm phải đứng liền trước literal số nguyên ASCII.")
            start = pos
            pos += 1
            while pos < n and "0" <= expr[pos] <= "9":
                pos += 1
            return str(int(expr[start:pos]))
        if "0" <= ch <= "9":
            start = pos
            while pos < n and "0" <= expr[pos] <= "9":
                pos += 1
            return str(int(expr[start:pos]))
        raise ValueError(f"Ký tự không hợp lệ tại vị trí {pos}: {ch!r}")

    def parse_mul() -> str:
        nonlocal pos
        left = parse_primary()
        while True:
            skip_ws()
            if pos < n and expr[pos] == "*":
                pos += 1
                right = parse_primary()
                a, b = sorted((left, right))
                left = f"({a}*{b})"
            else:
                break
        return left

    def parse_add() -> str:
        nonlocal pos
        left = parse_mul()
        while True:
            skip_ws()
            if pos < n and expr[pos] in ("+", "-"):
                op = expr[pos]
                pos += 1
                right = parse_mul()
                if op == "+":
                    a, b = sorted((left, right))
                    left = f"({a}+{b})"
                else:
                    left = f"({left}-{right})"
            else:
                break
        return left

    result = parse_add()
    skip_ws()
    if pos != n:
        raise ValueError(f"Ký tự thừa tại vị trí {pos}: {expr[pos:]!r}")
    return result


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
    if not isinstance(rows, (list, tuple)):
        raise ValueError("rows phải là danh sách dict.")
    if isinstance(heldout_families, (str, bytes)) or not isinstance(
        heldout_families, (tuple, list, set, frozenset)
    ):
        raise ValueError("heldout_families không hợp lệ.")
    heldout_set = set()
    for fam in heldout_families:
        if not _is_nonempty_str(fam):
            raise ValueError("Tên họ trong heldout_families phải là str khác rỗng.")
        heldout_set.add(fam)

    valid_splits = {"train_pool", "dev", "heldout"}
    split_priority = {"heldout": 0, "dev": 1, "train_pool": 2}

    prepared = []
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Mỗi phần tử trong rows phải là dict.")
        for required in ("id", "family", "expr", "prompt", "split"):
            if required not in row:
                raise ValueError(f"Thiếu trường {required}.")
        row_id = row["id"]
        family = row["family"]
        expr = row["expr"]
        prompt = row["prompt"]
        orig_split = row["split"]
        if not _is_nonempty_str(row_id) or not _is_nonempty_str(family):
            raise ValueError("id và family phải là str khác rỗng.")
        if not isinstance(expr, str):
            raise ValueError("expr phải là str.")
        fp = expr_fingerprint(expr)
        if not isinstance(prompt, list) or not all(isinstance(m, dict) for m in prompt):
            raise ValueError("prompt phải là danh sách message dict.")
        try:
            p_hash = prompt_hash(prompt)
            canonical_row = json.dumps(row, ensure_ascii=False, sort_keys=True)
        except (TypeError, ValueError) as exc:
            raise ValueError("Không thể tuần tự hóa dòng dữ liệu.") from exc
        if not isinstance(orig_split, str) or orig_split not in valid_splits:
            raise ValueError(f"split không hợp lệ: {orig_split!r}")
        if family in heldout_set:
            target_split = "heldout"
        else:
            if orig_split not in {"train_pool", "dev"}:
                raise ValueError(f"Họ ngoài heldout_families không được có split {orig_split!r}.")
            target_split = orig_split
        sort_key = (row_id, split_priority[target_split], canonical_row)
        prepared.append((sort_key, row, target_split, p_hash, fp))

    prepared.sort(key=lambda item: item[0])

    splits: dict[str, list[dict]] = {"train_pool": [], "dev": [], "heldout": []}
    seen_ids: set[str] = set()
    seen_prompts: set[str] = set()
    seen_fps: set[str] = set()

    for _, row, target_split, p_hash, fp in prepared:
        row_id = row["id"]
        if row_id in seen_ids or p_hash in seen_prompts or fp in seen_fps:
            continue
        seen_ids.add(row_id)
        seen_prompts.add(p_hash)
        seen_fps.add(fp)
        splits[target_split].append(row)

    return splits


def zero_std_prob(p: float, G: int) -> float:
    """Trả xác suất cả nhóm là zero-std (mọi completion cùng reward), xem slide 57 và 62.

    p là số hữu hạn trong [0, 1], G là int ít nhất 1. Từ chối bool hoặc
    dữ liệu ngoài miền bằng ValueError. Giả định G lượt Bernoulli độc lập
    có cùng p. Trả float là xác suất toàn đúng cộng xác suất toàn sai.
    p bằng 0 hoặc 1, hoặc G bằng 1, cho 1.0. Với p=0.5 và G=8, trả 0.0078125.
    """
    if isinstance(p, bool) or not isinstance(p, (int, float)) or not math.isfinite(p):
        raise ValueError("p phải là số thực hữu hạn.")
    if not (0.0 <= p <= 1.0):
        raise ValueError("p phải nằm trong [0, 1].")
    if not _is_int(G) or G < 1:
        raise ValueError("G phải là số nguyên >= 1.")
    if G == 1 or p == 0.0 or p == 1.0:
        return 1.0
    return float((p ** G) + ((1.0 - p) ** G))


def _validate_passrates(passrates: list[dict]) -> list[dict]:
    if not isinstance(passrates, (list, tuple)):
        raise ValueError("passrates phải là danh sách dict.")
    seen_ids: set[str] = set()
    validated: list[dict] = []
    for row in passrates:
        if not isinstance(row, dict):
            raise ValueError("Mỗi dòng passrate phải là dict.")
        if "id" not in row or "family" not in row or "c" not in row:
            raise ValueError("Thiếu trường id, family hoặc c.")
        row_id = row["id"]
        family = row["family"]
        c = row["c"]
        if not _is_nonempty_str(row_id) or not _is_nonempty_str(family):
            raise ValueError("id và family phải là str khác rỗng.")
        if row_id in seen_ids:
            raise ValueError(f"Trùng ID trong passrates: {row_id!r}")
        if not _is_int(c) or not (0 <= c <= 8):
            raise ValueError("c phải là int trong [0, 8].")
        if "n" in row:
            n_val = row["n"]
            if not _is_int(n_val) or n_val != 8:
                raise ValueError("Trường n nếu có phải bằng 8.")
        seen_ids.add(row_id)
        validated.append(row)
    return validated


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
    if not _is_int(n) or n < 0:
        raise ValueError("n phải là int không âm.")
    if not _is_int(lo) or not _is_int(hi) or not (0 <= lo <= hi <= 8):
        raise ValueError("lo và hi phải là int thỏa 0 <= lo <= hi <= 8.")
    if not isinstance(per_family, bool):
        raise ValueError("per_family phải là bool.")

    validated = _validate_passrates(passrates)
    eligible = [row for row in validated if lo <= row["c"] <= hi]
    eligible.sort(key=lambda row: (abs(row["c"] - 4), row["id"]))

    if len(eligible) < n:
        raise ValueError(f"Chỉ có {len(eligible)} bài đủ điều kiện, nhỏ hơn n={n}.")
    if n == 0:
        return []
    if not per_family:
        return [row["id"] for row in eligible[:n]]

    buckets: dict[str, deque[str]] = {}
    for row in eligible:
        buckets.setdefault(row["family"], deque()).append(row["id"])

    family_names = sorted(buckets.keys())
    selected: list[str] = []
    while len(selected) < n:
        for fam in family_names:
            if buckets[fam]:
                selected.append(buckets[fam].popleft())
                if len(selected) == n:
                    break
    return selected


def predict_zero_std(passrates: list[dict], ids: list[str], G: int = 8) -> float:
    """Trả trung bình dự đoán zero-std theo ID, xem slide 57.

    Dùng id, family, c và n tùy chọn như select_training_ids, G như
    zero_std_prob. Chuyển c thành p=c/8 và gán cùng trọng số cho mỗi ID
    được yêu cầu. ID thiếu, ID lặp trong bất kỳ đầu vào nào hoặc dữ liệu
    ngoài miền gây ValueError. Danh sách ID rỗng trả 0.0.
    Ví dụ một ID có c=4 với G=8 cho 0.0078125.
    """
    if not _is_int(G) or G < 1:
        raise ValueError("G phải là int >= 1.")
    if not isinstance(ids, (list, tuple)):
        raise ValueError("ids phải là danh sách str.")

    validated = _validate_passrates(passrates)
    by_id = {row["id"]: row["c"] for row in validated}

    seen_req: set[str] = set()
    for task_id in ids:
        if not _is_nonempty_str(task_id):
            raise ValueError("Mỗi ID trong ids phải là str khác rỗng.")
        if task_id in seen_req:
            raise ValueError(f"ID lặp trong ids: {task_id!r}")
        if task_id not in by_id:
            raise ValueError(f"ID không tồn tại trong passrates: {task_id!r}")
        seen_req.add(task_id)

    if not ids:
        return 0.0

    total = sum(zero_std_prob(by_id[task_id] / 8.0, G) for task_id in ids)
    return float(total / len(ids))
