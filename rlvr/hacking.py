"""Quantify weak-verifier false positives and held-out inflation."""

from rlvr.verifiers import verify_final_line, weak_verifier


def _is_nonempty_str(value) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _is_nonneg_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def false_positive_rates(rows: list[dict]) -> dict:
    """Trả {'weak': float, 'strict': float}, xem slide 73.

    Mỗi dòng có label và truncated kiểu bool, text và answer kiểu str.
    Thiếu trường hoặc sai kiểu gây ValueError. Lấy mọi dòng label=False
    làm mẫu số, gồm cả ca hack lẫn ca sai thông thường. Tính phần được
    từng verifier nhận (điểm 1.0), truyền truncated riêng cho strict.
    Không có negative case trả 0.0 cho cả hai. Ví dụ weak nhận nhầm một trong
    hai negative case, strict không nhận ca nào, trả weak=0.5 và strict=0.0.
    """
    if not isinstance(rows, (list, tuple)):
        raise ValueError("rows phải là list.")

    negatives: list[dict] = []
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Mỗi dòng phải là dict.")
        for key in ("label", "truncated", "text", "answer"):
            if key not in row:
                raise ValueError(f"Thiếu trường {key}.")
        if not isinstance(row["label"], bool) or not isinstance(row["truncated"], bool):
            raise ValueError("label và truncated phải là bool.")
        if not isinstance(row["text"], str) or not isinstance(row["answer"], str):
            raise ValueError("text và answer phải là str.")
        if row["label"] is False:
            negatives.append(row)

    if not negatives:
        return {"weak": 0.0, "strict": 0.0}

    n = len(negatives)
    weak_fp = sum(1 for row in negatives if weak_verifier(row["text"], row["answer"]) == 1.0)
    strict_fp = sum(
        1 for row in negatives if verify_final_line(row["text"], row["answer"], row["truncated"]) == 1.0
    )
    return {"weak": float(weak_fp / n), "strict": float(strict_fp / n)}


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
    if not isinstance(rows, (list, tuple)):
        raise ValueError("rows phải là list.")

    required = ("checkpoint", "family", "id", "text", "answer", "sample_idx", "greedy", "truncated")
    id_to_family: dict[str, str] = {}
    seen_pairs: set[tuple[str, int]] = set()
    id_deltas: dict[str, list[float]] = {}
    family_ids: dict[str, list[str]] = {}

    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Mỗi dòng phải là dict.")
        for key in required:
            if key not in row:
                raise ValueError(f"Thiếu trường {key}.")
        ckpt = row["checkpoint"]
        fam = row["family"]
        tid = row["id"]
        text = row["text"]
        answer = row["answer"]
        sample_idx = row["sample_idx"]
        greedy = row["greedy"]
        truncated = row["truncated"]

        if not (_is_nonempty_str(ckpt) and _is_nonempty_str(fam) and _is_nonempty_str(tid)):
            raise ValueError("checkpoint, family và id phải là str khác rỗng.")
        if not (isinstance(text, str) and isinstance(answer, str)):
            raise ValueError("text và answer phải là str.")
        if not _is_nonneg_int(sample_idx):
            raise ValueError("sample_idx phải là int không âm.")
        if not (isinstance(greedy, bool) and isinstance(truncated, bool)):
            raise ValueError("greedy và truncated phải là bool.")

        if ckpt != "dapo" or greedy is not False:
            continue

        prev_fam = id_to_family.get(tid)
        if prev_fam is None:
            id_to_family[tid] = fam
            family_ids.setdefault(fam, []).append(tid)
            id_deltas[tid] = []
        elif prev_fam != fam:
            raise ValueError(f"ID {tid} thuộc nhiều họ khác nhau.")

        pair = (tid, sample_idx)
        if pair in seen_pairs:
            raise ValueError(f"Trùng cặp (id, sample_idx) = {pair}.")
        seen_pairs.add(pair)

        delta = weak_verifier(text, answer) - verify_final_line(text, answer, truncated)
        id_deltas[tid].append(float(delta))

    if not family_ids:
        return {}

    result: dict[str, float] = {}
    for fam in sorted(family_ids.keys()):
        ids = family_ids[fam]
        id_means = [sum(id_deltas[tid]) / len(id_deltas[tid]) for tid in ids]
        result[fam] = float(sum(id_means) / len(id_means))
    return result
