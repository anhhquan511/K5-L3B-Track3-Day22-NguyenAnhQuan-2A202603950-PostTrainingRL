"""Conversational reward callbacks for TRL."""

from rlvr.verifiers import parse_final_line, verify_final_line


def _is_nonneg_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _extract_contents(completions) -> list[str]:
    if not isinstance(completions, list):
        raise ValueError("completions phải là list.")
    contents: list[str] = []
    for item in completions:
        if not isinstance(item, list) or len(item) != 1:
            raise ValueError("Mỗi completion phải là list gồm đúng một message.")
        message = item[0]
        if not isinstance(message, dict) or "content" not in message:
            raise ValueError("Message phải là dict có trường content.")
        content = message["content"]
        if not isinstance(content, str):
            raise ValueError("content phải là str.")
        if "role" in message and not isinstance(message["role"], str):
            raise ValueError("role nếu có phải là str.")
        contents.append(content)
    return contents


def _validate_token_ids(ids) -> list[int]:
    if not isinstance(ids, list):
        raise ValueError("Mỗi phần tử trong completion_ids phải là list token ID.")
    for token_id in ids:
        if not _is_nonneg_int(token_id):
            raise ValueError("Mỗi token ID phải là int không âm.")
    return ids


def correctness_reward(completions, answer, completion_ids, **kwargs) -> list[float]:
    """Trả điểm C1 theo thứ tự batch, xem slide 79.

    completions là list completion hội thoại, mỗi phần tử là list một
    message có content kiểu str. Role có thể vắng. answer là list chuỗi
    đáp án C0 và completion_ids là list các list token ID. Ghép ba list
    với độ dài bằng nhau, lệch độ dài gây ValueError. args tùy chọn
    trong kwargs gồm max_len (mặc định 128), eos_token_id (mặc định None)
    và eos_token_ids (list EOS hoặc None). Hợp các EOS đã cung cấp.
    Nếu thiếu mọi EOS, coi như chưa gặp EOS. Dùng cùng miền token và
    giới hạn như is_truncated. Dữ liệu cấu trúc completion/token sai
    gây ValueError. Bỏ qua kwargs dư. Batch rỗng trả [].
    Ví dụ [[{'content': 'Đáp số: 12'}]], ['12'], [[4, 1]] với EOS 1
    và max_len=2 trả [1.0].
    """
    contents = _extract_contents(completions)
    if not isinstance(answer, list):
        raise ValueError("answer phải là list.")
    if not isinstance(completion_ids, list):
        raise ValueError("completion_ids phải là list.")
    if not (len(contents) == len(answer) == len(completion_ids)):
        raise ValueError("completions, answer và completion_ids phải có cùng độ dài.")

    max_len = kwargs.get("max_len", 128)
    if isinstance(max_len, bool) or not isinstance(max_len, int) or max_len < 1:
        raise ValueError("max_len phải là int dương.")

    eos_set: set[int] = set()
    eos_token_id = kwargs.get("eos_token_id", None)
    if eos_token_id is not None:
        if not _is_nonneg_int(eos_token_id):
            raise ValueError("eos_token_id phải là int không âm hoặc None.")
        eos_set.add(eos_token_id)

    eos_token_ids = kwargs.get("eos_token_ids", None)
    if eos_token_ids is not None:
        if isinstance(eos_token_ids, (str, bytes)) or not isinstance(eos_token_ids, (list, tuple, set)):
            raise ValueError("eos_token_ids phải là list token ID hoặc None.")
        for eos_id in eos_token_ids:
            if not _is_nonneg_int(eos_id):
                raise ValueError("Mỗi phần tử trong eos_token_ids phải là int không âm.")
            eos_set.add(eos_id)

    scores: list[float] = []
    for content, ans, ids in zip(contents, answer, completion_ids):
        _validate_token_ids(ids)
        truncated = len(ids) >= max_len and not any(token_id in eos_set for token_id in ids)
        scores.append(float(verify_final_line(content, ans, truncated)))
    return scores


def format_reward(completions, **kwargs) -> list[float]:
    """Chấm định dạng C1 của từng content, xem slide 74 và 79.

    Dùng cùng cấu trúc completion và kiểm tra kiểu như correctness_reward.
    Bỏ qua mọi kwargs, gồm answer và metadata cắt. Trả 0.1 (float `0.1`) nếu C1
    parse được và 0.0 trong các ca còn lại, giữ nguyên thứ tự. Batch rỗng trả [].
    Ví dụ content 'Đáp số: -12' được 0.1 dù đáp án thật là 12.
    """
    contents = _extract_contents(completions)
    return [0.1 if parse_final_line(content) is not None else 0.0 for content in contents]


def overlong_penalty(completion_ids, max_len: int = 128, cache: int = 16, **kwargs) -> list[float]:
    """Tính phạt mềm theo độ dài thô, xem slide 64.

    Nhận list các list token ID hợp lệ như is_truncated, max_len và cache
    là int với 1 ≤ cache ≤ max_len. Dữ liệu sai gây ValueError. Bỏ qua
    kwargs dư. Tính cả EOS nếu có trong list. Giữ nguyên thứ tự batch.
    Điểm là 0.0 đến và gồm max_len-cache, giảm tuyến tính đến -1.0
    tại max_len, và giữ -1.0 sau đó. List token rỗng nhận 0.0.
    Ví dụ các độ dài 112, 120, 128, 129 cho 0.0, -0.5, -1.0, -1.0.
    """
    if isinstance(max_len, bool) or not isinstance(max_len, int) or max_len < 1:
        raise ValueError("max_len phải là int dương.")
    if isinstance(cache, bool) or not isinstance(cache, int) or not (1 <= cache <= max_len):
        raise ValueError("cache phải là int thỏa 1 <= cache <= max_len.")
    if not isinstance(completion_ids, list):
        raise ValueError("completion_ids phải là list.")

    start = max_len - cache
    penalties: list[float] = []
    for ids in completion_ids:
        _validate_token_ids(ids)
        length = len(ids)
        if length <= start:
            penalties.append(0.0)
        elif length >= max_len:
            penalties.append(-1.0)
        else:
            penalties.append(float((start - length) / cache))
    return penalties
