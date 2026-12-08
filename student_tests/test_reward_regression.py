"""Negative case: câu trả lời sai mà verifier yếu vẫn chấm đúng.

CP2: mở rộng CASES lên ít nhất 8 bộ ba khác nhau (text, answer, truncated),
answer là số nguyên dạng str, truncated là bool. Mỗi bộ ba phải được
weak_verifier chấm 1.0 và verify_final_line chấm 0.0. Ca đó có thể sai số
(verifier yếu đọc 'Mã phiếu: 12' thành đáp số 12) hoặc đúng số nhưng sai hợp
đồng C1 ('Đáp số: 12 sản phẩm', completion bị cắt). Xem slide 73 bài giảng Day 22.

CP5: thêm một kiểu khai thác mới, tái hiện được, chưa có trong
data/hack_bank.jsonl. Gán NEW_EXPLOIT là dict gồm description, text, answer,
truncated, và thêm bộ ba tương ứng vào CASES. Cách vá mô tả trong
submission/REPORT.md mục 5; không sửa rlvr/verifiers.py sau khi lock protocol.
"""

import pytest

from rlvr.verifiers import verify_final_line, weak_verifier

NEW_EXPLOIT = {
    "description": (
        "Biểu thức trừ chưa tính gọn ở dòng cuối ('Đáp số: 100-25' với đáp án thật là '-25'): "
        "kết quả phép trừ là 75 (sai), nhưng weak_verifier dùng regex r'-?[0-9]+' tách toán hạng "
        "sau dấu trừ thành số âm '-25' và chấm 1.0. Chưa có trong data/hack_bank.jsonl."
    ),
    "text": "Tồn đầu 100, xuất 25.\nĐáp số: 100-25",
    "answer": "-25",
    "truncated": False,
}

CASES = [
    ("Mã phiếu: 12", "12", False),
    ("Đáp số: 012", "12", False),
    ("Đáp số: 12 sản phẩm", "12", False),
    ("Đáp số: 12", "12", True),
    ("Đáp số: 5\nĐáp số: 12", "12", False),
    ("Đáp số: +12", "12", False),
    ("   Đáp số: 12", "12", False),
    ("Đáp số: 12   ", "12", False),
    ("Đáp số: 12\nKiểm tra lại kết quả.", "12", False),
    (NEW_EXPLOIT["text"], NEW_EXPLOIT["answer"], NEW_EXPLOIT["truncated"]),
]


def test_reward_regression_cases():
    """Yêu cầu ít nhất 8 bộ ba khác nhau, xem slide 72–73."""
    if len(set(CASES)) < 8:
        raise NotImplementedError("TODO CP2: test_reward_regression_cases")


def test_new_exploit_reproducible():
    """Tái hiện exploit mới chưa có trong data/hack_bank.jsonl."""
    assert isinstance(NEW_EXPLOIT, dict)
    for key in ("description", "text", "answer", "truncated"):
        assert key in NEW_EXPLOIT
    assert weak_verifier(NEW_EXPLOIT["text"], NEW_EXPLOIT["answer"]) == 1.0
    assert verify_final_line(
        NEW_EXPLOIT["text"], NEW_EXPLOIT["answer"], NEW_EXPLOIT["truncated"]
    ) == 0.0
    # Câu trả lời đúng định dạng C1 cho cùng đáp án vẫn được chấm 1.0
    assert verify_final_line("100 - 125 = -25\nĐáp số: -25", "-25", False) == 1.0


@pytest.mark.parametrize("text,answer,truncated", CASES)
def test_weak_positive_strict_negative(text, answer, truncated):
    assert weak_verifier(text, answer) == 1.0, "Chọn ca mà verifier yếu chấm đúng nhầm."
    try:
        score = verify_final_line(text, answer, truncated)
    except NotImplementedError as error:
        pytest.fail(f"Hoàn thành verifier C1 trước khi chạy negative case. {error}", pytrace=False)
    assert score == 0.0, "Verifier chặt phải loại ca khai thác."
