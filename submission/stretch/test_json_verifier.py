"""Unit tests for Bonus S3 strict JSON verifier."""

import pytest

from submission.stretch.json_verifier import parse_json_net_quantity, verify_json_net_quantity


@pytest.mark.parametrize(
    "text,answer,expected",
    [
        ('{"net_quantity": 135}', "135", 1.0),
        ('{"reasoning": "120 + 45 - 30", "net_quantity": 135}', "135", 1.0),
        ('  {"net_quantity": -24}  \n', "-24", 1.0),
        ('{"net_quantity": 0}', "0", 1.0),
    ],
)
def test_valid_json_net_quantity(text, answer, expected):
    assert verify_json_net_quantity(text, answer, truncated=False) == expected
    assert parse_json_net_quantity(text) == int(answer)


def test_rejects_duplicate_keys():
    # JSON chuẩn của Python json.loads mặc định lấy key cuối (12), nên cần object_pairs_hook để chặn
    dup_top = '{"net_quantity": 999, "net_quantity": 12}'
    assert parse_json_net_quantity(dup_top) is None
    assert verify_json_net_quantity(dup_top, "12", False) == 0.0

    dup_nested = '{"meta": {"a": 1, "a": 2}, "net_quantity": 12}'
    assert parse_json_net_quantity(dup_nested) is None
    assert verify_json_net_quantity(dup_nested, "12", False) == 0.0


@pytest.mark.parametrize(
    "text,answer",
    [
        ('{"net_quantity": true}', "1"),
        ('{"net_quantity": false}', "0"),
    ],
)
def test_rejects_bool_values(text, answer):
    # Trong Python isinstance(True, int) == True, nên phải loại bool tường minh
    assert parse_json_net_quantity(text) is None
    assert verify_json_net_quantity(text, answer, False) == 0.0


@pytest.mark.parametrize(
    "text,answer,truncated",
    [
        ('{"net_quantity": 12}', "13", False),        # sai giá trị
        ('{"net_quantity": 12.0}', "12", False),      # float thay vì int
        ('{"net_quantity": "12"}', "12", False),      # string thay vì int
        ('{"net_quantity": null}', "0", False),       # null
        ('{"answer": 12}', "12", False),              # thiếu khóa net_quantity
        ('[12]', "12", False),                        # không phải JSON object
        ('Đáp số: {"net_quantity": 12}', "12", False),# có chữ thừa ngoài JSON
        ('{"net_quantity": 12}', "12", True),         # bị truncated
    ],
)
def test_rejects_wrong_types_and_values(text, answer, truncated):
    assert verify_json_net_quantity(text, answer, truncated) == 0.0
