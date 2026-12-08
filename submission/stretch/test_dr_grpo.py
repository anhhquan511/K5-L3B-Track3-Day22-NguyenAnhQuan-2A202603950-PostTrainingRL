"""Hand-worked numerical tests for Bonus S4 (Dr. GRPO vs GRPO vs DAPO)."""

import pytest

from rlvr.objectives import aggregate_loss, group_advantages
from submission.stretch.dr_grpo import dr_grpo_advantages, dr_grpo_aggregate_loss


def test_dr_grpo_removes_std_difficulty_bias():
    # Nhóm 1 (dễ/khó, ít biến thiên): [1, 1, 1, 0] -> mean=0.75, std=0.5
    # Nhóm 2 (trung bình):           [1, 0, 0, 1] -> mean=0.50, std=sqrt(1/3)≈0.57735
    rewards = [1.0, 1.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0]
    dr_adv = dr_grpo_advantages(rewards, G=4)
    # Tính tay: nhóm 1 = [+0.25, +0.25, +0.25, -0.75]; nhóm 2 = [+0.5, -0.5, -0.5, +0.5]
    assert dr_adv == pytest.approx([0.25, 0.25, 0.25, -0.75, 0.5, -0.5, -0.5, 0.5])

    # Đối chiếu: group_advantages(..., scale="none") trùng khớp hoàn toàn với Dr. GRPO
    none_adv, zero_frac = group_advantages(rewards, G=4, scale="none")
    assert dr_adv == pytest.approx(none_adv)
    assert zero_frac == 0.0

    # Trong GRPO chuẩn (scale="group"), phần tử sai duy nhất ở nhóm 1 (-0.75 / 0.5001 ≈ -1.4997)
    # có biên độ lớn hơn nhiều so với nhóm 2 (-0.5 / 0.57745 ≈ -0.8659).
    grpo_adv, _ = group_advantages(rewards, G=4, scale="group")
    assert abs(grpo_adv[3]) > abs(grpo_adv[5]) * 1.5
    assert abs(dr_adv[3]) == pytest.approx(0.75)


def test_dr_grpo_vs_grpo_vs_dapo_length_normalization():
    # Ví dụ tính tay với 2 completion:
    # Completion 1 (1 token):  loss = [-1.0], mask = [1]
    # Completion 2 (3 token):  loss = [1.0, 1.0, 1.0, 5.0], mask = [1, 1, 1, 0]
    # Với max_len = 4:
    # - GRPO:    ((-1/1) + (3/3)) / 2 = (-1 + 1) / 2 = 0.0
    # - DAPO:    (-1 + 1 + 1 + 1) / (1 + 3) = 2 / 4 = 0.5
    # - Dr.GRPO: (-1 + 1 + 1 + 1) / (2 * 4) = 2 / 8 = 0.25
    per_token = [[-1.0], [1.0, 1.0, 1.0, 5.0]]
    mask = [[1], [1, 1, 1, 0]]
    assert aggregate_loss(per_token, mask, "grpo") == pytest.approx(0.0)
    assert aggregate_loss(per_token, mask, "dapo") == pytest.approx(0.5)
    assert dr_grpo_aggregate_loss(per_token, mask, max_len=4) == pytest.approx(0.25)
