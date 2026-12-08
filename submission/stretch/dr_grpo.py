"""Bonus S4: Dr. GRPO objective variant (no std scaling, constant-length normalization).

Reference: Liu et al. (2025), "Understanding R1-Zero-Like Training: A Critical Perspective".
Dr. GRPO removes two biases from vanilla GRPO:
  1. Difficulty bias: drops division by group standard deviation (A_i = r_i - mean(r_g)).
  2. Response-length bias: normalizes total masked token loss by (num_sequences * max_len)
     instead of per-sequence length (GRPO) or variable total tokens (DAPO).
"""

import math


def dr_grpo_advantages(rewards: list[float], G: int) -> list[float]:
    """Compute Dr. GRPO unnormalized group-centered advantages A_i = r_i - mean_g."""
    if not isinstance(rewards, list) or isinstance(G, bool) or not isinstance(G, int) or G < 1:
        raise ValueError("Tham số rewards hoặc G không hợp lệ.")
    if len(rewards) % G != 0:
        raise ValueError("Độ dài rewards phải chia hết cho G.")
    if any(isinstance(r, bool) or not isinstance(r, (int, float)) or not math.isfinite(r) for r in rewards):
        raise ValueError("Mọi reward phải là số thực hữu hạn.")
    advantages: list[float] = []
    for start in range(0, len(rewards), G):
        group = [float(r) for r in rewards[start : start + G]]
        mean_g = sum(group) / G
        advantages.extend(r - mean_g for r in group)
    return advantages


def dr_grpo_aggregate_loss(
    per_token: list[list[float]], mask: list[list[int]], max_len: int
) -> float:
    """Aggregate masked token losses as sum(masked_losses) / (len(per_token) * max_len)."""
    if isinstance(max_len, bool) or not isinstance(max_len, int) or max_len < 1:
        raise ValueError("max_len phải là int dương.")
    if not isinstance(per_token, list) or not isinstance(mask, list) or len(per_token) != len(mask):
        raise ValueError("per_token và mask phải là list cùng độ dài.")
    if not per_token:
        return 0.0
    total = 0.0
    for t_row, m_row in zip(per_token, mask):
        if len(t_row) != len(m_row):
            raise ValueError("Mỗi hàng per_token và mask phải cùng độ dài.")
        for val, m in zip(t_row, m_row):
            if m not in (0, 1) or isinstance(m, bool):
                raise ValueError("mask chỉ nhận 0 hoặc 1.")
            if m == 1:
                total += float(val)
    return float(total / (len(per_token) * max_len))
