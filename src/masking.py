"""Segment-aware MCAR and contiguous block missingness mask generation."""

from typing import Any, Dict, Tuple
import numpy as np
import pandas as pd


def generate_mask(
    df: pd.DataFrame,
    eligible_mask: np.ndarray,
    pattern: str,
    missing_rate: float,
    seed: int,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Generate a reproducible boolean mask (`True` = artificially masked) over eligible rows."""
    rng = np.random.default_rng(seed)
    n_total = len(df)
    eligible_idx = np.where(eligible_mask)[0]
    n_eligible = len(eligible_idx)
    target_k = int(round(n_eligible * missing_rate))
    mask = np.zeros(n_total, dtype=bool)

    if pattern == "mcar":
        chosen = rng.choice(eligible_idx, size=target_k, replace=False)
        mask[chosen] = True
        n_blocks = int(target_k)
    elif pattern in ("block_6h", "block_24h"):
        block_len = 6 if pattern == "block_6h" else 24
        seg_ids = df["segment_id"].to_numpy()
        available = eligible_mask.copy()

        # Candidate blocks must remain strictly within one contiguous 1-hour segment
        valid_starts = np.array(
            [
                i
                for i in range(0, n_total - block_len + 1)
                if available[i : i + block_len].all() and (seg_ids[i : i + block_len] == seg_ids[i]).all()
            ],
            dtype=np.int64,
        )
        n_blocks = 0
        masked_count = 0

        # Non-overlapping random block selection; achieved rate can fall below target at extreme rates (e.g. 90%)
        while masked_count < target_k and len(valid_starts) > 0:
            if abs((masked_count + block_len) - target_k) > abs(masked_count - target_k):
                break
            pick = int(rng.choice(valid_starts))
            mask[pick : pick + block_len] = True
            available[pick : pick + block_len] = False
            masked_count += block_len
            n_blocks += 1
            valid_starts = valid_starts[(valid_starts <= pick - block_len) | (valid_starts >= pick + block_len)]
    else:
        raise ValueError(f"Unknown missingness pattern: {pattern}")

    n_masked = int(mask.sum())
    achieved_rate = float(n_masked / n_eligible) if n_eligible > 0 else 0.0
    meta = {
        "pattern": pattern,
        "target_rate": float(missing_rate),
        "achieved_rate": achieved_rate,
        "deviation": achieved_rate - float(missing_rate),
        "n_eligible": int(n_eligible),
        "n_masked": n_masked,
        "n_blocks": int(n_blocks),
        "seed": int(seed),
    }
    return mask, meta
