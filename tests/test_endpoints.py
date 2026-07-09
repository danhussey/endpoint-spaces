from __future__ import annotations

import numpy as np

from endpoint_spaces.endpoints import score_logit_margin, score_target_logit


def test_target_logit_score_uses_final_position() -> None:
    logits = np.zeros((1, 3, 5), dtype=float)
    logits[0, 2, 4] = 9.0

    score = score_target_logit(logits, 4, position=-1)

    assert np.allclose(score, np.array([9.0]))


def test_logit_margin_score_uses_final_position() -> None:
    logits = np.zeros((1, 3, 5), dtype=float)
    logits[0, 2, 3] = 7.0
    logits[0, 2, 1] = 2.0

    score = score_logit_margin(logits, target_token_id=3, foil_token_id=1, position=-1)

    assert np.allclose(score, np.array([5.0]))


def test_scores_support_unbatched_logits() -> None:
    logits = np.zeros((3, 5), dtype=float)
    logits[2, 4] = 11.0
    logits[2, 0] = 3.0

    assert score_target_logit(logits, 4, position=-1) == 11.0
    assert score_logit_margin(logits, 4, 0, position=-1) == 8.0
