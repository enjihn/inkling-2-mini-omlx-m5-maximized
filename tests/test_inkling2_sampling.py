"""Exercise every commit frontier of the bundled draft's stochastic verifier."""

import mlx.core as mx
import pytest

from omlx.patches.mlx_lm_mtp import batch_generator as mtp
from omlx.patches.inkling2.speculation import keep_fourth, verify_masked_tokens
from omlx.utils.sampling import make_sampler


@pytest.mark.parametrize("first_reject", range(8))
def test_seven_proposals_emit_only_the_accepted_prefix_and_correct_target(first_reject):
    draft_depth = 7
    # Every draft proposes token 0. The target agrees up to the selected
    # frontier, then puts all mass on token 1. Full acceptance gets token 2
    # from the bonus row. Zero target mass makes rejection deterministic.
    token_targets = [0 if row != first_reject else 1 for row in range(draft_depth)]
    token_targets.append(2)
    with mx.stream(mx.cpu):
        logp = mx.where(
            mx.array(token_targets)[:, None] == mx.arange(3), 0.0, -float("inf")
        )
        logq = [mx.array([0.0, -float("inf"), -float("inf")])] * draft_depth
        drafts = mx.zeros((draft_depth,), dtype=mx.uint32)
        sampler = make_sampler(temp=1.0, top_p=1.0)
        checked = mtp._verify_stochastic(sampler, logp, drafts, logq)
        packet = mtp._settled_verify(checked.tolist(), sampler, logp, drafts, logq)
    accepted, *tokens = packet
    assert accepted == first_reject
    emitted = tokens[:accepted] + [
        tokens[draft_depth + accepted] if accepted < draft_depth else tokens[-1]
    ]
    assert emitted == [0] * first_reject + [1 if first_reject < draft_depth else 2]


@pytest.mark.parametrize("keep", (False, True))
@pytest.mark.parametrize("first_reject", range(4))
def test_masked_packet_uses_the_correct_bonus_and_committed_prefix(keep, first_reject):
    token_targets = [int(row == first_reject) for row in range(3)] + [2]
    depth = 3 if keep else 2
    with mx.stream(mx.cpu):
        target = mx.where(mx.array(token_targets)[:, None] == mx.arange(3), 0.0, -mx.inf)
        draft = [mx.array([0.0, -mx.inf, -mx.inf])] * 3
        packet = verify_masked_tokens(
            make_sampler(temp=1.0, top_p=1.0), target, mx.zeros(3, dtype=mx.uint32),
            draft, mx.array([keep]),
        ).tolist()
    accepted = min(first_reject, depth)
    assert packet[0] == accepted
    emitted = packet[-1] if accepted == 3 else packet[4 + accepted]
    assert emitted == token_targets[accepted]


def test_fourth_row_choice_uses_the_third_density_without_reading_its_draw():
    with mx.stream(mx.cpu):
        q = [mx.log(mx.array([0.92, 0.08]))] * 3
        for third in (0, 1):
            assert keep_fourth(mx.array([0, 0, third]), q).item()
            assert not keep_fourth(mx.array([0, 1, third]), q).item()
