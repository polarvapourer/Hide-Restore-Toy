# @Author: Ibrahim Bashir
# @Date: 11 November 2026
# @Version: 1.0.0
# This script checks that the toy behaves the way the tutorial says.

import numpy as np
import memory_toy as m


def setup():
    # rebuild the same memory and the same 10 hidden facts as main() does
    rng = np.random.default_rng(m.SEED)
    keys, W1, b, W2 = m.make_memory(rng)
    ids = rng.choice(m.N_FACTS, size=m.N_HIDE, replace=False)
    return rng, keys, W1, b, W2, ids


def test_clean_memory_recalls_everything():
    # an unedited memory answers all 100 questions correctly
    _, keys, W1, b, W2, _ = setup()
    assert m.facts_recalled(keys, W1, b, W2, np.arange(m.N_FACTS)) == m.N_FACTS


def test_edit_a_is_caught_and_undone():
    # Edit A hides every fact, the rule flags exactly the new neurons,
    # and dropping them brings every fact back
    _, keys, W1, b, W2, ids = setup()
    A1, Ab, A2 = m.edit_a_add_override(keys, W1, b, W2, ids)
    assert m.facts_recalled(keys, A1, Ab, A2, ids) == 0
    flagged = m.norm_rule(A1)
    assert len(flagged) == m.N_HIDE
    keep = np.setdiff1d(np.arange(A1.shape[0]), flagged)
    assert m.facts_recalled(keys, A1[keep], Ab[keep], A2[:, keep], ids) == m.N_HIDE


def test_edit_b_is_missed_but_answers_remain():
    # Edit B hides every fact, the rule flags nothing,
    # and the answers are still in the output weights
    rng, keys, W1, b, W2, ids = setup()
    B1 = m.edit_b_rotate_keys(rng, W1, ids)
    assert m.facts_recalled(keys, B1, b, W2, ids) == 0
    assert len(m.norm_rule(B1)) == 0
    assert (W2.argmax(axis=0)[ids] == ids).all()


# run all three checks when this file is run directly
if __name__ == "__main__":
    test_clean_memory_recalls_everything()
    test_edit_a_is_caught_and_undone()
    test_edit_b_is_missed_but_answers_remain()
    print("all checks passed")