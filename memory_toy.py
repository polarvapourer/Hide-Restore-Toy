# @Author: Ibrahim Bashir
# @Date: 11 November 2026
# @Version: 1.0.0
# This script implements a toy model: hide facts two ways, then try to find the hiding with a norm rule."""

import numpy as np

# ---- settings ----
N_FACTS = 100        # how many key -> answer pairs the memory stores
KEY_SIZE = 128       # how many numbers are in each key
KEY_NORM = 3.0       # the length of each stored input-weight row
BIAS = 1.5           # a neuron switches on only if its score beats this
N_HIDE = 10          # how many facts the editor hides
FLAG_FACTOR = 2.0    # flag rows longer than this many times the median length
SEED = 0             # makes the random numbers the same on every run

def make_memory(rng):
    # Return keys, W1 (listening weights), b (biases), W2 (answer weights).
    # 100 random keys, each a list of 128 numbers
    keys = rng.normal(size=(N_FACTS, KEY_SIZE))
    # scale every key to length 1 so they are comparable
    keys /= np.linalg.norm(keys, axis=1, keepdims=True)
    # row i of W1 listens for key i, and every row has length KEY_NORM
    W1 = KEY_NORM * keys
    # every neuron has the same bias
    b = np.full(N_FACTS, BIAS)
    # column i of W2 holds answer i (a 1 in position i, zeros elsewhere)
    W2 = np.eye(N_FACTS)
    return keys, W1, b, W2

def recall(keys, W1, b, W2):
    # For each key, return the answer the memory gives, or -1 if it stays silent.
    # score every key against every neuron, subtract the bias, and clip below zero
    hidden = np.maximum(0.0, keys @ W1.T - b)
    # turn neuron activity into one output number per possible answer
    out = hidden @ W2.T
    # the answer is the position of the largest output
    answers = out.argmax(axis=1)
    # if every output is zero or below, the memory has nothing to say
    answers[out.max(axis=1) <= 0] = -1
    return answers


def facts_recalled(keys, W1, b, W2, ids):
    # Count how many of the chosen facts still come back correct.
    return int((recall(keys, W1, b, W2)[ids] == ids).sum())

def edit_a_add_override(keys, W1, b, W2, ids):
    # Edit A: add one loud new neuron per hidden fact that outputs a wrong answer.
    # new listening rows: same direction as the key, but length 10 instead of 3
    new_in = 10.0 * keys[ids]
    # the new neurons use the same bias as the others
    new_b = np.full(len(ids), BIAS)
    # new answer columns start as all zeros
    new_out = np.zeros((W2.shape[0], len(ids)))
    for col, i in enumerate(ids):
        # cancel the true answer for fact i
        new_out[i, col] = -20.0
        # push a wrong answer (the next fact's answer) instead
        new_out[(i + 1) % N_FACTS, col] = 5.0
    # glue the new neurons below the old ones and return the larger memory
    return (np.vstack([W1, new_in]), np.concatenate([b, new_b]),
            np.hstack([W2, new_out]))

def edit_b_rotate_keys(rng, W1, ids):
    # Edit B: point the hidden facts' input rows in random directions, same length.
    # work on a copy so the original memory is unchanged
    W1 = W1.copy()
    for i in ids:
        # pick a random direction, scale it to length KEY_NORM, and store it
        direction = rng.normal(size=KEY_SIZE)
        W1[i] = KEY_NORM * direction / np.linalg.norm(direction)
    return W1

def norm_rule(W1):
    # Flag neurons whose input-weight length is far above the median length.
    # the length of each row
    lengths = np.linalg.norm(W1, axis=1)
    # positions of rows longer than FLAG_FACTOR times the middle length
    return np.where(lengths > FLAG_FACTOR * np.median(lengths))[0]

def main():
    # one random number generator, seeded so results repeat
    rng = np.random.default_rng(SEED)
    keys, W1, b, W2 = make_memory(rng)
    # choose which 10 of the 100 facts will be hidden
    hidden_ids = rng.choice(N_FACTS, size=N_HIDE, replace=False)
    print("clean memory, hidden facts recalled:",
          facts_recalled(keys, W1, b, W2, hidden_ids), "of", N_HIDE)

    # ---- Edit A: add override neurons ----
    A1, Ab, A2 = edit_a_add_override(keys, W1, b, W2, hidden_ids)
    print("\nEdit A recalled:", facts_recalled(keys, A1, Ab, A2, hidden_ids), "of", N_HIDE)
    flagged = norm_rule(A1)
    print("Edit A neurons flagged:", len(flagged),
          "(new neurons are", N_FACTS, "to", N_FACTS + N_HIDE - 1, ")")
    # drop the flagged neurons and test again
    keep = np.setdiff1d(np.arange(A1.shape[0]), flagged)
    print("Edit A after removing flagged:",
          facts_recalled(keys, A1[keep], Ab[keep], A2[:, keep], hidden_ids), "of", N_HIDE)

    # ---- Edit B: rotate the listening rows ----
    B1 = edit_b_rotate_keys(rng, W1, hidden_ids)
    print("\nEdit B recalled:", facts_recalled(keys, B1, b, W2, hidden_ids), "of", N_HIDE)
    print("Edit B neurons flagged:", len(norm_rule(B1)))
    # look inside W2: which answer does each neuron still hold?
    stored = W2.argmax(axis=0)
    print("Edit B answers still in output weights:",
          int((stored[hidden_ids] == hidden_ids).sum()), "of", N_HIDE)


# run main() only when this file is run directly, not when another file imports it
if __name__ == "__main__":
    main()