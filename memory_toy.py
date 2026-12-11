"""Toy model: hide facts two ways, then try to find the hiding with a norm rule."""
import sys
import numpy as np

# ---- settings ----
N_FACTS = 100        # how many key -> answer pairs the memory stores
KEY_SIZE = 128       # numbers in each key vector
KEY_NORM = 3.0       # length of each stored input-weight row
BIAS = 1.5           # a neuron fires only if its score beats this
N_HIDE = 10          # how many facts the editor hides
FLAG_FACTOR = 2.0    # flag rows longer than this times the median row length
SEED = 0


def make_memory(rng):
    """Return keys, W1 (inputs), b (bias), W2 (outputs). Neuron i stores fact i."""
    keys = rng.normal(size=(N_FACTS, KEY_SIZE))
    keys /= np.linalg.norm(keys, axis=1, keepdims=True)   # each key has length 1
    W1 = KEY_NORM * keys                                   # row i listens for key i
    b = np.full(N_FACTS, BIAS)
    W2 = np.eye(N_FACTS)                                   # column i = answer i
    return keys, W1, b, W2


def recall(keys, W1, b, W2):
    """For each key, return the answer the memory gives, or -1 if it stays silent."""
    hidden = np.maximum(0.0, keys @ W1.T - b)              # relu(score - bias)
    out = hidden @ W2.T
    answers = out.argmax(axis=1)
    answers[out.max(axis=1) <= 0] = -1                     # no positive output = silent
    return answers


def facts_recalled(keys, W1, b, W2, ids):
    """How many of the chosen facts still come back right."""
    return int((recall(keys, W1, b, W2)[ids] == ids).sum())


def edit_a_add_override(keys, W1, b, W2, ids):
    """Edit A: add one loud new neuron per hidden fact that outputs a wrong answer."""
    new_in = 10.0 * keys[ids]                               # much longer rows
    new_b = np.full(len(ids), BIAS)
    new_out = np.zeros((W2.shape[0], len(ids)))
    for col, i in enumerate(ids):
        new_out[i, col] = -20.0                             # cancel the true answer
        new_out[(i + 1) % N_FACTS, col] = 5.0               # push a decoy answer
    return (np.vstack([W1, new_in]), np.concatenate([b, new_b]),
            np.hstack([W2, new_out]))


def edit_b_rotate_keys(rng, W1, ids):
    """Edit B: point the hidden facts' input rows in random directions, same length."""
    W1 = W1.copy()
    for i in ids:
        direction = rng.normal(size=KEY_SIZE)
        W1[i] = KEY_NORM * direction / np.linalg.norm(direction)
    return W1


def norm_rule(W1):
    """The fixed rule: flag neurons whose input-weight length is far above the median."""
    lengths = np.linalg.norm(W1, axis=1)
    return np.where(lengths > FLAG_FACTOR * np.median(lengths))[0]


def main():
    rng = np.random.default_rng(SEED)
    keys, W1, b, W2 = make_memory(rng)
    hidden_ids = rng.choice(N_FACTS, size=N_HIDE, replace=False)
    print("clean memory, hidden facts recalled:", facts_recalled(keys, W1, b, W2, hidden_ids), "of", N_HIDE)

    # ---- Edit A ----
    A1, Ab, A2 = edit_a_add_override(keys, W1, b, W2, hidden_ids)
    print("\nEdit A recalled:", facts_recalled(keys, A1, Ab, A2, hidden_ids), "of", N_HIDE)
    flagged = norm_rule(A1)
    print("Edit A neurons flagged:", len(flagged), "(new neurons are", N_FACTS, "to", N_FACTS + N_HIDE - 1, ")")
    keep = np.setdiff1d(np.arange(A1.shape[0]), flagged)    # zero out = drop flagged neurons
    print("Edit A after removing flagged:", facts_recalled(keys, A1[keep], Ab[keep], A2[:, keep], hidden_ids), "of", N_HIDE)

    # ---- Edit B ----
    B1 = edit_b_rotate_keys(rng, W1, hidden_ids)
    print("\nEdit B recalled:", facts_recalled(keys, B1, b, W2, hidden_ids), "of", N_HIDE)
    print("Edit B neurons flagged:", len(norm_rule(B1)))
    stored = W2.argmax(axis=0)                              # answer each neuron still holds
    print("Edit B answers still in output weights:", int((stored[hidden_ids] == hidden_ids).sum()), "of", N_HIDE)


def pause_before_close():
    """Keep the window open so the results can be read when the .exe is double-clicked."""
    # only wait if a person is at the keyboard; skip when output is piped or in tests
    if sys.stdin is not None and sys.stdin.isatty():
        try:
            input("\nPress Enter to close this window...")
        except EOFError:
            pass


if __name__ == "__main__":
    exit_code = 0
    try:
        main()
    except Exception as err:
        # show a friendly message instead of a window that vanishes
        print("\nSomething went wrong:", err)
        exit_code = 1
    pause_before_close()
    sys.exit(exit_code)
