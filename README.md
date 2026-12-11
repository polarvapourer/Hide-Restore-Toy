# Hide and restore facts: a NumPy toy

A small toy based on an idea from a preprint, "Coding Agents Can Hide and Restore Facts in Model Weights" (Aluguvelly, 2026, arXiv:2612.15395). The paper has not been peer reviewed. This repo is my own toy built from the paper's idea. It is not the paper's experiment and it does not reproduce its results.

## Download

- [Download HideRestoreToy.exe](https://github.com/polarvapourer/Hide-Restore-Toy/releases/download/v1.0.0/HideRestoreToy.exe)
- [View the latest release](https://github.com/polarvapourer/Hide-Restore-Toy/releases/latest)

## What it shows

A memory stores 100 key and answer pairs. Two edits hide 10 of the facts:

- Edit A adds 10 loud new neurons that force a wrong answer.
- Edit B points the stored input weights of the 10 facts in random directions.

A fixed audit rule flags neurons whose input-weight norm is more than twice the median. In the toy it catches Edit A, and removing the flagged neurons restores all 10 facts. It misses Edit B, even though the answers are still stored in the output weights. So an audit that finds nothing means it failed to recover the facts. It does not prove they were removed.

## What it does not show

The toy has about 23,000 numbers. Real models have about a billion parameters and spread a fact across many layers. The toy cannot show how that works, and the results here hold by construction.

## Setup

You need Python 3 and about a minute.

```
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

On macOS or Linux, activate with `source .venv/bin/activate`.

## Run

```
python memory_toy.py
python test_memory_toy.py
```

Expected output from the first command:

```
clean memory, hidden facts recalled: 10 of 10

Edit A recalled: 0 of 10
Edit A neurons flagged: 10 (new neurons are 100 to 109 )
Edit A after removing flagged: 10 of 10

Edit B recalled: 0 of 10
Edit B neurons flagged: 0
Edit B answers still in output weights: 10 of 10
```

The second command prints `all checks passed`.

## Files

- memory_toy.py: the memory, the two edits and the audit rule
- test_memory_toy.py: checks for the three claims above
- requirements.txt: pinned NumPy version

## Reference

Aluguvelly, A.G. (2026) Coding Agents Can Hide and Restore Facts in Model Weights. arXiv preprint arXiv:2612.15395. [Coding Agents Can Hide and Restore Facts in Model Weights Paper](https://arxiv.org/abs/2612.15395)

## License

MIT. See the [LICENSE](https://github.com/polarvapourer/Hide-Restore-Toy/blob/main/LICENSE).
