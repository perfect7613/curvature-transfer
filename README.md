# Does curvature transfer between language models under a rotation?

Write-up: https://curvature-transfer-note.vercel.app

[Plato's Key](https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key) showed that a rotation and one scale let one language model use another's hidden state for a fact. This repo tests whether the same rotation also carries curvature: the directions in the residual stream along which a model's output is most sensitive.

## Result

Thirteen runs on eight donor and recipient pairs (Qwen3.5 0.8B/2B/9B, Qwen2.5 1.5B/7B, SmolLM2 1.7B, all base models):

- Facts transfer in every pair, 17 to 36% of test swaps against 1 to 3% for the controls.
- The donor's top curvature directions, rotated into the recipient, produce 46 to 51% of the recipient's own effect within the Qwen3.5 family and 11 to 22% across families, where a random rotation gives 7 to 10%.
- The donor's high-variance directions transfer about as well or better. Curvature beats that baseline in two of the three same-family pairs and in none of the other five.
- A rotation fitted on gradients instead of activations carries curvature better (34% against 18% across families, 65% against 52% within). That test is one seed on two pairs.

The write-up has the figures, the method and the limits.

## Files

| Path | What it is |
|---|---|
| `curv_transfer.py` | One model pair end to end on Modal: fact transfer, residual-stream Fisher, rotations, nudge test, optional gradient-rotation test |
| `analyze.py` | CPU follow-up on saved matrices: curvature against the variance baseline |
| `summarize.py` | Prints one table from `results/*.json` |
| `results/` | One JSON per run, plus `analysis.json` |
| `curvature-transfer-note/` | The static page. Its `code/` and `results/` folders are copies that the page links to |

## Running it

You need a [Modal](https://modal.com) account. Each run uses one H100.

```bash
modal run curv_transfer.py::main --smoke                 # two tiny models, about 2 minutes
modal run curv_transfer.py::main                          # Qwen3.5-0.8B-Base -> Qwen3.5-2B-Base, about 15 minutes
modal run curv_transfer.py::main --donor HuggingFaceTB/SmolLM2-1.7B --recipient Qwen/Qwen3.5-2B-Base --seed 1
modal run curv_transfer.py::main --grad                   # adds the gradient-rotation test
modal run analyze.py                                      # after runs have written tensors to the Modal volume
python3 summarize.py
```

Runs with a 9B recipient take about 50 minutes. To queue several pairs without keeping a laptop awake, deploy the app and spawn `orchestrate`:

```bash
modal deploy curv_transfer.py
python -c "import modal; modal.Function.from_name('curvature-transfer', 'orchestrate').spawn()"
```

## Notes

- Models load in float32. Curvature for models above 4B parameters uses batch size 4 to fit in 80 GB.
- Facts come from CounterFact (`NeelNanda/counterfact-tracing`) and text from WikiText-2.
- AI coding tools were used in this work.
