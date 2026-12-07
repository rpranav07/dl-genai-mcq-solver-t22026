# Smart MCQ Solver

Ranked multiple-choice question answering. Given a question and five options (A–E), the system predicts the **top-3 most likely answers in order**, optimised for **MAP@3**.

It combines three very different model families behind one interface and blends their probabilities with a validation-tuned weighted ensemble:

| # | Model | Idea |
|---|-------|------|
| 1 | **TF-IDF + Logistic Regression** | Each (question, option) pair is a binary example over word 1–3-grams; scores are renormalised per question |
| 2 | **BiLSTM + Attention** (from scratch) | Shared BiLSTM encodes `question <sep> option`, attention pooling, linear scorer, softmax over the 5 options |
| 3 | **RoBERTa-base** (fine-tuned) | HuggingFace `AutoModelForMultipleChoice`, mixed precision, linear warm-up schedule |

Built for the *Smart MCQ Solver Challenge* (IIT Madras, May–Aug 2026). The original exploratory notebook is preserved in [`notebooks/`](notebooks/01_original_kaggle_experiments.ipynb); this repository is its production-style refactor.

## Results

Validation set: 300 questions (stratified 15 % hold-out of the 2,000 training questions), taken from the original Kaggle notebook run.

| Model | Accuracy | Macro-F1 | **MAP@3** | Top-3 acc |
|-------|---------:|---------:|----------:|----------:|
| TF-IDF + LR | 0.9833 | 0.9822 | 0.9850 | 0.9867 |
| BiLSTM + Attention | 0.9900 | 0.9906 | 0.9950 | 1.0000 |
| RoBERTa-base | 0.9400 | 0.9395 | 0.9667 | 0.9967 |
| Ensemble (weights 0.2 / 0.2 / 0.6) | 1.0000 | 1.0000 | 1.0000 | 1.0000 |

Leaderboard MAP@3: _add your score here_

> **Read these numbers carefully.** See [Limitations](#limitations--honest-notes): the validation set is small, and the ensemble weights are tuned on the same 300 rows they are scored on, so the ensemble's 1.0 is optimistic and should not be read as expected test performance. Re-running this refactor can differ slightly from the table (see [Differences from the notebook](#differences-from-the-original-notebook)).

## Architecture

```mermaid
flowchart LR
    A[train.csv / test.csv] --> B[Load + validate]
    B --> C[Stratified split<br/>sorted by id]
    C --> D1[TF-IDF + LR]
    C --> D2[BiLSTM + Attention]
    C --> D3[RoBERTa]
    D1 --> E[val / test<br/>probabilities]
    D2 --> E
    D3 --> E
    E --> F[Weight search<br/>MAP@3, log-loss tie-break]
    F --> G[Blend -> top-3]
    G --> H[submission.csv]
    F --> I[ensemble.json]
    I --> J[Predictor API / CLI predict]
```

Every model implements the same four methods (`fit`, `predict_proba`, `save`, `load`) and consumes **raw** DataFrames, doing its own cleaning internally. That means a saved model can be reloaded and used on new data with no hidden notebook state, and adding a fourth model is one file plus one registry line.

## Project structure

```
smart-mcq-solver/
├── configs/default.yaml          # every hyper-parameter, in one place
├── src/smart_mcq/
│   ├── config.py                 # typed dataclass config, YAML + CLI overrides, strict keys
│   ├── constants.py
│   ├── data/                     # loading + validation, cleaning, stratified split
│   ├── models/
│   │   ├── base.py               # BaseMCQModel interface
│   │   ├── tfidf_lr.py
│   │   ├── bilstm.py             # vocabulary, attention, network, trainer
│   │   ├── roberta.py
│   │   └── torch_utils.py        # EarlyStopper
│   ├── metrics.py                # MAP@k, accuracy, macro-F1, log-loss
│   ├── ensemble.py               # blending + simplex weight search
│   ├── pipeline.py               # train -> ensemble -> submission orchestration
│   ├── inference.py              # Predictor: load artifacts, score new questions
│   ├── tracking.py               # optional Weights & Biases (no-op if absent)
│   ├── reporting.py              # comparison table + chart
│   └── cli.py                    # `smart-mcq` command
├── tests/                        # 37 tests, run offline on CPU in well under a minute
├── notebooks/                    # original Kaggle notebook
├── .github/workflows/ci.yml      # ruff + pytest
├── Dockerfile  Makefile  pyproject.toml
```

## Quickstart

### 1. Install

```bash
git clone https://github.com/<your-username>/smart-mcq-solver.git
cd smart-mcq-solver
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e ".[dev]"            # add ",tracking" for Weights & Biases
```

Use the [PyTorch selector](https://pytorch.org/get-started/locally/) first if you want a specific CUDA build.

### 2. Get the data

Download from the competition page (or via the Kaggle CLI) into `data/raw/`:

```bash
kaggle competitions download -c smart-mcq-solver-challenge -p data/raw --unzip
```

Expected files: `train.csv` (`id, prompt, A–E, answer`), `test.csv` (`id, prompt, A–E`), `sample_submission.csv`.

### 3. Run

```bash
smart-mcq run                                   # train all models -> ensemble -> submission
smart-mcq run -m tfidf bilstm                   # subset of models (no GPU needed)
smart-mcq train -m roberta                      # train/save one model
smart-mcq ensemble                              # re-fit weights from saved predictions
smart-mcq submit                                # re-write submission.csv
smart-mcq predict -i new_questions.csv -o out.csv
```

Override any config value without editing YAML:

```bash
smart-mcq run --set bilstm.epochs=3 --set roberta.batch_size=4 --set roberta.grad_accum_steps=2
smart-mcq run --set tracking.enabled=true       # needs WANDB_API_KEY in the environment
```

### 4. Outputs

```
artifacts/
├── models/{tfidf,bilstm,roberta}/     # reloadable model files
├── predictions/*_val_probs.npy        # aligned to the sorted validation ids
├── predictions/*_test_probs.npy
├── metrics/{model}.json  comparison.csv  comparison.png  weight_search.csv
├── ensemble.json                      # chosen strategy + weights + validation metrics
└── submissions/submission.csv         # id, top-3 letters (columns match sample_submission)
```

### Use it as a library

```python
from smart_mcq.inference import Predictor

predictor = Predictor.from_artifacts("artifacts")
predictor.predict_question(
    "Which planet is closest to the Sun?",
    ["Venus", "Mercury", "Earth", "Mars", "Jupiter"],
)
# [('B', 0.93), ('A', 0.03), ('C', 0.02)]    <- illustrative output
```

### Docker

```bash
docker build -t smart-mcq .
docker run --rm -v "$PWD/data:/app/data" -v "$PWD/artifacts:/app/artifacts" smart-mcq run --set device=cpu
```

## Design decisions

- **One interface, many models.** `BaseMCQModel` + a lazy registry keep the pipeline model-agnostic; `transformers` is only imported if RoBERTa is requested.
- **Config over constants.** All hyper-parameters live in YAML, are parsed into typed dataclasses, and unknown keys raise an error, so a typo like `bilstm.epohcs` fails immediately instead of being silently ignored.
- **Safe ensembling by construction.** The split is deterministic and sorted by `id`; saved validation ids are checked against the current split before blending, so mismatched rows can't be averaged by accident.
- **Honest model selection.** Best-epoch selection uses MAP@3 with validation loss as a tie-breaker (MAP@3 saturates at 1.0 on an easy validation set, so score alone can't discriminate epochs).
- **Reproducibility.** Seeds are reset before every model; the split is stratified and seeded.
- **Memory-conscious RoBERTa.** Mixed precision plus configurable gradient accumulation, so a small GPU can use `batch_size=2, grad_accum_steps=4` for the same effective batch.
- **Optional experiment tracking.** Weights & Biases is wrapped in a `Tracker` that becomes a no-op when disabled, missing or offline, so the pipeline never depends on it.
- **Tested offline.** The test suite includes an end-to-end run through all three models, using a locally built tiny RoBERTa and tokenizer, so CI needs no model downloads or GPU.

## Differences from the original notebook

The refactor intentionally changes a few things, so numbers may not reproduce exactly:

| Area | Notebook | This repo |
|------|----------|-----------|
| Epoch selection | best validation top-3 accuracy | best MAP@3, ties broken by validation loss |
| Ensemble weight grid | 6 hand-picked triples | full simplex grid (step 0.1, 66 combinations), log-loss tie-break |
| Best checkpoint | written to disk each improvement | kept in memory, saved once at the end |
| BiLSTM data | re-tokenised on every batch | encoded once up front |
| DataLoader workers | 2 | 0 (portable to Windows), configurable |

## Testing

```bash
make test        # pytest
make lint        # ruff
```

The tests cover MAP@3 against the competition's worked examples, deterministic stratified splitting, config validation, ensemble weight search, each model's train / save / load round-trip, and the full pipeline through to a correctly formatted submission.

## Limitations & honest notes

- **Small data.** 2,000 labelled questions; the validation split is 300. One question is 0.33 percentage points of accuracy, so differences between the top models are within noise.
- **Optimistic ensemble score.** Weights (and best epochs) are selected on the same validation set that reports the final number. A clean estimate needs nested cross-validation or a separate held-out split.
- **Very strong simple baseline.** TF-IDF + LR reaches about 98 % accuracy, which suggests the benchmark contains strong lexical cues. These results say little about general-purpose reasoning ability, and the models are unlikely to transfer to other MCQ datasets unchanged.
- **RoBERTa is under-trained** at 3 epochs on 1,700 examples; it trails the simpler models here and would likely improve with more epochs or a larger pretrained model.

## Roadmap

- [ ] K-fold cross-validation with out-of-fold ensemble weights
- [ ] Larger encoders (DeBERTa-v3) and LoRA fine-tuning of an instruction-tuned LLM
- [ ] Error analysis notebook (which question types fail?)
- [ ] Probability calibration (temperature scaling) before blending
- [ ] Gradio demo for single-question inference

## License

MIT. See [LICENSE](LICENSE).
