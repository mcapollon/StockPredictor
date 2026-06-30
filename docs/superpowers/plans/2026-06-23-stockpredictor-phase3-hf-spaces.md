# StockPredictor Phase 3 (final) — Hugging Face Spaces Deploy Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Deploy the trained model as a public, free **Hugging Face Gradio Space** — a browser UI where you pick a symbol and get a next-day BUY / NO-SIGNAL with the ensemble probability.

**Architecture:** A self-contained `deploy/` folder forms the Space: a Gradio `app.py` that loads the lightweight joblib `StockEnsembleModel` plus a bundled copy of the `stockpred` package and a trimmed `sample_bars.csv` (recent bars per symbol). No MLflow at serve time — keeps the free-tier image small and cold-starts fast. Build the heavy/derived assets with an `export-space` CLI step, then upload the folder to HF via `huggingface_hub`.

**Tech Stack:** Phase 1/2 stack (serving side: pandas, numpy, scikit-learn, xgboost, joblib) + `gradio`, `huggingface_hub`. No credit card; free HuggingFace account + token only.

**Why this replaces Azure:** see spec §11. No-card constraint → Azure blocked. HF Spaces is free, ML-native, gives a real public URL. MLflow tracking/registry remain local (Phase 2).

**Prerequisite (user):** a free HuggingFace account ([huggingface.co/join](https://huggingface.co/join)) and a **write** access token ([huggingface.co/settings/tokens](https://huggingface.co/settings/tokens)). Needed only at the final upload step.

**Exit gate:** `python deploy/app.py` launches the Gradio UI locally and returns a valid signal for a picked symbol; then the Space is uploaded and loads on HF.

---

## File Structure

| File | Change | Responsibility |
|------|--------|----------------|
| `pyproject.toml` | Modify | Add `deploy` optional deps: `gradio`, `huggingface_hub` |
| `src/stockpred/spaceutils.py` | Create | `export_sample_bars` + `build_space_assets` (assemble the Space folder) |
| `src/stockpred/__main__.py` | Modify | Add `export-space` CLI subcommand |
| `deploy/app.py` | Create | Gradio app: load assets, predict-by-symbol, UI |
| `deploy/requirements.txt` | Create | Space runtime deps (no mlflow) |
| `deploy/README.md` | Create | HF Space config (YAML header) |
| `.gitignore` | Modify | Ignore generated Space assets (`deploy/stockpred/`, `deploy/ensemble.joblib`, `deploy/sample_bars.csv`) |
| `tests/test_spaceutils.py` | Create | sample-bars trim + asset-assembly contract |
| `tests/test_app.py` | Create | `app.predict` returns a valid signal string |
| `README.md` | Modify | Deploy instructions |

---

## Task 1: Add deploy dependencies

**Files:**
- Modify: `pyproject.toml`

- [ ] **Step 1: Add a `deploy` optional-dependency group**

In `pyproject.toml`, change the `[project.optional-dependencies]` block:

```toml
[project.optional-dependencies]
dev = ["pytest>=8.0"]
deploy = ["gradio>=4.0", "huggingface_hub>=0.24"]
```

- [ ] **Step 2: Install + verify**

Run: `uv sync --extra dev --extra deploy`
Then: `uv run python -c "import gradio, huggingface_hub; print('gradio', gradio.__version__)"`
Expected: prints a Gradio version.

- [ ] **Step 3: Commit**

```bash
git add pyproject.toml uv.lock
git commit -m "chore: add gradio + huggingface_hub deploy deps"
```

---

## Task 2: Space asset utilities (`spaceutils.py`)

**Files:**
- Create: `src/stockpred/spaceutils.py`
- Test: `tests/test_spaceutils.py`

- [ ] **Step 1: Write the failing test `tests/test_spaceutils.py`**

```python
from stockpred.data import load_data
from stockpred.spaceutils import export_sample_bars, build_space_assets


def test_export_sample_bars_keeps_last_n_per_symbol(sample_csv):
    df = load_data(sample_csv)
    out = export_sample_bars(df, n_per_symbol=100)
    counts = out.groupby("symbol").size()
    assert (counts == 100).all()
    assert set(out["symbol"].unique()) == set(df["symbol"].unique())


def test_build_space_assets_creates_folder(sample_csv, tmp_path):
    # a stand-in model file (build copies, does not load it)
    model_path = tmp_path / "ensemble.joblib"
    model_path.write_bytes(b"PLACEHOLDER")

    out = tmp_path / "deploy"
    package_dir = "src/stockpred"
    build_space_assets(out, model_path=model_path, data_path=str(sample_csv),
                        package_dir=package_dir)

    assert (out / "ensemble.joblib").exists()
    assert (out / "stockpred" / "model.py").exists()
    assert (out / "stockpred" / "features.py").exists()
    assert (out / "sample_bars.csv").exists()
    # sample csv has the trimmed bars
    import pandas as pd
    s = pd.read_csv(out / "sample_bars.csv")
    assert {"symbol", "date", "adj_close"} <= set(s.columns)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_spaceutils.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'stockpred.spaceutils'`.

- [ ] **Step 3: Implement `src/stockpred/spaceutils.py`**

```python
import shutil
from pathlib import Path
import pandas as pd

from .data import load_data


def export_sample_bars(df: pd.DataFrame, n_per_symbol: int = 100) -> pd.DataFrame:
    """Keep the last N bars per symbol — enough lookback for the feature pipeline."""
    return df.groupby("symbol", group_keys=False).tail(n_per_symbol)


def build_space_assets(out_dir, model_path, data_path: str,
                       package_dir: str = "src/stockpred",
                       n_per_symbol: int = 100) -> Path:
    """Assemble the Hugging Face Space folder: the model, a copy of the stockpred
    package, and a trimmed sample-bars CSV."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    shutil.copy(model_path, out / "ensemble.joblib")

    pkg_dst = out / "stockpred"
    if pkg_dst.exists():
        shutil.rmtree(pkg_dst)
    shutil.copytree(package_dir, pkg_dst, ignore=shutil.ignore_patterns("__pycache__"))

    df = load_data(data_path)
    sample = export_sample_bars(df, n_per_symbol=n_per_symbol)
    sample.to_csv(out / "sample_bars.csv", index=False)
    return out
```

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/test_spaceutils.py -v`
Expected: PASS (2 passed).

- [ ] **Step 5: Commit**

```bash
git add src/stockpred/spaceutils.py tests/test_spaceutils.py
git commit -m "feat: add HF Space asset builder (model + package + sample bars)"
```

---

## Task 3: The Gradio app (`deploy/app.py`)

Structured so importing it has **no side effects** (assets load only under `__main__`), making the predict logic unit-testable.

**Files:**
- Create: `deploy/app.py`
- Test: `tests/test_app.py`

- [ ] **Step 1: Write the failing test `tests/test_app.py`**

```python
import importlib.util
from pathlib import Path

import joblib
from stockpred.data import load_data
from stockpred.features import build_features, add_targets, split_by_cutoff
from stockpred.model import StockEnsembleModel
from stockpred.spaceutils import export_sample_bars


def _load_app_module():
    path = Path("deploy/app.py").resolve()
    spec = importlib.util.spec_from_file_location("space_app", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_predict_symbol_returns_signal_string(sample_csv, tmp_path):
    # build a real model + sample bars
    df = load_data(sample_csv)
    feats, cols = build_features(df)
    feats = add_targets(feats)
    feats = feats.dropna(subset=cols + ["target_1d"])
    train, _ = split_by_cutoff(feats, "2017-09-01")
    model = StockEnsembleModel(feature_cols=cols, random_state=42).fit(train, "target_1d")
    model_path = tmp_path / "ensemble.joblib"
    joblib.dump(model, model_path)
    sample_path = tmp_path / "sample_bars.csv"
    export_sample_bars(df, 100).to_csv(sample_path, index=False)

    app = _load_app_module()
    mdl, sample = app.load_assets(model_path, sample_path)
    predict = app.make_predict_fn(mdl, sample)

    msg = predict("AAA")
    assert isinstance(msg, str)
    assert ("BUY" in msg) or ("NO SIGNAL" in msg)
    assert "prob" in msg
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_app.py -v`
Expected: FAIL (`FileNotFoundError` for `deploy/app.py`, or import error).

- [ ] **Step 3: Implement `deploy/app.py`**

```python
import os
import joblib
import pandas as pd
import gradio as gr

ASSET_DIR = os.path.dirname(os.path.abspath(__file__))


def load_assets(model_path, sample_path):
    model = joblib.load(model_path)
    sample = pd.read_csv(sample_path)
    sample["date"] = pd.to_datetime(sample["date"])
    return model, sample


def make_predict_fn(model, sample):
    def predict_symbol(symbol):
        bars = sample[sample["symbol"] == symbol]
        if len(bars) < 60:
            return f"Not enough data for {symbol} (need >=60 bars)."
        res = model.predict_from_raw_bars(bars)
        label = "🟢 BUY" if res["signal"] == 1 else "⚪ NO SIGNAL"
        return f"{label}  —  ensemble prob {res['ensemble_prob']:.3f}"
    return predict_symbol


def build_demo(predict_fn, symbols):
    with gr.Blocks(title="Stock Direction Predictor") as demo:
        gr.Markdown(
            "# 📈 Stock Direction Predictor\n"
            "Pick a symbol to get a next-day direction signal from an RF+GBM+XGB ensemble.\n\n"
            "**Not financial advice.** Daily direction is ~coin-flip; this is a learning demo."
        )
        symbol = gr.Dropdown(choices=symbols, label="Symbol", value=symbols[0])
        out = gr.Textbox(label="Next-day signal")
        gr.Button("Predict").click(predict_fn, inputs=symbol, outputs=out)
    return demo


if __name__ == "__main__":
    model, sample = load_assets(
        os.path.join(ASSET_DIR, "ensemble.joblib"),
        os.path.join(ASSET_DIR, "sample_bars.csv"),
    )
    predict_fn = make_predict_fn(model, sample)
    symbols = sorted(sample["symbol"].unique().tolist())
    build_demo(predict_fn, symbols).launch(server_name="0.0.0.0", server_port=7860)
```

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/test_app.py -v`
Expected: PASS (1 passed). ~10s (fits a model).

- [ ] **Step 5: Commit**

```bash
git add deploy/app.py tests/test_app.py
git commit -m "feat: add Gradio app for the HF Space (predict by symbol)"
```

---

## Task 4: `export-space` CLI subcommand

**Files:**
- Modify: `src/stockpred/__main__.py`
- Test: `tests/test_cli.py` (append)

- [ ] **Step 1: Append a failing test to `tests/test_cli.py`**

```python
def test_cli_export_space_help_lists_subcommand():
    import subprocess, sys
    out = subprocess.run(
        [sys.executable, "-m", "stockpred", "--help"],
        capture_output=True, text=True,
    )
    assert "export-space" in out.stdout
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_cli.py::test_cli_export_space_help_lists_subcommand -v`
Expected: FAIL (assertion — `export-space` not in help).

- [ ] **Step 3: Add the subcommand to `src/stockpred/__main__.py`**

After the `p_track` block, add:

```python
    p_export = sub.add_parser("export-space", help="Assemble the Hugging Face Space folder")
    p_export.add_argument("--config", default="config.yaml")
    p_export.add_argument("--out", default="deploy")
    p_export.add_argument("--package-dir", default="src/stockpred")
```

After the `track` command branch, add:

```python
    elif args.command == "export-space":
        from .spaceutils import build_space_assets
        out = build_space_assets(
            args.out,
            model_path=model_dir / "ensemble.joblib",
            data_path=cfg.data_path,
            package_dir=args.package_dir,
        )
        print(f"Space assets written to {out}/ (ensemble.joblib, stockpred/, sample_bars.csv)")
```

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/test_cli.py -v`
Expected: PASS (both CLI tests).

- [ ] **Step 5: Commit**

```bash
git add src/stockpred/__main__.py tests/test_cli.py
git commit -m "feat: add export-space CLI subcommand"
```

---

## Task 5: Space config files + gitignore

**Files:**
- Create: `deploy/requirements.txt`
- Create: `deploy/README.md`
- Modify: `.gitignore`

- [ ] **Step 1: Create `deploy/requirements.txt`** (serve-time deps — no mlflow)

```
gradio>=4.0
pandas>=2.2
numpy>=1.26
scikit-learn>=1.5
xgboost>=2.1
joblib>=1.4
```

- [ ] **Step 2: Create `deploy/README.md`** (HF Space config header)

```markdown
---
title: Stock Direction Predictor
emoji: 📈
colorFrom: blue
colorTo: green
sdk: gradio
app_file: app.py
pinned: false
---

# Stock Direction Predictor

Learning demo: an RF+GBM+XGB ensemble predicts next-day price direction for a set of symbols.

**Not financial advice.** Daily direction is near coin-flip; this exists to demonstrate a
reproducible ML pipeline (uv + MLflow) deployed as a public app — not to make money.
```

- [ ] **Step 3: Add generated Space assets to `.gitignore`**

Under the trained-model section, add:

```
# Generated Hugging Face Space assets (built by `export-space`, uploaded to HF directly)
deploy/stockpred/
deploy/ensemble.joblib
deploy/sample_bars.csv
```

- [ ] **Step 4: Verify the app still imports cleanly**

Run: `uv run python -c "import importlib.util, pathlib; s=importlib.util.spec_from_file_location('a', pathlib.Path('deploy/app.py').resolve()); m=importlib.util.module_from_spec(s); s.loader.exec_module(m); print('ok', hasattr(m, 'make_predict_fn'))"`
Expected: prints `ok True`.

- [ ] **Step 5: Commit**

```bash
git add deploy/requirements.txt deploy/README.md .gitignore
git commit -m "feat: add HF Space config files"
```

---

## Task 6: Build, run locally, deploy (exit gate)

**Files:**
- Modify: `README.md`

- [ ] **Step 1: Full test suite**

Run: `uv run pytest -q`
Expected: ALL pass.

- [ ] **Step 2: Ensure a trained model exists, then build the Space assets**

Run (train if `models/ensemble.joblib` is absent):
```bash
uv run python -m stockpred train --config config.yaml
uv run python -m stockpred export-space --config config.yaml --out deploy
```
Expected: `deploy/` now contains `ensemble.joblib`, `stockpred/`, `sample_bars.csv`.

- [ ] **Step 3: Run the Gradio app locally and verify a prediction**

Run (headless check — does not need a browser):
```bash
uv run python -c "
import importlib.util, pathlib
s = importlib.util.spec_from_file_location('a', pathlib.Path('deploy/app.py').resolve())
m = importlib.util.module_from_spec(s); s.loader.exec_module(m)
model, sample = m.load_assets('deploy/ensemble.joblib', 'deploy/sample_bars.csv')
fn = m.make_predict_fn(model, sample)
sym = sorted(sample['symbol'].unique())[0]
print(sym, '->', fn(sym))
"
```
Expected: prints e.g. `AAON -> ⚪ NO SIGNAL — ensemble prob 0.4x`.

Optional interactive check: `uv run python deploy/app.py` then open http://127.0.0.1:7860.

- [ ] **Step 4: Deploy to Hugging Face** (needs the free account + write token)

```bash
uv run huggingface-cli login   # paste your write token
uv run python -c "
from huggingface_hub import create_repo, upload_folder
repo_id = 'YOUR_USERNAME/stock-direction-predictor'
create_repo(repo_id, repo_type='space', space_sdk='gradio', exist_ok=True)
upload_folder(folder_path='deploy', repo_id=repo_id, repo_type='space')
print('Deployed:', f'https://huggingface.co/spaces/{repo_id}')
"
```
Expected: prints the Space URL. HF builds it (a few minutes); the UI then loads at that URL.
(Replace `YOUR_USERNAME`. The 133 MB `ensemble.joblib` uploads via the Hub's large-file handling.)

- [ ] **Step 5: Update `README.md`** — add before `## Roadmap`:

```markdown
## Deploy: Hugging Face Space (Phase 3)

Build the Space assets (trained model + package + recent bars), then run locally:

```bash
uv run python -m stockpred train --config config.yaml      # if not already trained
uv run python -m stockpred export-space --out deploy
uv run python deploy/app.py     # http://127.0.0.1:7860
```

Deploy to a free public Space (needs a HuggingFace account + write token):

```bash
uv run huggingface-cli login
uv run python -c "from huggingface_hub import create_repo, upload_folder; \
repo='YOUR_USERNAME/stock-direction-predictor'; \
create_repo(repo, repo_type='space', space_sdk='gradio', exist_ok=True); \
upload_folder(folder_path='deploy', repo_id=repo, repo_type='space')"
```
```

And update the Roadmap: mark Phase 3 done and note Azure was swapped for HF Spaces (no credit card).

- [ ] **Step 6: Commit**

```bash
git add README.md
git commit -m "docs: document Hugging Face Space deployment"
```

---

## Self-Review Notes

- **Spec coverage (§11 pivot):** Gradio UI Space → Tasks 3,5; lightweight joblib serving (no mlflow) → Task 3; bundled `stockpred` + trimmed `sample_bars.csv` → Tasks 2,4; public deploy via `huggingface_hub` → Task 6; free, no-card prerequisite → plan header + Task 6. Old Azure P3/P4 (tracking-URI swap, managed endpoint) intentionally dropped.
- **Placeholder scan:** none — every code/test step is complete. `YOUR_USERNAME` is an explicit user-substitution token in a shell command, not a code placeholder.
- **Type consistency:** `export_sample_bars(df, n_per_symbol)` and `build_space_assets(out_dir, model_path, data_path, package_dir, n_per_symbol)` (Task 2) used identically by the CLI (Task 4) and tests; `load_assets(model_path, sample_path) -> (model, sample)` and `make_predict_fn(model, sample) -> fn` (Task 3) used by the test and `__main__`; `predict_from_raw_bars` returns `{symbol, signal, ensemble_prob}` (Phase 1) consumed in `make_predict_fn`.
- **Free-tier note:** the 133 MB model loads fine on the free CPU Space; if cold starts feel slow, a later iteration can shrink the RandomForest (fewer/shallower trees) — out of scope here.
