# Reproduce the screening analysis

The [independent record review](../reports/reviews/record-verification.md) checks the [frozen study snapshot](https://github.com/BurnyCoder/faster-grokking-of-modular-addition-in-toy-transformer/tree/6e787db2fc44dc035f4628dce78a4bab738daaf8). Use the current revision for corrected reporting and future experiments. Keep the original result, log and checkpoint files unchanged.

## CPU installation and verification

Install Git and [uv](https://docs.astral.sh/uv/getting-started/installation/). Start at the repository root. The [installer](../scripts/setup_cpu.py) reads the project lock, uses the corresponding CPU PyTorch wheel, checks dependencies, and leaves the CUDA training environment alone. The following PowerShell sequence was developed for Windows x86-64. On Linux use `.venv-audit/bin/python` and export the same environment variables. Other platforms have not been verified.

```powershell
uv run --no-project --python 3.12 scripts/setup_cpu.py
$py = ".venv-audit\Scripts\python.exe"
$env:CUDA_VISIBLE_DEVICES = "-1"
$env:FASTGROK_DEVICE = "cpu"
$env:OMP_NUM_THREADS = "4"
$env:MKL_NUM_THREADS = "4"
$env:MPLBACKEND = "Agg"
$env:PYTHONUTF8 = "1"
& $py -m pytest -q
& $py scripts/regenerate_all.py
```

The build regenerates the screening tables, curves, website data, images, animation, printable poster, paper and summary. It uses installed Chrome or Edge on Windows. If neither is installed, use `& $py -m playwright install chromium` first. Use `--skip-browser` to reuse the existing screenshots or `--tables-only` to skip all image rendering, browser checks and the paper. New source data must be reviewed before updating the comparison identities. The frozen publication assumes the current screening records. It deliberately stops on conflicting summaries or ambiguous groups. The archived time counters and hardware samples are observations from prior runs.

## Reproduce the January 2027 audit

The [independent review](../reports/reviews/2027-01-01-independent.md) uses the
[fixed selection](../results/2027-01-01/selection.json). Its
[per-run results](../reports/generated/january.md) separate a terminal check
from evidence of sustained performance. Rebuild the publication with the
command above. That command recomputes every history from the stage JSON and
logs and verifies the tracked January ledger without running inference.

Use the CPU environment above for the optional independent scoring commands.
The first one downloads just the selected public subset from
[pinned Hub revisions](../reports/generated/hub.json). The second requires
all files in the manifest, including local controls. Both check tensor hashes,
metadata and split definitions. Outputs must be new paths.

```powershell
& $py scripts/january_scores.py --public --output build/january-public-recheck.json
& $py scripts/january_scores.py --output build/january-local-recheck.json
```

Compare by run ID against [scores.json](../results/2027-01-01/scores.json).
Require the exact counts, example decisions and labels. Compare numeric-logit
power shares with the [specified tolerance](../reports/january-protocol.md).
The one-layer controls without public weights are the matched no-clip GO-MUON,
the nearby Muon setting and both Harmonic exponents. Anyone can check their
saved results and logs. A clone alone cannot reproduce those four forward passes.
The selected one-layer Muon **baseline** itself lacks saved weights even locally.
Its history is included in the comparison.

The [reconstruction script](../scripts/january.py) writes the derived
[history ledger](../results/2027-01-01/histories.json) when run directly.
Retain the checked-in ledger and original stage histories when investigating
new measurements. The two observed thresholds are calculated before rounding.
The full tests independently reconstruct the ordered partitions and example
answers, including the random-label control and permutation order.

## Selective check of the Harmonic controls

The [record check plan](../reports/record-check-plan.md) restricts new model evaluation to unresolved questions. The two retained Harmonic checkpoints allow a comparison of the historical distance calculation with direct distances on the same hidden vectors. With both local weights and their metadata present, run `& $py scripts/recheck_harmonic.py --output build/harmonic.json` once. Choose a new output file on subsequent runs. This checks terminal decisions only.

## Check the published model cards without inference

The [publication test](../tests/test_publication.py) rebuilds each public card from its original stage JSON and checks the UTF-8 bytes against the SHA-256 digest of the published README. The [manifest](../reports/generated/hub.json) records the Hub revision, card digest and separate checkpoint digest. Run `& $py scripts/audit_hub.py --check` to verify these against the live collection and compare the raw results, metadata and evaluation histories. This may download missing files. It does not evaluate the models.

## Optional full rechecks of public or local models

```powershell
& $py scripts/check_endpoints.py --public
& $py scripts/check_fourier.py --public
```

The [Hub manifest](../reports/generated/hub.json) pins one model revision and weight digest per public result. The first command downloads those weights to the ignored local cache, reconstructs all splits, checks sample labels and writes a new CPU measurement to `build/public-check.json`. Compare the per-run correct counts with [the audit evidence](../results/audit/endpoints.json). The larger local set includes additional unpublished checkpoints. To check a local copy use `checkpoints/<stage>/<run_id>.pt` and its matching `.meta.json` then run the same command without `--public`. It writes to `build/local-check.json`. The tracked endpoint measurements stay unchanged. Missing private files do not affect curve reconstruction. The [Hub comparison](../scripts/audit_hub.py) leaves the remote models unchanged by default and refreshes the local manifest. Use `--check` to compare the live cards, revisions, metadata and weights without rewriting the manifest.

The second command independently sums model logits by modular sum and reconstructs every Fourier prefix. Compare `build/public-fourier.json` with the corresponding entries in [fourier.json](../results/audit/fourier.json). The [checkpoint ledger](../reports/generated/endpoints.md) identifies every eligible model. The default `scripts/check_fourier.py` requires all locally retained addition checkpoints listed in the endpoint evidence and writes `build/local-fourier.json`. Current Harmonic checks use direct distances to reduce cancellation. Both full checks leave archived evidence unchanged. Neither command retrains a model.

The historical [failed SGD record](../results/stage3/S3-00_base_orthograd_sgd_lr0.1_mom0.9_s101.json) contains nonstandard NaN tokens. Use the [strict JSON index](data/audit.json) for downstream tools. Preserve the original file for provenance. New nonfinite runs exit with an error and write diagnostics under `<results_dir>/failed_attempts/<stage>/`. The stage runner can finish independent settings before returning nonzero.

## Explore and monitor

Open [the static explorer](index.html) directly in a browser or use [GitHub Pages](https://burnycoder.github.io/faster-grokking-of-modular-addition-in-toy-transformer/). Select the task, track and seed, then compare curves and outputs. The published data contain historical runs. Live inference runs only on the local server.

```powershell
& $py -m uvicorn fastgrok.dashboard_server:app --host 127.0.0.1 --port 8777
```

Open [the dashboard](http://127.0.0.1:8777/) or [the replay](http://127.0.0.1:8777/?replay). For local inference, copy the matching `checkpoint.pt` and `checkpoint.meta.json` from the [same public model revision](https://huggingface.co/collections/BurnyCoder/faster-grokking-of-modular-addition-in-toy-transformers-6b353ef13619b5aadca30a77) into a directory under `checkpoints/`. Enter its path and operands. The inference panel reports weight loading, class scores and the exact label when applicable. S5 labels use lexicographic permutations, applying the left input first. Nonzero divisors are required for division.

## Plan a new experiment

Read the [registration](../reports/preregistration.md), [matrix](../reports/runs.md) and [technical differences](../reports/reviews/method-fidelity.md) before training. Each original result JSON contains its own complete `config` object. Copy just this object to an experiment file, choose a fresh run ID, specify the model variant and device, and change output directories so the original archive stays intact. The optional [environment template](../.env.example) lists environment settings. Set the device, precision and the three paths `train.results_dir`, `train.log_dir` and `train.checkpoint_dir` explicitly in the config. The [pipeline](../src/fastgrok/pipeline.py) does not merge the returned environment defaults into the supplied config. Do not commit credentials.

The single-run entry point is `python scripts/run_experiment.py --config experiment.json --dashboard-url http://127.0.0.1:8777`. The stage runner in [scripts/run_stage.py](../scripts/run_stage.py) encodes the development grids. Use `--output-root <versioned-directory>` for a new stage. New runs cannot write into the original `results/stage*/` folders or overwrite existing checkpoints. It skips existing IDs by default. Prospective runs now monitor the whole training split every update and execute the entire configured schedule unless they fail. The [monitoring report](../reports/reviews/monitoring-fidelity.md) documents how they differ from historical runs. A future confirmatory run needs a separately frozen manifest. Never use a partial historical run as evidence for the corrected measurement protocol. The new checkpoint stream state allows continuation tests on CPU. Older weights alone cannot restore the original minibatch sequence.

For a separate future CUDA environment use `uv sync --locked` in the ordinary project environment. This was not exercised during the CPU audit. Track the physical device, software versions, memory, random seeds, wall clocks and interrupted attempts. [PyTorch](https://docs.pytorch.org/docs/stable/notes/randomness.html) does not guarantee bitwise agreement across platforms.
