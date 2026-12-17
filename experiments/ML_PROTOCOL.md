# MNIST: Kolibrie and DeepProbLog

> **In this repository:** this document is the harness's reference for its requests, measurements and checks.
> Run the harness as the [top-level README](../README.md) describes: `python -m mnist_compare.cli ...` from this
> folder. `benchmark.py`, `pyproject.toml` and a desktop front end mentioned below are not included; the
> engine is found through `benchmark.local.json`, which points to `../kolibrie`.

This is an independent Python project with its own `pyproject.toml`. It trains and tests the **actual Kolibrie and DeepProbLog implementations** on the same MNIST pixels, then checks logical probabilities against an independent enumerated oracle. `benchmark.py` is the Python entry point. The small Rust adapter lives in `kolibrie/examples/sparql_syntax/ml_train/mnist_compare.rs` and links the existing workspace libraries. It runs Kolibrie programs: `MODEL` / `NEURAL RELATION` / `TRAIN NEURAL RELATION` and `ML.PREDICT ... OUTPUT ?digit DISTRIBUTION` for recognition, and the reference `RULE ... PROB(combination=sdd)` program (`mnist_program.rs`) for reasoning. The former Rust-built rules remain only as a differential oracle.

The Python project (`mnist_deepproblog`) and Kolibrie's Rust repository are separate folders. The benchmark can live anywhere: `benchmark.local.json` points to the Rust repository, and `KOLIBRIE_REPO` overrides that setting. Dataset and result paths are relative to the benchmark's working directory.

The initial experiment uses digit labels for training and evaluates addition and category reasoning afterwards. **It does not train from addition-only labels.** That is a separate experiment, described below, and should not be conflated with this one.

## What to compare

| Question | Measurements implemented |
|---|---|
| Does it recognize digits? | Accuracy, macro F1 across all ten classes, recall and support per class, confusion matrix |
| Are its probabilities useful? | Negative log likelihood, multiclass Brier score (sum over classes), 15-bin expected calibration error, calibration bins |
| Can it combine uncertain predictions correctly? | Addition accuracy/NLL/Brier, even/prime/union classification, maximum deviation from exact enumeration |
| Does it preserve logical dependence? | Same image used twice, repeated premises, contradictory digit assignments, overlapping proofs |
| Does it withstand small input changes? | Identical Gaussian noise and two-pixel down/right shifts; accuracy drop |
| What does it cost? | Setup + training time, neural inference batch median/p95/throughput, cold/warm reasoning bundle latency, sampled worker RSS and CPU time |
| Are findings stable? | Multiple training seeds, mean/sample standard deviation, paired bootstrap accuracy intervals for fixed models |
| Can another machine repeat it? | Portable data/probability bundles, SHA-256 fingerprints, package versions, source and binary hashes, machine/thread metadata |

The matched-probability comparison is especially important: two equally correct reasoners can produce different predictions simply because their neural networks learned differently. It feeds both engines the **same** digit distributions and compares 25 answers per pair: 19 possible sums and six logical checks.

The semantic checks include:

- `P(even OR prime) = P(even) + P(prime) - P(digit=2)`.
- `P(even AND prime) = P(digit=2)`.
- `P(even AND even) = P(even)` for the same image.
- `P(digit=2 AND digit=3) = 0` for the same image.
- Addition of different image IDs uses independent digit choices.
- Addition of an image to itself has only even sums, with `P(sum=2d)=P(digit=d)`.

## Install

Use Python 3.10–3.12 and a Rust toolchain. Exact DeepProbLog inference uses ProbLog and PySDD; SWI-Prolog is not required for this experiment. Native Windows was tested with Python 3.12; Linux/WSL is also a supported project layout, but must be validated on that machine.

Build the Rust adapter once, **outside benchmark timing**, then create the Python environment in the separate project. In PowerShell, with your own two folders in place of the angle brackets:

```powershell
cargo build --manifest-path <Kolibrie repository>/Cargo.toml --release -p kolibrie --features ml --example mnist_compare
Set-Location <mnist_deepproblog folder>
python -m venv .venv
```

On another machine, set `KOLIBRIE_REPO` to that machine's Rust checkout, or create `benchmark.local.json` beside `pyproject.toml`:

```json
{"kolibrie_repo": "/absolute/path/to/Stream_Reasoning"}
```

The local configuration is git-ignored. Relative repository paths are resolved from this configuration file's directory. Without a configured path, the runner also supports discovering a Rust repository in its parent directories. Source fingerprints cover both the external Rust code and this Python project's actual installed sources.

Activate with `.venv\Scripts\Activate.ps1` in PowerShell, or `source .venv/bin/activate` on Linux/macOS, then:

```sh
python -m pip install -e ".[test]"
python benchmark.py --help
python -m pytest -q
```

DeepProbLog is pinned to 2.0.6. `constraints-tested.txt` records the primary versions used for local verification; optionally install with `pip install -e ".[test]" -c constraints-tested.txt`. It is a tested constraint set, **not a complete transitive lock file**. Use the same resolved environment for a controlled replication; the saved metadata identifies actual installed versions. CPU evaluation is forced even if PyTorch has CUDA support.

On this machine, the local `.venv` reuses the already installed PyTorch/TorchVision through `--system-site-packages` and installs DeepProbLog/test dependencies locally. The clean-environment instructions above provide stronger isolation on another machine. Recreate `.venv` after moving the project; virtual environments and editable-install paths should not be reused from the old location.

## Run

First check the reasoning engines without downloading MNIST:

```sh
python benchmark.py check --out runs/check
```

The stock DeepProbLog 2.0.6 arithmetic semiring uses an internal `1e-5` tolerance when treating terms as zero/one. The check includes probabilities below this threshold and can therefore report **FAIL** against the harness's stricter `1e-7` oracle tolerance. This is a recorded numerical finding, not an installation error. Raw answers are retained; the harness does not patch DeepProbLog or normalize its answers to hide discrepancies. Accuracy is still reported for a malformed distribution, but its NLL/Brier/calibration metrics are marked unavailable. A completed run with numerical mismatches writes its report and exits with code 2.

Prepare data once. This downloads MNIST only when `--download` is supplied:

```sh
python benchmark.py prepare --download --out data/mnist-300.json --train-count 300 --test-count 100 --pairs 20
python benchmark.py run --dataset data/mnist-300.json --out runs/baseline --seeds 0 1 2 --epochs 3
```

To use the existing example's IDX files instead:

```sh
python benchmark.py prepare --data-dir <Kolibrie repository>/kolibrie/examples/sparql_syntax/ml_train/mnist-dataset --out data/mnist-300.json
```

Both `train-images.idx3-ubyte` and `train-images-idx3-ubyte` naming conventions are accepted. Images must be the standard 28×28 MNIST IDX images. The training and test files remain separate. The selected indices, original file hashes, preprocessing, corruptions and image pairs are stored in the bundle. The loader rejects modified bundles rather than silently changing the experiment.

A short real-data smoke test:

```sh
python benchmark.py prepare --download --out data/smoke.json --train-count 30 --test-count 20 --pairs 4
python benchmark.py run --dataset data/smoke.json --out runs/smoke --seeds 0 --epochs 1 --repeats 1
```

Use a **new output directory** for each command; existing runs are not overwritten. A failed worker leaves its request and `worker.log` for diagnosis. `--timeout` sets the maximum seconds per worker. A logical mismatch returns nonzero and is recorded as a failed semantic check. Tiny smoke-test accuracies should not be interpreted as comparative evidence.

## Outputs

- `report.md`: readable aggregate comparison and robustness/latency tables.
- `run.json`: configuration, provenance, all metrics and paired comparisons.
- `seed-*/BACKEND/train/result.json`: raw per-image class distributions, internal timing samples, resource observations.
- `seed-*/BACKEND/train/digit_net.bin` (Kolibrie, published by the program after a successful run) or `model.pt` (PyTorch): trained weights.
- `seed-*/BACKEND/reason/request.json`: portable frozen-probability workload.
- `seed-*/BACKEND/reason/result.json`: actual engine answers, timings and oracle comparisons.
- `seed-*/shared-probabilities-deepproblog/`: DeepProbLog reasoning using the same probabilities as Kolibrie's reasoning run.

Data, downloaded dependencies, model weights and generated runs are git-ignored. The runner trains fresh models; it does not automatically load a preexisting `mnist_digit_model.bin` checkpoint. Changing training sizes/epochs is the supported way to evaluate learning curves.

## Different systems and different machines

For a software comparison, run **both backends on each machine** with the same bundle, configuration and thread count. Do not compare Kolibrie on a fast desktop to DeepProbLog on a slower laptop and attribute the difference to the software.

Copy `data/mnist-300.json` to the other machine unchanged, recreate the Python environment, configure that machine's `KOLIBRIE_REPO` or `benchmark.local.json`, and release-build the Rust adapter there. Run the same command with `--threads 1`. Do not copy a Windows executable to Linux. Use `--kolibrie-bin PATH` for a nonstandard target directory or an explicitly supplied executable.

If only one backend is available on a machine:

```sh
python benchmark.py run --backend kolibrie --dataset data/mnist-300.json --out runs/host-a --seeds 0 1 2
python benchmark.py run --backend deepproblog --dataset data/mnist-300.json --out runs/host-b --seeds 0 1 2
```

Transfer a saved `reason/request.json` and replay identical probabilities independently:

```sh
python benchmark.py reason --backend deepproblog --input runs/host-a/seed-0/kolibrie/reason/request.json --out runs/replay
```

Aggregate copied run manifests:

```sh
python benchmark.py report runs/host-a/run.json runs/host-b/run.json --out runs/comparison.md
```

Aggregation separates dataset/configuration, host, dependency/source environment, backend and Rust executable. Duplicate seeds in an identical group are rejected. Different hosts are displayed separately, with no pooled speed ranking. Matching seeds enable repeatability within a backend; Rust and PyTorch use different random streams, so equal seed numbers do **not** imply identical initial weights or minibatch order. Both use the 784→64→32→10 MLP, ReLU, softmax, float64 arithmetic, zero initial biases, uniform weights with bounds ±sqrt(2/fan-in), Adam and the same hyperparameters. Kolibrie's returned Candle tracking tensor is float32, but its native probabilities and manual backpropagation are float64.

## Timing boundaries and fairness

The controller runs backends sequentially in separate processes and alternates backend order across seeds. Set a fixed thread count, keep the machine idle and plugged in, and repeat runs if thermal/load effects are suspected.

- **Fit** is backend setup plus training. Kolibrie includes RDF population, program parsing and validation, SPARQL feature extraction, SDD lineage, neural training and artifact staging through TRAIN NEURAL RELATION in a program (`execute_program`). The loss is the mean over every supervised example of a batch, including examples with zero gradient. DeepProbLog includes tensor/query setup, exact grounding/compilation and neural training through its `TrainObject`. These are system pipelines, not isolated optimizer kernels. Both disable retained training-circuit caching.
- **Phases** (schema version 2): fit is split into data fetch, learning and other fit. Kolibrie data fetch is the RDF/SPARQL training-row query and row conversion inside `train_s`; DeepProbLog data fetch is training-image tensor construction inside `prepare_s`. Learning is each backend's epoch loop. Other fit is fit time minus these two phases. `inference_s` is absolute time per evaluation set, `reasoning_s` is the total for all reasoning bundles, and `end_to_end_s` runs from training worker launch through reasoning metrics, including worker startup, serialization and intervening evaluation, but excluding dataset acquisition, compilation and cross-backend comparisons. Version 1 manifests lack these fields; reports show them as unavailable.
- **Program phases** (schema version 3, Kolibrie only): `program_phases` records RDF population of the evaluation images (needed by ML.PREDICT, outside fit), program parsing, validation, training, the ML.PREDICT INPUT query, the program's own forward passes and snapshot publication, and per-pair medians of RULE-program inference, probability recovery and result publication. The reported probabilities come from the program's validated snapshot; the adapter checks that direct prediction with the same published artifact, rows and batching gives identical values (`syntax_vs_direct_max_abs_diff`). Rows carry `adapter_protocol`; reports never pool rows whose protocols differ.
- **Neural inference** uses batches and one untimed warm-up batch per condition. It includes extraction of portable class probabilities. The last batch may be smaller; latency is per batch, throughput uses the actual image count. It does not include logic or worker startup.
- **Cold reasoning** constructs a fresh two-image problem, compiles and evaluates all 25 answers. Kolibrie builds the asserted input (addition, parity and prime tables plus the pair) and executes the compiled RULE program once per pair over the frozen distributions: one joint SDD fixpoint, probability recovery and result publication, then answer preparation. Parsing the RULE program happens once per worker (`parse_s`). DeepProbLog uses equivalent Prolog rules and one query with a variable answer, sharing grounding and compilation across the bundle. A missing Kolibrie answer counts as zero only after successful inference with confirmed coverage of both images. This compares these adapter workloads, not identical internal work units.
- **Warm reasoning** is probability recovery from Kolibrie's retained SDD provenance for the prepared 25 answers, and DeepProbLog's arithmetic-circuit cache. Rereading Kolibrie's published `prob:value` annotations through SPARQL-star is a different operation, reported separately as `annotation_query`. Every Kolibrie pair is also checked against the retained Rust-built oracle within 1e-12 (`rust_oracle_max_abs_error`), outside the timers. DeepProbLog still performs cached query dispatch and its identity neural predicate. Thus warm numbers describe the exposed adapters; they are not a pure WMC-kernel comparison.
- Both reasoners receive fixed, already computed neural probabilities. Raw oracle enumeration is used only to verify results, never as a replacement for either backend.
- **Resources** are sampled every 10 ms over the worker process tree's entire lifetime, including imports/setup/serialization and any Python launcher. Summed RSS can count shared pages more than once and sampling can miss transient peaks; it is not allocator/GPU peak memory. CPU seconds may miss the final sampling interval.
- Compilation, MNIST download and model checkpoint writing are outside the reported fit/inference/reasoning phase timers. Overall worker wall time includes startup and I/O separately.

## Suggested experimental progression

1. Run `check` and the small real-image smoke test to establish correctness.
2. Use at least five seeds with the same data for a stronger baseline (`--seeds 0 1 2 3 4`). Increase held-out test size substantially beyond 100 before drawing accuracy conclusions.
3. Use `--sample-sizes 300 1000 3000` with a bundle containing 3,000 training images and a validation split. Measure sample efficiency at a fixed epoch limit, then separately with `--stopping budget --training-budget-s SECONDS`. Every subset trains from scratch; validation/test images and pairs stay fixed.
4. Inspect calibration and confusion matrices alongside accuracy. Noise and shift tests are stress tests; use a separately collected handwriting set before claiming real-world robustness.
5. Evaluate **weak supervision from digit sums** as a new protocol: train both using only addition labels, with matched pairs, then test digit and sum accuracy. That requires a two-neural-call training program and corresponding Kolibrie rule targets; it is not implemented by the current digit-supervised runner.
6. For reasoning scalability, add three/four-digit sums, larger shared-variable programs and explicit complexity budgets. Increasing `--pairs` here measures more independent two-digit problems, not deeper logical reasoning.

The paired bootstrap interval resamples test images for two fixed trained models. Seed standard deviation measures training variability. Do not treat them as the same uncertainty estimate, and do not tune on the held-out test set. Macro F1 includes absent classes as zero; inspect class supports, especially on tiny subsets. Addition pairs can reuse images and are not independent statistical trials; no naive pair-bootstrap confidence interval is reported.

## Achieved quality and stopping (schema version 4)

Prepare a **validation split from the training IDX files**, separately from the official test IDX files:

```sh
python -m mnist_compare.cli prepare --data-dir data --out data/quality.json --train-count 3000 --validation-count 500 --test-count 1000 --pairs 200
python -m mnist_compare.cli run --backend deepproblog --dataset data/quality.json --out runs/time-to-quality --stopping target --target-accuracy .90 --training-budget-s 600 --epochs 100 --seeds 0 1 2
python -m mnist_compare.cli run --backend deepproblog --dataset data/quality.json --out runs/fixed-budget --stopping budget --training-budget-s 60 --target-accuracy .90 --epochs 1000 --sample-sizes 300 1000 3000 --seeds 0 1 2
```

ML Lab exposes the same controls. Choose the target and budget **before** running comparisons. Use validation observations for hyperparameter tuning; never select targets, stopping points or hyperparameters from the test scores. The test labels are retained by the controller and are never sent to training workers. Validation images/labels are separate request fields, never appended to supervised training rows. The validation partition is reserved from the end of the seeded training permutation, so training prefixes are nested and validation remains fixed. Prepared CLI bundles now use dataset schema 2; schema 1 bundles still support legacy fixed-epoch runs, but cannot be used for target/budget stopping or sample sweeps.

- **Time to quality:** elapsed fit wall time at the first observed validation digit accuracy at or above the specified target. Validate the initialized model, every completed epoch and the final partial epoch. The measured time includes backend setup and validation inference, excludes worker startup/imports, dataset acquisition, test inference/reasoning and checkpoint writing. The cadence makes this an observed crossing time, not an interpolated crossing between checkpoints. Target mode stops at that observation; budget mode records the crossing and continues.
- **Fixed-budget quality:** final held-out digit accuracy, NLL, multiclass Brier score, 15-bin ECE and task success (exact digit-sum accuracy on the fixed test pairs). Budgets use fit wall time, including setup and validation. Stopping is cooperative at minibatch boundaries: an in-flight update or validation pass can overrun. Reports show requested budget, actual elapsed time and overrun rather than claiming an exact deadline. The epoch limit is a safety cap; `epoch_limit` before the budget expires is explicitly **not** a completed fixed-budget measurement.
- **Unreached targets:** `time_to_target_s: null`, `target_reached: false`, `censored: true`, the observation duration and stop reason are retained. A target first observed after the budget is also censored. Reports list every run and do not report a success-only mean that would hide failed convergence. Worker crashes/timeouts remain execution failures, not evidence that the quality target was met.
- **Sample efficiency:** `--sample-sizes` runs each engine/seed afresh on each nested prefix. Child manifests retain distinct experiment fingerprints, and sample counts stay separate in the desktop scorecard. The parent manifest references the child manifests using portable relative paths.
- **Trade-offs:** `report.md` and ML Lab show SVG quality-versus-inference-latency and quality-versus-sampled-RSS plots, plus quality-versus-labelled-examples plots. Every point is one seed. Pairwise Pareto lines and the joint quality/latency/memory frontier are descriptive, not significance tests. Runs whose reasoning misses the exact-oracle check (for example DeepProbLog snapping near-certain probabilities) are drawn as hollow markers and labelled in frontiers; they are not dropped, because digit accuracy, latency and memory do not depend on reasoning. Trade-offs use equal sample counts; sample plots share the same validation/test split, budget policy, host and source/dependency environment. Raw calibration, task metrics and validation checkpoints remain in `run.json`.

This adopts the time-to-specified-quality principle of [MLPerf Training](https://mlcommons.org/benchmarks/training/); this MNIST experiment is **not an MLPerf-compliant benchmark**.

### Adapter stopping extension

A controlled training request adds `training_control` (`version: 1`, `mode: epochs|target|budget`, optional `target_accuracy` and `budget_s`), `validation_images` and `validation_labels`. The worker must return `training_control` with `version: 1`, monotonic `checkpoints` (`elapsed_s`, `epoch`, `steps`, `validation_accuracy`), final `elapsed_s`, `steps`, `epochs_completed`, and `stop_reason` (`target`, `budget`, `epoch_limit`). It also returns final validation metrics or `validation_probabilities`. The controller recomputes time-to-target and censoring from the checkpoints, and rejects adapters that ignore the extension. Test predictions continue to use the existing result format.

DeepProbLog and the NeurASP adapter implement this extension. NeurASP retains one `learn` call and its optimizer/cache while the data iterator checks batch boundaries and validates epochs. The nearest-centroid example supports one indivisible fit step (and may finish before its budget); other third-party adapters must implement the extension to join controlled comparisons. Kolibrie uses its existing fixed-epoch adapter and does not support validation-target or time-budget stopping. In epoch-limit experiments on a validation-split bundle, its runs still appear in the quality table (as *fixed epochs*, without time to target) and in the trade-off and sample-efficiency plots. Existing epoch-only bundles/runs remain readable.

## Adding an engine

Kolibrie and DeepProbLog are built in. Any other engine, such as NeurASP, joins the comparison as a **command that answers the same two requests**. The benchmark computes every metric itself from what the engine returns: the same oracle, calibration, robustness, timing and matched-probability comparisons. In Benchmark Studio: **Settings → ML engines → Add ML engine**. From the command line: `--engines engines.json --backend kolibrie neurasp`, where the file is a JSON list of `{"id", "label", "argv", "stages"}`.

The command is run once per request, in a fresh process whose resources are sampled like the built-in engines'. Each argument may use `{request}`, `{result}`, `{threads}` and `{work}` (the request's folder); in the Studio also `{python}`, `{program}` and `{studio}`. The engine reads the request JSON and writes the result JSON; a non-zero exit is a failure. `stages` says what it can do: `train`, `reason`, or both. A training run needs both; the semantic check and frozen replays need `reason`.

**`train` request**: `action: "train"`, `train_images` (rows of 784 pixels in [0, 1], row-major 28×28), `train_labels` (digits), `eval_images` (`clean`, `noise`, `shift`: rows of 784), `seed`, `epochs`, `batch_size`, `learning_rate`. Train on individual digit labels, then give every evaluation image a distribution over the ten digits. With **Supervision · Pair sums only** (`--supervision sums`), the request has no `train_labels`; instead `supervision: "sums"`, `train_pairs` (`[a, b]` indices into `train_images`, every two consecutive images) and `train_sums` (the sum of each pair's two digits). The engine must learn the digits from the sums alone, as DeepProbLog's MNIST addition example does with `addition(X,Y,Z)`. Kolibrie, DeepProbLog and the DeepProbLog · knowledge graph preset support it; an added engine declares it with `"supervision": ["digits", "sums"]` in its entry. The run uses the epoch limit, since a validation target would read digit labels. Every engine but Kolibrie also receives `training_cache` (`off` or `native`, DeepProbLog's circuit cache), which engines without such a cache ignore. Result:

| Field | |
|---|---|
| `probabilities` | `{clean, noise, shift}`: one list of 10 probabilities per evaluation image, in order |
| `prepare_s`, `train_s` | Seconds of setup and of training; their sum is the fit time |
| `inference_batch_s` | `{clean, noise, shift}`: seconds of each evaluation batch of `batch_size` images |
| Optional: `inference_s`, `data_fetch_s`, `learning_s`, `phase_labels`, `metadata` | Missing phases are shown as unavailable, not zero |

**`reason` request**: `action: "reason"`, `probabilities` (rows of 10), `pairs` (`[a, b]` row indices; `a == b` means the same image twice, so the two digits are one choice), `repeats`. For each pair answer, as probabilities: `sum` (19 values, P(digit a + digit b = s) for s = 0…18), and for image `a`: `even`, `prime` (2, 3, 5, 7), `even_or_prime`, `even_and_prime`, `repeat_even` (even and even, the same image) and `contradiction` (digit 2 and digit 3 at once). Result: `answers` (one object per pair with those seven fields), `cold_bundle_s` (seconds per pair, first evaluation), `warm_bundle_s` (seconds per repeat), `reasoning_s` (all of it).

`adapters/ml_engine_example.py` is a complete engine in about 70 lines of NumPy (a nearest-centroid classifier with exact enumeration, not a neuro-symbolic system): copy it to start an adapter. `adapters/neurasp/mnist_engine.py` is the NeurASP adapter: the same 784 → 64 → 32 → 10 network trained with NeurASP's semantic loss, one observation `:- not digit(0,i1,Y).` per labelled image, and NeurASP's stable-model enumeration for the pair questions, each stable model weighted by the product of its neural choices.

With several engines, the first ticked is the reference: in every seed, each other engine also reasons over the reference's frozen probabilities (`paired_comparisons` names `reference` and `engine`), so a difference there is the reasoner, not the trained network.

## References

- [DeepProbLog repository and requirements](https://github.com/ML-KULeuven/deepproblog)
- [Official MNIST addition example](https://github.com/ML-KULeuven/deepproblog/tree/master/src/deepproblog/examples/MNIST)
- [DeepProbLog neural predicates and addition](https://dtai.cs.kuleuven.be/projects/nesy/deepproblog.html)
