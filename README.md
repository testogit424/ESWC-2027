# Neurosymbolic Learning with Semantic Loss for the Semantic Web: code and experiments

This repository accompanies an ESWC 2027 research-track submission under double-blind review. It holds the
system the paper describes, the glue-code baseline it is compared with, and everything needed to rerun the
evaluation: the harness, the exact data bundle and the saved digit probabilities.

- [What the extension does](#what-the-extension-does)
- [Repository layout](#repository-layout)
- [What changed in Kolibrie](#what-changed-in-kolibrie)
- [Rerunning the experiments](#rerunning-the-experiments)
- [Where to start reading the code](#where-to-start-reading-the-code)

## What the extension does

Neural probabilistic logic programming, as in DeepProbLog or Scallop, trains a classifier through rules. A
network gives probabilities to alternative facts, rules derive conclusions from them, and a label on a
conclusion trains the network through the semantic loss. These systems work on facts written in their own
programs and do not read RDF. Connecting them to a knowledge graph takes glue code that has to decide four
things, and a wrong decision changes the probabilities without raising an error:

| | Question | How the extension answers it |
|---|---|---|
| C1 | When do query results refer to the same prediction? | The subject a `NEURAL RELATION` query is anchored on is one choice, however many query results or rule matches reach it |
| C2 | Which RDF term does a model output denote? | `OUTPUT EXCLUSIVE { ... }` lists the RDF terms of the outputs; they are alternatives of one categorical choice |
| C3 | How does a graph statement become a training signal? | `TRAIN ... TARGET { ... }` names the statement to score. It may be one that only rules derive, and it is scored, never asserted |
| C4 | How do results return to the graph? | Probabilities are published as RDF-star annotations, `<< s p o >> prob:value p`, in a separate result dataset that SPARQL-star queries read |

The extension implements this mapping inside an RDF engine (Kolibrie, written in Rust). Querying, training,
prediction, exact probabilistic reasoning and publication then share the same RDF terms in one process. Rules
are Notation3; the lineage of each conclusion is compiled into a sentential decision diagram (SDD), and its
probability is a weighted model count (WMC).

The MNIST addition program the evaluation runs, abridged (784 pixel patterns become `...`; the full text is
generated in [`mnist_program.rs`](kolibrie/kolibrie/examples/sparql_syntax/ml_train/mnist_program.rs)):

```sparql
MODEL "digit_net" {
    ARCH MLP { HIDDEN [64, 32] }
    OUTPUT EXCLUSIVE { 0, 1, 2, 3, 4, 5, 6, 7, 8, 9 }
}

NEURAL RELATION mnist:digit USING MODEL "digit_net" {
    INPUT { ?sample mnist:p0 ?p0 . ... ?sample mnist:p783 ?p783 . }
    FEATURES { ?p0, ..., ?p783 }
}

TRAIN NEURAL RELATION mnist:digit {
    DATA { ?sample mnist:split mnist:train . ?sample mnist:label ?label . }
    LABEL ?label
    TARGET { ?sample mnist:digit ?label }       # from sums alone: TARGET { ?q mnist:sum ?s }
    LOSS cross_entropy  OPTIMIZER adam  LEARNING_RATE 0.001  EPOCHS 3  BATCH_SIZE 16
    SAVE_TO "digit_model.bin"
}

ML.PREDICT(MODEL "digit_net",
    INPUT { SELECT ?sample ?p0 ... ?p783 WHERE { ?sample mnist:split mnist:eval . ... } },
    OUTPUT ?digit DISTRIBUTION)
```

with the addition rule in Notation3
([`mnist_addition_rule.n3`](kolibrie/kolibrie/examples/sparql_syntax/ml_train/mnist_addition_rule.n3)):

```n3
{ ?q mnist:left ?x . ?q mnist:right ?y .
  ?x mnist:digit ?a . ?y mnist:digit ?b .
  (?a ?b) math:sum ?s . } => { ?q mnist:sum ?s . } .
```

After inference, `SELECT ?q ?s ?p WHERE { << ?q mnist:sum ?s >> prob:value ?p . }` returns every pair, sum and
probability.

## Repository layout

| Folder | Contents |
|---|---|
| [`kolibrie/`](kolibrie) | The RDF engine with the extension: a Rust workspace. Its starting point is the earlier, published version of Kolibrie, which already offered SPARQL evaluation, rules in the Datalog fragment of Notation3 (triple patterns only, without built-ins) and `ML.PREDICT` for pretrained Python models. "Our system" in the paper is Kolibrie with the changes listed [below](#what-changed-in-kolibrie). The engine's own documentation is [`kolibrie/README.md`](kolibrie/README.md). |
| [`rdf-nesy/`](rdf-nesy) | The glue-code baseline of the paper (section "Execution Cost and the Glue-Code Design", columns "DeepProbLog + RDF store"): a Python framework that makes the same four decisions outside the engine, between an RDF store (pyoxigraph or rdflib) and an unchanged DeepProbLog. See [`rdf-nesy/README.md`](rdf-nesy/README.md). |
| [`experiments/`](experiments) | The benchmark harness that produced every number in the evaluation ([`mnist_compare/`](experiments/mnist_compare)), the adapter that runs the baseline in it ([`adapters/deepproblog_kg/`](experiments/adapters/deepproblog_kg)), the paper's data bundle and its saved digit probabilities ([`data/`](experiments/data)). The request/response protocol between harness and engines is in [`ML_PROTOCOL.md`](experiments/ML_PROTOCOL.md). |

## What changed in Kolibrie

These are the changes made on top of that earlier Kolibrie to implement the paper. Paths are relative to
[`kolibrie/`](kolibrie); `kolibrie/kolibrie/` is the engine crate inside the workspace.

| Part of the paper | Change | Code |
|---|---|---|
| Declarative language (C1–C3) | `MODEL`, `NEURAL RELATION` and `TRAIN NEURAL RELATION` declarations, and the `OUTPUT ?x DISTRIBUTION` form of `ML.PREDICT`, which keeps every output of a prediction instead of the most likely one | [`kolibrie/src/parser/ml.rs`](kolibrie/kolibrie/src/parser/ml.rs), [`kolibrie/src/ml/syntax.rs`](kolibrie/kolibrie/src/ml/syntax.rs), [`kolibrie/src/neural_registry.rs`](kolibrie/kolibrie/src/neural_registry.rs) |
| One program | Declarations and N3 rules are compiled and checked together: every neural relation refers to a declared model, output vocabularies have no duplicates, training targets match their relation, and deterministic rules over uncertain predictions are rejected rather than treating predictions as facts | [`kolibrie/src/program.rs`](kolibrie/kolibrie/src/program.rs) |
| Rules with built-ins | The earlier Kolibrie read only the Datalog fragment of N3. Rule bodies may now use the `math:` built-ins `sum`, `product`, `difference`, `quotient`, `integerQuotient` and `remainder` and the numeric comparisons, as the addition rule's `math:sum` does. A built-in runs once per grounding and adds no choice, so a conclusion's lineage stays the conjunction of the facts its premises matched, as with DeepProbLog's `is`. A rule whose computed value can reach its own body again is refused | [`kolibrie/src/program.rs`](kolibrie/kolibrie/src/program.rs), [`shared/src/rule.rs`](kolibrie/shared/src/rule.rs), [`n3/src/builtins.rs`](kolibrie/n3/src/builtins.rs) |
| Training and prediction | A native MLP (ReLU hidden layers, softmax, backpropagation and Adam in double precision). A training target that rules derive is compiled into an SDD per training row, and the derivatives of its probability with respect to the model outputs drive backpropagation | [`ml/src/candle_model.rs`](kolibrie/ml/src/candle_model.rs), [`kolibrie/src/ml/execute_train.rs`](kolibrie/kolibrie/src/ml/execute_train.rs), [`kolibrie/src/ml/neural_relations.rs`](kolibrie/kolibrie/src/ml/neural_relations.rs) |
| Choices (C1, C2) | One categorical choice per relation and anchor. Distributions are stored with their output vocabulary, feature order and model hash; each must sum to one, conflicting inputs for one anchor are rejected, and a stored set can be replayed. Facts with a given probability enter as independent binary choices; a candidate triple that is also asserted as a certain fact is rejected | [`kolibrie/src/program.rs`](kolibrie/kolibrie/src/program.rs), [`kolibrie/src/ml/neural_relations.rs`](kolibrie/kolibrie/src/ml/neural_relations.rs) |
| Exact inference | Rules run to a fixpoint while each conclusion's lineage is compiled into an SDD. The SDD package, WMC and its gradient are our own. Limits on the number of choices, the SDD size and the time bound the work, and the engine reports when a limit prevents exact inference | [`shared/src/sdd.rs`](kolibrie/shared/src/sdd.rs), [`shared/src/diff_sdd.rs`](kolibrie/shared/src/diff_sdd.rs), [`shared/src/hybrid.rs`](kolibrie/shared/src/hybrid.rs), [`shared/src/provenance.rs`](kolibrie/shared/src/provenance.rs), [`shared/src/tag_store.rs`](kolibrie/shared/src/tag_store.rs), [`datalog/src/reasoning/materialisation/sdd_seed_materialise.rs`](kolibrie/datalog/src/reasoning/materialisation/sdd_seed_materialise.rs), [`datalog/src/reasoning/materialisation/hybrid_materialisation.rs`](kolibrie/datalog/src/reasoning/materialisation/hybrid_materialisation.rs), [`kolibrie/src/rule_execution.rs`](kolibrie/kolibrie/src/rule_execution.rs) |
| Publication (C4) | Probabilities become `prob:value` RDF-star annotations in a result dataset that shares the reasoner's term dictionary; the input graph is never modified | [`kolibrie/src/program.rs`](kolibrie/kolibrie/src/program.rs) |
| Evaluation programs | The MNIST addition program, its rules, the reference checks, an enumeration oracle, and `mnist_compare`, the JSON adapter the harness runs | [`kolibrie/examples/sparql_syntax/ml_train/`](kolibrie/kolibrie/examples/sparql_syntax/ml_train) |
| Tests | Programs with neural relations, probabilistic programs, training from derived targets | [`kolibrie/tests/program_ml_test.rs`](kolibrie/kolibrie/tests/program_ml_test.rs), [`kolibrie/tests/probabilistic_program_test.rs`](kolibrie/kolibrie/tests/probabilistic_program_test.rs) |

The workspace is a snapshot of the whole engine, so it also contains engine work done since then that is not
part of the paper's contribution (wider SPARQL 1.1 coverage, query optimisation, stream processing, DatalogMTL,
and a full N3 reasoner in `n3/`, of which the paper's rules use only the built-ins above).

## Rerunning the experiments

### Requirements

- Rust, stable, 1.85 or newer (for example through rustup).
- Python 3.10 to 3.12. The engine's `ml` feature embeds Python through PyO3, so the Python used for the build
  must come with its shared library (the python.org installers for Windows and macOS do; on Linux install
  `python3-dev` or equivalent).
- 16 GB of RAM: a training worker peaks at 3.5 GiB, and the scalability test allows up to 12 GiB.
- About 3 GB of free disk per training run, since a run keeps every request and result it exchanged.
- The paper's numbers were measured on Windows 11 with Python 3.12.7, on one thread of a Ryzen 7 6800H. Nothing
  in the code is specific to Windows, but this artifact has only been run there.

### Setup

All commands below run from the repository root unless they say otherwise; they are the same in bash and in
PowerShell.

1. Build the engine program the harness calls (release mode, a few minutes the first time):

   ```
   cargo build --release --manifest-path kolibrie/Cargo.toml -p kolibrie --features ml --example mnist_compare
   ```

   This produces `kolibrie/target/release/examples/mnist_compare` (`mnist_compare.exe` on Windows). The harness
   finds it through [`experiments/benchmark.local.json`](experiments/benchmark.local.json). If several Pythons are
   installed, set `PYO3_PYTHON` to the one to link against before building. If the program does not start
   because the Python library is missing, put that Python's folder on `PATH` (Windows) or its `lib` folder on
   `LD_LIBRARY_PATH` (Linux).

2. Create the Python environment for the harness, DeepProbLog 2.1.0 and the baseline:

   ```
   cd experiments
   python -m venv .venv
   ```

   Activate it (`source .venv/bin/activate`, or `.venv\Scripts\activate` on Windows), then:

   ```
   pip install -r requirements.txt
   ```

   [`requirements.txt`](experiments/requirements.txt) pins the versions we used and installs `../rdf-nesy`. On
   Linux, pip installs a CUDA build of PyTorch; the experiments run on the CPU, so
   `pip install torch==2.5.0 torchvision==0.20.0 --index-url https://download.pytorch.org/whl/cpu` first saves
   space.

All further commands run in `experiments/` with this environment active.

### Quick check (about a minute)

```
python -m mnist_compare.cli check --backend both --out runs/check
python -m pytest -q ../rdf-nesy/tests
```

`check` runs the eight hand-built tests of the section "Probabilistic Semantics": pairs with certain, uniform,
random and near-certain digit distributions, three of them using one image twice. Both engines answer the 25
questions of each pair, and every answer is compared with exact enumeration. It prints `Semantic checks PASS` and writes `runs/check/check.json`. With DeepProbLog 2.0.x instead
of the pinned 2.1.0 it reports FAIL, because 2.0.x treats values within 1e-5 of 0 or 1 as 0 or 1.

### The experiments

Each command reproduces the runs behind one part of the evaluation, with the settings of the paper. An `--out`
folder must not exist yet; existing results are never overwritten. The times are those of our runs.

| Paper | Command | Time |
|---|---|---|
| Sanity check: classifiers; Probabilistic Semantics; Execution Cost and the Glue-Code Design (main cost table and the full table in the appendix) | [1](#1-digit-labels-three-systems-no-training-cache) | 1.8 h |
| Execution Cost, "Training": DeepProbLog with its training cache | [2](#2-digit-labels-with-deepproblogs-training-cache) | 0.9 h |
| Learning from Sums Alone (table "Learning from pair sums only") | [3](#3-learning-from-pair-sums-only) | 3.4 h |
| Ablation: Identity of Choices | [4](#4-ablation-identity-of-choices) | 0.8 h |
| Scalability in the Number of Uncertain Inputs (figure) | [5](#5-scalability-in-the-number-of-uncertain-inputs) | 0.3 h |

#### 1. Digit labels, three systems, no training cache

```
python -m mnist_compare.cli run --backend kolibrie deepproblog deepproblog-kg --engines engines.json --dataset data/dataset.json.gz --sample-sizes 300 1000 3000 --seeds 0 1 2 3 4 --epochs 3 --batch-size 16 --learning-rate 0.001 --supervision digits --training-cache off --threads 1 --repeats 3 --out runs/digits
```

Our system, DeepProbLog and DeepProbLog fed from the RDF store (the baseline, declared in
[`engines.json`](experiments/engines.json)) train on 300, 1000 and 3000 labelled images with five seeds each. Each
system then answers the 25 questions of the 100 test pairs on its own distributions, and DeepProbLog and the
baseline answer them again on our classifier's distributions, so that only inference differs.
`runs/digits/report.md` summarises accuracy, agreement with the enumeration oracle (correct means within 1e-7),
these matched replays, phase timings and memory; `run.json` and the per-size, per-seed folders hold every
measurement, including paired bootstrap intervals.

#### 2. Digit labels with DeepProbLog's training cache

```
python -m mnist_compare.cli run --backend kolibrie deepproblog --dataset data/dataset.json.gz --sample-sizes 300 1000 3000 --seeds 0 1 2 3 4 --epochs 3 --batch-size 16 --learning-rate 0.001 --supervision digits --training-cache native --threads 1 --repeats 3 --out runs/digits-cache
```

As 1, with DeepProbLog's native circuit cache for training, as in DeepProbLog's own MNIST example. The cache
changes only time; the learned networks are the same.

#### 3. Learning from pair sums only

```
python -m mnist_compare.cli run --backend kolibrie deepproblog deepproblog-kg --engines engines.json --dataset data/dataset.json.gz --sample-sizes 300 1000 3000 --seeds 0 1 2 3 4 --epochs 3 --batch-size 2 --learning-rate 0.001 --supervision sums --training-cache native --threads 1 --repeats 3 --out runs/sums
```

No system sees a digit label: consecutive training images form 150, 500 and 1500 pairs, each with only its
observed sum. Our system trains with `TARGET { ?q mnist:sum ?s }`, DeepProbLog on `addition(X,Y,s)`. The paper
took the columns of our system and of DeepProbLog from a run without the baseline (`--backend kolibrie
deepproblog` and no `--engines`, 1.7 h), because running all three makes the machine busier and the times
longer; the paper reports the times of both runs. Accuracies are the same in both.

#### 4. Ablation: identity of choices

```
python -m mnist_compare.cli ablation --input data/frozen-probabilities.json --dataset data/dataset.json.gz --shares 0 0.1 0.25 0.5 --queries 100 --train-count 3000 --seeds 0 1 2 3 4 --epochs 3 --batch-size 2 --learning-rate 0.001 --threads 1 --timeout 1800 --out runs/ablation
```

Makes the typical glue-code mistake on purpose, one prediction per occurrence of an image instead of per image,
on workloads with 0, 10, 25 and 50% self-pairs and on pairs of pairs that share an image. Reasoning uses the
saved distributions; training from sums is repeated with both identities. Results: `runs/ablation/ablation.json`.

#### 5. Scalability in the number of uncertain inputs

```
python -m mnist_compare.cli scale --backend kolibrie deepproblog --input data/frozen-probabilities.json --k-from 2 --k-to 12 --queries 5 --encodings flat chained --repeats 3 --limit-s 300 --memory-gib 12 --threads 1 --out runs/scale
```

Sums the digits of k images, k from 2 to 12, with a flat rule (10^k groundings) and a chained rule through
partial sums (about 100k² groundings). Each system gets 300 s and 12 GiB per k and stops at the first k that
exceeds either. Every answer is checked against exact convolution. Results: `runs/scale/scale.json`.

### Data

- [`data/dataset.json.gz`](experiments/data) is the exact bundle used in the paper: MNIST images chosen with
  seed 42, 3000 training, 500 validation and 1000 test images, and 100 test pairs (two of them pair an image
  with itself), with pixels scaled to [0, 1]. Its fingerprint is
  `b5732375ee2cb2f95df345a945f89efc2451c7ef098e9749fa86571c98c8e08d`. To rebuild it from MNIST itself:

  ```
  python -m mnist_compare.cli prepare --download --data-dir data/mnist --out data/dataset.json --train-count 3000 --validation-count 500 --test-count 1000 --pairs 100 --seed 42
  ```

  This downloads MNIST through torchvision and prints the fingerprint, which should equal the one above.
- [`data/frozen-probabilities.json`](experiments/data) holds the digit distributions that our classifier
  (3000 labels, seed 0) gave the 1000 test images, with the 100 pairs. The ablation and the scalability test
  reason over these, so that only inference is measured. `python -m mnist_compare.cli reason --backend both
  --input data/frozen-probabilities.json --out runs/replay` replays them through both reasoners.

### What to expect

- Timings depend on the machine. Both systems run single-threaded.
- With one seed, the two systems draw different initial weights and image orders, so their accuracies differ
  per seed; the paper compares means over five seeds, with paired bootstrap intervals from `run.json`.
- Probabilities of both reasoners agree with the oracle to about 1e-16 (floating-point rounding). The baseline
  produces the same probabilities as DeepProbLog bit for bit.
- In our sums-only run at 1500 pairs, seed 3 of our system ended in a poor local optimum; the paper discusses
  it. Other machines may see this on other seeds.

## Where to start reading the code

- The whole MNIST program as the engine receives it: [`mnist_program.rs`](kolibrie/kolibrie/examples/sparql_syntax/ml_train/mnist_program.rs),
  and how the harness drives it: [`mnist_compare.rs`](kolibrie/kolibrie/examples/sparql_syntax/ml_train/mnist_compare.rs).
- Compiling and running a program, choices and publication: [`program.rs`](kolibrie/kolibrie/src/program.rs).
- The SDD package and weighted model counting: [`sdd.rs`](kolibrie/shared/src/sdd.rs) and its gradient,
  [`diff_sdd.rs`](kolibrie/shared/src/diff_sdd.rs).
- The same mapping written as glue code: [`rdf-nesy/README.md`](rdf-nesy/README.md) and the adapter
  [`engine.py`](experiments/adapters/deepproblog_kg/engine.py), which times each phase and checks that graph
  retrieval returned exactly the data that was loaded.

## License

[`kolibrie/`](kolibrie) is under the Mozilla Public License 2.0 ([`kolibrie/LICENSE`](kolibrie/LICENSE)).
