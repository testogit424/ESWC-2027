# DeepProbLog + RDF store (the glue-code baseline)

Runs DeepProbLog fed from an RDF knowledge graph in the benchmark harness, next to our system and plain
DeepProbLog. The mapping between graph and reasoner is **not** in this folder: it is the rdf-nesy framework in
[`../../../rdf-nesy`](../../../rdf-nesy) (MNIST stored as our system stores it, SPARQL retrieval, checked
distributions, RDF-star results). This folder only answers the harness's two requests with it
([`ML_PROTOCOL.md`](../../ML_PROTOCOL.md)):

- `engine.py`: the `train` and `reason` requests. It times every phase (graph population, SPARQL retrieval,
  learning, prediction inputs, reasoning, publication, annotation reads) and checks the results. Training checks
  that the graph returned exactly the request's pixels and labels (or pairs and sums), and that graph-fed and
  direct predictions agree to 0. Reasoning checks that every published annotation reads back as the same float.
- `run_engine.py`: the command the harness runs for each request, declared in
  [`../../engines.json`](../../engines.json).

Network, initialisation, optimiser, loss, batching and shuffling come from the harness's DeepProbLog backend
(`mnist_compare.deepproblog_backend`). The graph is therefore the only difference from plain DeepProbLog: on the
same seed, the probabilities are identical bit for bit.

Options for the command: `--store rdflib` (default oxigraph) and `--query star` (default pivot; star is one row
per image with 784 variables, as our system queries, and is very slow on external stores).
