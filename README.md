# TranPy

<!-- intro-start -->
Data-driven and classical power-system analysis, starting with transient stability.
<!-- intro-end -->

## Installation

```bash
pip install tranpy-ai
```

Optional extras: `andes` (time-domain simulation), `pandapower`, `powsybl` (power flow),
`boosting`, `neural`, `explain`, `plot`, `parquet`, `persistence` (pretrained models), or `all`. Requires Python 3.11 or newer.

## Get started

```python
import tranpy
from tranpy.core import evaluate, make_pipeline, train_test_split

data = tranpy.load_new_england()
split = train_test_split(data.labels, test_size=0.2, seed=42)

model = make_pipeline("random_forest", seed=0)
model.fit(data.features[split.train], data.labels[split.train])

scores = evaluate(model, data.features[split.test], data.labels[split.test])
print(scores.accuracy, scores.roc_auc)
```

## Example: early prediction of transient stability

How soon after a fault can stability be predicted?

```python
import tranpy
from tranpy.core import make_pipeline
from tranpy.stability import transient

events = tranpy.open_event_shards("ieee_9bus")
results = transient.run_early_prediction(
    events,
    {"random forest": make_pipeline("random_forest", seed=0)},
    reference="fault_start",
    windows_s=(0.05, 0.1, 0.2),
)
print(results[["window_s", "model", "accuracy_mean"]])
```

More in [examples/](examples/).

## Data

Labelled events of the German grid and three test grids, fine-tuned models and the benchmark
of the transient-stability study are published at
[huggingface.co/datasets/mdraz/gridfman](https://huggingface.co/datasets/mdraz/gridfman).

## Roadmap

Each analysis problem gets the same shape: scenarios that produce labels with the solvers,
the classical methods, and data-driven methods, compared with the same protocols.

| Problem | Area | Status |
|---|---|---|
| Transient stability, classification and CCT | `stability.transient` | available |
| Power flow | `solvers.powerflow` | available |
| German grid model, versioned download | `grids` | next |
| Probabilistic power flow and risk | `flow` | planned (0.3) |
| Frequency, small-signal and voltage stability | `stability` | planned |
| Contingency analysis, state estimation, optimal power flow | new areas | planned |

## License

MIT. See [CHANGELOG.md](CHANGELOG.md) for changes and [CITATION.cff](CITATION.cff) to cite TranPy.
