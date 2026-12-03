# watchmal-inference

Runs WatChMaL models exported to ONNX, with `numpy` and `onnxruntime` only: no torch, torch_geometric or
WatChMaL checkout. For reconstruction software (Coral) and analysis.

## Export (in the WatChMaL environment)

```bash
cd WatChMaL
python -m watchmal.export.onnx_export outputs/<date>/<time>        # a training run
# -> outputs/<date>/<time>/outputs/<Model>.onnx, .json (metadata) and .check.npz (reference events)
```

The export builds the run's normalisation and hint features into the graph and un-normalises the outputs,
and checks itself against the PyTorch model before writing. See `watchmal/export/onnx_export.py`.

## Install and use (anywhere)

```bash
pip install ./inference                          # or "git+<WatChMaL repo>#subdirectory=inference"
```

```python
from watchmal_inference import Reconstructor

reco = Reconstructor("CheRPFourier.onnx")
reco.inputs          # [('time', 'ns, trigger clock ...'), ('charge', 'p.e.'), ('x', 'cm'), ...]
reco.self_test()     # this installation against the PyTorch outputs saved at export

out = reco(hits)     # one event: (n_hits, 5) float32 in reco.inputs' order and units
out = reco(df, columns={"time": "t", "charge": "q"})     # or a table, by column name
out.class_logits     # {'gamma': ..., 'electron': ..., 'muon': ...}; only differences mean anything
out.log_odds('electron', 'muon')     # ln(P_e / P_mu) = logit_e - logit_mu, exact where the probabilities saturate
out.class_probs      # their softmax
out.momentum, out.p, out.direction, out.theta, out.phi   # MeV/c; theta = arccos(d_z), phi in [0, 2 pi)
out.vertex, out.vertex_time                              # cm; ns on the input times' clock
```

Class outputs are posteriors given the training class mix and the network's calibration, not likelihoods of the
hits, so a log odds is not a counterpart of fiTQun's NLL difference.

Hits go in as the model was trained on them (`reco.inputs`, and `reco.hit_selection` for any selection to
apply first). Nothing converts frames for you: hits in another time frame (Coral's trigger-at-0) are converted
by the caller, explicitly.

A model exported at opset 18 needs onnxruntime 1.14 or newer; newer onnxruntime keeps running older models.
Outputs agree with PyTorch to about 1e-6 relative, and run to run with `deterministic=True`.

## Tests

```bash
pip install "./inference[test]" && pytest inference/tests
WATCHMAL_ONNX_MODEL=path/to/Model.onnx pytest inference/tests    # plus an exported model's self_test
```
