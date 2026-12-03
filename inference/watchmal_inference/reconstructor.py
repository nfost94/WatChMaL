"""
One exported model, one event per call.

An exported model (watchmal/export/onnx_export.py) carries everything between the hits and the physics: the
run's normalisation and hint features on the way in, the un-normalisation on the way out. Its metadata
(metadata_props['watchmal'], also written as a JSON beside the .onnx) says what it takes and returns:

    input   hits (n_hits, F) float32, the columns and units listed in Reconstructor.inputs, raw as stored
            (for the CheRP models: time ns on the trigger's clock, true time - trigger time + 950; charge p.e.;
            x y z cm, HK geometry with z the axis). Nothing here changes a frame: a caller with hits in another
            one (Coral's trigger-at-0 times) converts them itself, explicitly.
    outputs class_logits (C) and their softmax class_probs (C), momentum (3) MeV/c, vertex (3) cm, vertex_time ns
            on the input times' clock, as the model was trained; or a generic regression block.

Result gives each output by name and, when the model returns them:
    log_odds(a, b) = ln(P_a / P_b) = logit_a - logit_b, the log posterior odds of two classes, from the logits so
    exact where the float32 probabilities saturate. A posterior given the training class mix and the network's
    calibration, not a likelihood of the hits: no counterpart of fiTQun's NLL;
    the momentum's magnitude, direction and (theta, phi) in Coral's fit convention: theta = arccos(d_z) in [0, pi],
    phi = atan2(d_y, d_x) in [0, 2 pi).

self_test() reruns the reference events saved at export (<model>.check.npz: raw hits and the PyTorch model's
outputs) and reports the largest difference, so an installation can be checked against PyTorch without it.
"""
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import onnxruntime as ort

FORMAT = "watchmal-onnx/1"


@dataclass
class Result:
    """One event's outputs: `outputs[name]` as the model returns them (batch axis dropped), and the
    class names of class_probs."""
    outputs: dict
    classes: list

    def __getitem__(self, name):
        return self.outputs[name]

    def _get(self, name):
        if name not in self.outputs:
            raise AttributeError(f"this model has no '{name}' output (it has {sorted(self.outputs)})")
        return self.outputs[name]

    @property
    def class_probs(self):
        """{class name: probability}."""
        return dict(zip(self.classes, (float(p) for p in self._get("class_probs"))))

    @property
    def class_logits(self):
        """{class name: logit}; only differences between them mean anything."""
        return dict(zip(self.classes, (float(v) for v in self._get("class_logits"))))

    def log_odds(self, a, b):
        """ln(P_a / P_b) = logit_a - logit_b, the log posterior odds of class names a and b."""
        logits = self.class_logits
        return logits[a] - logits[b]

    @property
    def momentum(self):
        """(px, py, pz) MeV/c."""
        return self._get("momentum")

    @property
    def p(self):
        """|momentum| MeV/c."""
        return float(np.linalg.norm(self.momentum))

    @property
    def direction(self):
        """Unit momentum direction."""
        return self.momentum / self.p

    @property
    def theta(self):
        """Polar angle from the z axis, radians in [0, pi]."""
        return float(np.arccos(np.clip(self.direction[2], -1.0, 1.0)))

    @property
    def phi(self):
        """Azimuth, radians in [0, 2 pi)."""
        return float(np.arctan2(self.direction[1], self.direction[0]) % (2 * np.pi))

    @property
    def vertex(self):
        """(x, y, z) cm."""
        return self._get("vertex")

    @property
    def vertex_time(self):
        """Vertex time, ns, on the clock of the input hit times."""
        return float(self._get("vertex_time")[0])


class Reconstructor:
    """An exported WatChMaL model: `reconstructor(hits)` -> Result for one event.

    Args:
        path: the .onnx file.
        threads: onnxruntime intra-op threads (default: onnxruntime's choice, all physical cores).
        providers: onnxruntime execution providers (default CPU).
        deterministic: onnxruntime's deterministic kernels, for outputs reproducible run to run.
    """

    def __init__(self, path, threads=None, providers=None, deterministic=False):
        self.path = Path(path)
        options = ort.SessionOptions()
        options.log_severity_level = 3      # errors only: its per-run shape warnings (symbolic dims) are harmless
        if threads:
            options.intra_op_num_threads = int(threads)
            options.inter_op_num_threads = 1
        options.use_deterministic_compute = bool(deterministic)
        try:
            self.session = ort.InferenceSession(str(self.path), options,
                                                providers=providers or ["CPUExecutionProvider"])
        except Exception as e:
            raise RuntimeError(f"onnxruntime {ort.__version__} could not load {self.path} (a model exported at a "
                               f"newer opset needs a newer onnxruntime): {e}") from e

        self.metadata = self._metadata()
        if self.metadata.get("format") != FORMAT:
            raise ValueError(f"{self.path}: metadata format {self.metadata.get('format')!r}, expected {FORMAT!r}")
        spec = self.metadata["input"]
        self.input_name = spec["name"]
        self.columns = list(spec["columns"])
        self.units = dict(spec.get("units", {}))
        self.output_names = [o.name for o in self.session.get_outputs()]
        named = [o for o in self.metadata["outputs"] if o["name"] in ("class_logits", "class_probs")]
        self.classes = list(named[0].get("classes", [])) if named else []

    def _metadata(self):
        stored = self.session.get_modelmeta().custom_metadata_map.get("watchmal")
        if stored:
            return json.loads(stored)
        sidecar = self.path.with_suffix(".json")
        if sidecar.exists():
            return json.loads(sidecar.read_text())
        raise ValueError(f"{self.path} has no WatChMaL metadata (metadata_props['watchmal'] or {sidecar.name})")

    @property
    def inputs(self):
        """[(column, unit)] of the hits array, in order."""
        return [(c, self.units.get(c, "")) for c in self.columns]

    @property
    def hit_selection(self):
        """The hit selection the model was trained after (e.g. ['FiTQunPrimaryHits']); [] = every hit of the
        trigger. The caller applies it."""
        return list(self.metadata["input"].get("hit_selection", []))

    def hits_array(self, hits, columns=None):
        """hits as the model's (n_hits, F) float32 array.

        hits: an (n_hits, F) array in the model's column order, or a table (a pandas DataFrame, or a dict of
        arrays) indexed by column name. columns maps the model's column names to the table's where they differ,
        e.g. {'time': 't', 'charge': 'q'}.
        """
        if isinstance(hits, np.ndarray):
            x = hits
        else:
            names = dict(columns or {})
            x = np.stack([np.asarray(hits[names.get(c, c)], dtype=np.float32) for c in self.columns], axis=1)
        x = np.ascontiguousarray(x, dtype=np.float32)
        if x.ndim != 2 or x.shape[1] != len(self.columns):
            raise ValueError(f"hits must be (n_hits, {len(self.columns)}) for columns {self.columns}, got {x.shape}")
        if x.shape[0] == 0:
            raise ValueError("an event needs at least one hit")
        if not np.all(np.isfinite(x)):
            raise ValueError("hits contain NaN or inf")
        return x

    def __call__(self, hits, columns=None):
        """One event's Result; hits and columns as hits_array."""
        out = self.session.run(None, {self.input_name: self.hits_array(hits, columns)})
        return Result({name: o[0] for name, o in zip(self.output_names, out)}, self.classes)

    def run(self, events, columns=None):
        """A Result per event, for an iterable of events."""
        for hits in events:
            yield self(hits, columns)

    def self_test(self, check_path=None, rtol=1e-3, atol=1e-3):
        """Rerun the export's reference events (<model>.check.npz) and compare with the PyTorch outputs saved
        there. Returns {output: largest |difference|}; raises if any exceeds atol + rtol * |reference|. The
        tolerance allows the 1e-4 relative differences window models show on tied hit orderings."""
        check_path = Path(check_path) if check_path else self.path.with_suffix(".check.npz")
        ref = np.load(check_path)
        offsets = ref["offsets"]
        worst = {name: 0.0 for name in self.output_names}
        for i in range(len(offsets) - 1):
            result = self(ref["hits"][offsets[i]:offsets[i + 1]])
            for name in self.output_names:
                expected, got = ref[name][i], result.outputs[name]
                worst[name] = max(worst[name], float(np.abs(got - expected).max()))
                if not np.allclose(got, expected, rtol=rtol, atol=atol):
                    raise AssertionError(f"{self.path.name}: reference event {i}, {name}: {got} vs PyTorch {expected}")
        return worst
