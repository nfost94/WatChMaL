"""
Export a trained WatChMaL graph model to ONNX, for running in Coral with onnxruntime alone.

    python -m watchmal.export.onnx_export <run_dir> [--checkpoint PATH] [--out PATH] [--n-check 50]

run_dir is a Hydra training run (its .hydra/config.yaml and outputs/*_BEST.pth). The ONNX graph takes one event:

    hits (n_hits, F) float32, raw: the dataset's feature_keys, before any transform (e.g. time ns on the
    trigger's clock, charge p.e., x y z cm in the HK geometry with z the axis)

and returns the outputs in physical units, un-normalised as run_analysis_singleparticle.ipynb does
(min + (max - min) * prediction, from the run's Normalize target_norm):

    class_logits (1, C), as the model returns them: their differences are log posterior odds, ln(P_a / P_b), which
    don't saturate as the probabilities do in float32;
    class_probs (1, C) their softmax; momentum (1, 3) MeV/c; vertex (1, 3) cm; vertex_time (1, 1) ns on the hits' clock
    (or regression (1, R) when the targets aren't momentum / vertex / vertex time)

The run's inference transforms are built into the graph (AddFeaturesInData's hints from the raw hits, then
Normalize), so the caller passes hits as stored. Training-only transforms (MapLabels, RandomCylindricalTransform,
VertexTimeShift, ConvertAndToDict) are left out; a hit selection (FiTQunPrimaryHits) is the caller's to apply
first, and is recorded in the metadata. Any other transform stops the export rather than be silently dropped.

The model is rebuilt from the config with use_compile=False (the same weights). torch 2.2's ONNX exporter can't
take three ops the models use, so they are replaced while tracing only, by numerically identical forms:
  PyG's softmax: its scatter-max has include_self=False -> the group max seeded with -inf, include_self=True;
  Tensor.index_add(_): exported as a plain scatter, wrong on repeated indices -> scatter_add(_);
  torch.bincount -> scatter_add of ones;
F.layer_norm gets its normalized_shape as constants (the cores pass a traced size); F.normalize (cosine attention)
is written with ReduceSum, its ReduceL2 being exported in a form opset 18 rejects; and integer & | ^ (the Hilbert key) are given ONNX's BitwiseAnd / BitwiseOr / BitwiseXor (opset 18), and
nn.MultiheadAttention is kept off its fused eval path.

Before writing, the export is checked against the PyTorch model (unpatched, with the config's own transforms) on
--n-check test events. The metadata (input layout and units, outputs, classes, source run, versions, the check)
goes in a JSON next to the .onnx and in the ONNX model's metadata_props['watchmal'], and the first few checked
events (raw hits and PyTorch's outputs) in <out>.check.npz, for watchmal_inference's self_test.
"""
import argparse
import contextlib
import json
import math
import subprocess
import sys
import time
import types
import warnings
from pathlib import Path

import numpy as np
import torch
import onnx
import onnxruntime as ort
from hydra.utils import instantiate
from omegaconf import OmegaConf
from torch.onnx import register_custom_op_symbolic
from torch_geometric.data import Batch
from torch_geometric.utils import softmax as pyg_softmax

OPSET = 18
N_REFERENCE_EVENTS = 5      # saved with their PyTorch outputs, for watchmal_inference's self_test
H5_LABEL_NAMES = {0: 'gamma', 1: 'electron', 2: 'muon', 3: 'pi0'}   # the classification h5's labels
INFERENCE_NOOP = {'MapLabels', 'RandomCylindricalTransform', 'VertexTimeShift', 'ConvertAndToDict'}
HIT_SELECTION = {'FiTQunPrimaryHits'}
BUILT_IN = {'AddFeaturesInData', 'Normalize'}
FEATURE_UNITS = {'time': 'ns, trigger clock (true time - trigger time + 950)', 'charge': 'p.e.',
                 'x': 'cm', 'y': 'cm', 'z': 'cm (detector axis)'}
OUTPUT_GROUPS = [('momentum', ['px', 'py', 'pz'], 'MeV/c'), ('vertex', ['vx', 'vy', 'vz'], 'cm'),
                 ('vertex_time', ['vt'], "ns, the hits' clock")]


# ---- Exportable forms of the ops torch 2.2 can't export (used while tracing only) ----

def _export_softmax(src, index=None, ptr=None, num_nodes=None, dim=0):
    """PyG's softmax over the groups of src sharing an index, the group max seeded with -inf."""
    assert index is not None and ptr is None and dim == 0 and num_nodes is not None
    idx = index.view(-1, *([1] * (src.dim() - 1))).expand_as(src)
    shape = (num_nodes,) + tuple(src.shape[1:])
    gmax = torch.full(shape, float('-inf'), dtype=src.dtype).scatter_reduce(0, idx, src, 'amax', include_self=True)
    out = (src - gmax.index_select(0, index)).exp()
    gsum = torch.zeros(shape, dtype=src.dtype).scatter_add(0, idx, out)
    return out / (gsum.index_select(0, index) + 1e-16)


def _expanded(index, source, dim):
    shape = [1] * source.dim()
    shape[dim] = -1
    return index.view(shape).expand_as(source)


def _index_add(self, dim, index, source, *, alpha=1):
    assert alpha == 1
    return self.scatter_add(dim, _expanded(index, source, dim), source)


def _index_add_(self, dim, index, source, *, alpha=1):
    assert alpha == 1
    return self.scatter_add_(dim, _expanded(index, source, dim), source)


def _bincount(x, weights=None, minlength=0):
    assert weights is None
    return torch.zeros(minlength, dtype=torch.long).scatter_add(0, x, torch.ones_like(x))


_layer_norm = torch.nn.functional.layer_norm


def _static_layer_norm(input, normalized_shape, weight=None, bias=None, eps=1e-5):
    """F.layer_norm with normalized_shape as constants: the cores pass query_x.size(-1), traced, which torch 2.2
    can't export; the hidden size is fixed, so the constant is exact."""
    return _layer_norm(input, tuple(int(s) for s in normalized_shape), weight, bias, eps)


def _export_normalize(input, p=2.0, dim=1, eps=1e-12, out=None):
    """F.normalize as x / max(sqrt(sum x^2), eps): torch 2.2 writes F.normalize's ReduceL2 in its pre-opset-18 form,
    which the checker rejects, while ReduceSum exports correctly (cosine attention)."""
    assert p == 2 and out is None
    return input / input.pow(2).sum(dim, keepdim=True).sqrt().clamp_min(eps)


def _register_bitwise():
    for aten, op in [('__and_', 'BitwiseAnd'), ('bitwise_and', 'BitwiseAnd'), ('__or_', 'BitwiseOr'),
                     ('bitwise_or', 'BitwiseOr'), ('__xor_', 'BitwiseXor'), ('bitwise_xor', 'BitwiseXor')]:
        register_custom_op_symbolic(f'aten::{aten}', (lambda o: lambda g, a, b: g.op(o, a, b))(op), OPSET)


@contextlib.contextmanager
def exportable_ops():
    """Swap in the exportable forms for the duration of the trace."""
    patched = [(m, 'softmax', _export_softmax) for m in list(sys.modules.values())
               if getattr(m, '__name__', '').startswith('watchmal.model') and getattr(m, 'softmax', None) is pyg_softmax]
    patched += [(torch.Tensor, 'index_add', _index_add), (torch.Tensor, 'index_add_', _index_add_),
                (torch, 'bincount', _bincount),
                (torch.nn.functional, 'layer_norm', _static_layer_norm),
                (torch.nn.functional, 'normalize', _export_normalize),
                # nn.MultiheadAttention's fused eval path (_native_multi_head_attention) has no ONNX form; torch
                # 2.2 has no switch for it, but skips it under make_fx tracing
                (torch.nn.modules.activation, '_is_make_fx_tracing', lambda: True)]
    saved = [(owner, name, getattr(owner, name)) for owner, name, _ in patched]
    try:
        for owner, name, fn in patched:
            setattr(owner, name, fn)
        yield
    finally:
        for owner, name, fn in saved:
            setattr(owner, name, fn)


# ---- The run's transforms and outputs ----

def inference_steps(cfg):
    """(kind, parameters) of the transforms the graph applies, in the config's order, and the hit selection."""
    steps, selection = [], []
    for key, t in cfg.data.transforms.transforms.items():
        kind = t._target_.rsplit('.', 1)[-1]
        if kind in INFERENCE_NOOP:
            continue
        if kind in HIT_SELECTION:
            selection.append(kind)
            continue
        if kind not in BUILT_IN:
            raise ValueError(f"transform {key} ({t._target_}) has no ONNX form here; add one before exporting")
        p = OmegaConf.to_container(t, resolve=True)
        if kind == 'Normalize' and any(p.get('target_apply_log', [False])):
            raise ValueError('Normalize target_apply_log is not supported')
        steps.append((kind, p))
    return steps, selection


def output_layout(cfg):
    """(number of classes, [(output name, [target names], unit)]) for the model's regression columns."""
    names = list(cfg.data.dataset.target_names)
    loss = cfg.tasks.train.loss
    num_classes = int(loss.num_classes) if 'num_classes' in loss else 0
    reg = names[1:] if num_classes else names
    groups, i = [], 0
    for name, cols, unit in OUTPUT_GROUPS:
        if reg[i:i + len(cols)] == cols:
            groups.append((name, cols, unit))
            i += len(cols)
    if i != len(reg):
        groups = [('regression', reg, 'as the targets')]
    return num_classes, groups


class ExportedModel(torch.nn.Module):
    """One event: raw hits -> the run's inference transforms -> the model -> physical outputs."""

    def __init__(self, model, steps, num_classes, groups, reg_min, reg_scale):
        super().__init__()
        self.model, self.steps, self.num_classes, self.groups = model, steps, num_classes, groups
        self.register_buffer('reg_min', torch.tensor(reg_min, dtype=torch.float32))
        self.register_buffer('reg_scale', torch.tensor(reg_scale, dtype=torch.float32))

    def forward(self, hits):
        x, extra = hits, {}
        for kind, p in self.steps:
            if kind == 'AddFeaturesInData':
                for i, name in enumerate(p['feature_names']):
                    lo, rng = p['min_vals'][i], p['max_vals'][i] - p['min_vals'][i] + p.get('eps', 1e-10)
                    if name == 'n_hits':
                        value = torch.ones_like(x[:, 0]).sum()
                    elif name == 'event_total_charge':
                        value = x[:, p['charge_index']].sum()
                    else:
                        raise ValueError(f'AddFeaturesInData feature {name} has no ONNX form here')
                    extra[name] = ((value - lo) / rng).reshape(1)
            else:   # Normalize
                hi, lo, eps = p['feat_norm'][0], p['feat_norm'][1], p.get('eps', 1e-8)
                logs = p.get('apply_log', [False])
                cols = []
                for j in range(x.shape[1]):
                    if j < len(logs) and logs[j]:
                        cols.append((x[:, j].log1p() - math.log1p(lo[j])) / (math.log1p(hi[j]) - math.log1p(lo[j]) + eps))
                    else:
                        cols.append((x[:, j] - lo[j]) / (hi[j] - lo[j] + eps))
                x = torch.stack(cols, dim=1)
        data = types.SimpleNamespace(x=x, batch=torch.zeros_like(x[:, 0], dtype=torch.long), num_graphs=1, **extra)
        out = self.model(data)
        outputs = []
        if self.num_classes:
            logits = out[:, :self.num_classes]
            outputs += [logits, torch.softmax(logits, dim=1)]
        reg = self.reg_min + self.reg_scale * out[:, self.num_classes:]
        i = 0
        for _, cols, _ in self.groups:
            outputs.append(reg[:, i:i + len(cols)])
            i += len(cols)
        return tuple(outputs)


def physical(out, num_classes, groups, reg_min, reg_scale):
    """The PyTorch model's normalised output, as the exported graph returns it."""
    logits = out[:, :num_classes]
    res = [logits.numpy(), torch.softmax(logits, dim=1).numpy()] if num_classes else []
    reg = reg_min + reg_scale * out[:, num_classes:].numpy()
    i = 0
    for _, cols, _ in groups:
        res.append(reg[:, i:i + len(cols)])
        i += len(cols)
    return res


def git_hash(path):
    try:
        return subprocess.check_output(['git', '-C', str(path), 'describe', '--always', '--dirty'],
                                       stderr=subprocess.DEVNULL).decode().strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return 'unknown'


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('run_dir', type=Path)
    ap.add_argument('--checkpoint', type=Path, help='default: the run\'s outputs/*_BEST.pth')
    ap.add_argument('--out', type=Path, help='default: <run_dir>/outputs/<model class>.onnx')
    ap.add_argument('--n-check', type=int, default=50, help='test events to check the export on')
    args = ap.parse_args()

    cfg = OmegaConf.load(args.run_dir / '.hydra' / 'config.yaml')
    ckpt_path = args.checkpoint or next((args.run_dir / 'outputs').glob('*_BEST.pth'))
    ckpt = torch.load(ckpt_path, map_location='cpu')
    model = instantiate(cfg.model, use_compile=False)
    model.load_state_dict(ckpt['state_dict'] if 'state_dict' in ckpt else ckpt)
    model.eval()
    model_name = cfg.model._target_.rsplit('.', 1)[-1]
    out_path = args.out or (args.run_dir / 'outputs' / f'{model_name}.onnx')

    steps, selection = inference_steps(cfg)
    num_classes, groups = output_layout(cfg)
    tnorm = [p for k, p in steps if k == 'Normalize'][0]['target_norm']
    tmax, tmin = (np.asarray(r, dtype=np.float32) for r in tnorm)
    first = 1 if num_classes else 0
    reg_min, reg_scale = tmin[first:], tmax[first:] - tmin[first:]
    wrapper = ExportedModel(model, steps, num_classes, groups, reg_min, reg_scale).eval()

    # Test events, raw, as Coral would pass them
    ds = instantiate(cfg.data.dataset.dataset_parameters, transforms=None)
    idxs = np.load(cfg.data.dataset.split_path)['test_idxs'][:args.n_check]
    with np.errstate(invalid='ignore'):     # the dataset's momentum from energy, for the few events with E < m
        events = [ds[int(i)] for i in idxs]
    feature_keys = list(cfg.data.dataset.dataset_parameters.feature_keys)

    # Export, tracing on the first event
    _register_bitwise()
    output_names = (['class_logits', 'class_probs'] if num_classes else []) + [g[0] for g in groups]
    with exportable_ops(), torch.no_grad(), warnings.catch_warnings():
        warnings.simplefilter('ignore')
        torch.onnx.export(wrapper, (events[0].x.float(),), str(out_path), opset_version=OPSET,
                          input_names=['hits'], output_names=output_names,
                          dynamic_axes={'hits': {0: 'n_hits'}})
    # A torch view's shape is literal, so a 0 in it is an empty dimension (e.g. no global tokens), where ONNX's
    # Reshape reads 0 as "copy this dimension" unless allowzero is set
    m = onnx.load(str(out_path))
    for node in m.graph.node:
        if node.op_type == 'Reshape':
            kept = [a for a in node.attribute if a.name != 'allowzero']
            del node.attribute[:]
            node.attribute.extend(kept + [onnx.helper.make_attribute('allowzero', 1)])
    onnx.save(m, str(out_path))

    # Check: onnxruntime on the raw hits against the PyTorch model with the config's own transforms
    transforms = [instantiate(t) for t in cfg.data.transforms.transforms.values()
                  if t._target_.rsplit('.', 1)[-1] in BUILT_IN]
    options = ort.SessionOptions()
    options.log_severity_level = 3      # errors only: its per-run shape warnings (symbolic dims) are harmless
    sess = ort.InferenceSession(str(out_path), options, providers=['CPUExecutionProvider'])
    diffs = {name: 0.0 for name in output_names}
    t_ort, refs = [], []
    for ev in events:
        d = ev.clone()
        for tf in transforms:
            d = tf(d)
        with torch.no_grad():
            ref = physical(model(Batch.from_data_list([d])), num_classes, groups, reg_min, reg_scale)
        t0 = time.perf_counter()
        got = sess.run(None, {'hits': ev.x.float().numpy()})
        t_ort.append(time.perf_counter() - t0)
        refs.append(ref)
        for name, r, g in zip(output_names, ref, got):
            diffs[name] = max(diffs[name], float(np.abs(r - g).max()))
    n_hits = [int(ev.x.shape[0]) for ev in events]
    print(f'checked on {len(events)} test events ({min(n_hits)}-{max(n_hits)} hits): max |onnx - torch| '
          + ', '.join(f'{k} {v:.2e}' for k, v in diffs.items())
          + f'; onnxruntime CPU {1e3 * np.median(t_ort):.1f} ms/event (median)')

    # Metadata
    maps = [t for t in cfg.data.transforms.transforms.values() if t._target_.rsplit('.', 1)[-1] == 'MapLabels']
    label_set = list(maps[0].label_set) if num_classes and maps else []
    meta = {
        'format': 'watchmal-onnx/1',
        'model': cfg.model._target_,
        'run_dir': str(args.run_dir.resolve()),
        'checkpoint': str(Path(ckpt_path).resolve()),
        'epoch': ckpt.get('epoch'), 'global_step': ckpt.get('global_step'),
        'watchmal_git': git_hash(Path(__file__).parent),
        'torch': torch.__version__, 'opset': OPSET,
        'input': {'name': 'hits', 'shape': ['n_hits', len(feature_keys)], 'dtype': 'float32',
                  'columns': feature_keys, 'units': {k: FEATURE_UNITS.get(k, f"as WatChMaL's '{k}'") for k in feature_keys},
                  'event': 'one event per call; raw hits as stored, no transform applied',
                  'hit_selection': selection},
        'outputs': ([{'name': name, 'shape': [1, num_classes], 'classes':
                      [H5_LABEL_NAMES.get(int(l), str(l)) for l in label_set]}
                     for name in ('class_logits', 'class_probs')] if num_classes else [])
                   + [{'name': n, 'shape': [1, len(c)], 'columns': c, 'unit': u} for n, c, u in groups],
        'built_in_transforms': [k for k, _ in steps],
        'check': {'events': len(events), 'max_abs_diff': diffs, 'ort_cpu_ms_per_event': 1e3 * float(np.median(t_ort))},
    }
    m = onnx.load(str(out_path))
    entry = m.metadata_props.add()
    entry.key, entry.value = 'watchmal', json.dumps(meta)
    onnx.save(m, str(out_path))
    out_path.with_suffix('.json').write_text(json.dumps(meta, indent=2))

    # Reference events for watchmal_inference's self_test: raw hits and the PyTorch model's outputs
    n_ref = min(N_REFERENCE_EVENTS, len(events))
    hits = [ev.x.float().numpy() for ev in events[:n_ref]]
    check_path = out_path.with_suffix('.check.npz')
    np.savez(check_path, hits=np.concatenate(hits), offsets=np.cumsum([0] + [len(h) for h in hits]),
             **{name: np.concatenate([r[k] for r in refs[:n_ref]]) for k, name in enumerate(output_names)})
    print(f'wrote {out_path}, {out_path.with_suffix(".json")} and {check_path}')


if __name__ == '__main__':
    main()
