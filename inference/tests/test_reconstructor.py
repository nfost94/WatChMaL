"""watchmal_inference on a small stand-in model (built here with onnx.helper, in the exported models' layout:
one hits input, class_probs / momentum / vertex / vertex_time outputs, metadata in metadata_props), and, when
WATCHMAL_ONNX_MODEL names a real export, that model's self_test."""
import json
import os

import numpy as np
import pytest

onnx = pytest.importorskip("onnx")
from onnx import TensorProto, helper, numpy_helper  # noqa: E402

from watchmal_inference import FORMAT, Reconstructor, Result  # noqa: E402

COLUMNS = ["time", "charge", "x", "y", "z"]
RNG = np.random.default_rng(0)
W = {name: RNG.normal(size=(5, k)).astype(np.float32)
     for name, k in [("class_probs", 3), ("momentum", 3), ("vertex", 3), ("vertex_time", 1)]}


def metadata(fmt=FORMAT):
    return {"format": fmt,
            "input": {"name": "hits", "columns": COLUMNS, "units": {"time": "ns", "charge": "p.e."},
                      "hit_selection": []},
            "outputs": [{"name": "class_logits", "classes": ["gamma", "electron", "muon"]},
                        {"name": "class_probs", "classes": ["gamma", "electron", "muon"]},
                        {"name": "momentum"}, {"name": "vertex"}, {"name": "vertex_time"}]}


def reference(hits):
    """The stand-in's outputs in numpy: each a linear map of the hits' column sums (class_probs the logits'
    softmax)."""
    s = hits.sum(0, keepdims=True)
    out = {name: s @ w for name, w in W.items()}
    out["class_logits"] = out["class_probs"]
    e = np.exp(out["class_logits"] - out["class_logits"].max())
    out["class_probs"] = e / e.sum()
    return out


def write_model(path, meta=None):
    nodes = [helper.make_node("ReduceSum", ["hits", "axes"], ["s"], keepdims=1)]
    inits = [numpy_helper.from_array(np.array([0], dtype=np.int64), "axes")]
    outputs = [helper.make_tensor_value_info("class_logits", TensorProto.FLOAT, [1, 3])]
    for name, w in W.items():
        inits.append(numpy_helper.from_array(w, f"w_{name}"))
        target = "class_logits" if name == "class_probs" else name
        nodes.append(helper.make_node("MatMul", ["s", f"w_{name}"], [target]))
        outputs.append(helper.make_tensor_value_info(name, TensorProto.FLOAT, [1, w.shape[1]]))
    nodes.append(helper.make_node("Softmax", ["class_logits"], ["class_probs"], axis=1))
    graph = helper.make_graph(nodes, "standin", [helper.make_tensor_value_info("hits", TensorProto.FLOAT, ["n", 5])],
                              outputs, inits)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)])
    model.ir_version = 8
    if meta is not None:
        entry = model.metadata_props.add()
        entry.key, entry.value = "watchmal", json.dumps(meta)
    onnx.save(model, str(path))
    return path


@pytest.fixture
def model(tmp_path):
    return write_model(tmp_path / "standin.onnx", metadata())


def event(n=200):
    return RNG.normal(size=(n, 5)).astype(np.float32)


def test_outputs_match_reference(model):
    reco = Reconstructor(model)
    hits = event()
    result, ref = reco(hits), reference(hits)
    for name in list(W) + ["class_logits"]:
        np.testing.assert_allclose(result[name], ref[name][0], rtol=1e-5, atol=1e-5)
    assert list(result.class_probs) == ["gamma", "electron", "muon"]
    assert reco.inputs[0] == ("time", "ns") and reco.hit_selection == []


def test_table_input_by_column_name(model):
    reco = Reconstructor(model)
    hits = event()
    table = {"t": hits[:, 0], "q": hits[:, 1], "x": hits[:, 2], "y": hits[:, 3], "z": hits[:, 4]}
    by_name = reco(table, columns={"time": "t", "charge": "q"})
    np.testing.assert_array_equal(by_name["momentum"], reco(hits)["momentum"])


def test_derived_momentum_quantities(model):
    result = Reconstructor(model)(event())
    d = result.direction
    assert np.isclose(np.linalg.norm(d), 1.0)
    assert np.isclose(result.p, np.linalg.norm(result.momentum))
    assert np.isclose(np.cos(result.theta), d[2])
    assert 0.0 <= result.phi < 2 * np.pi
    assert np.isclose(np.cos(result.phi) * np.sin(result.theta), d[0], atol=1e-6)
    assert np.isclose(np.sin(result.phi) * np.sin(result.theta), d[1], atol=1e-6)


def test_log_odds(model):
    result = Reconstructor(model)(event())
    probs, logits = result.class_probs, result.class_logits
    assert np.isclose(result.log_odds("electron", "muon"), logits["electron"] - logits["muon"])
    assert np.isclose(result.log_odds("electron", "muon"), np.log(probs["electron"] / probs["muon"]), rtol=1e-4, atol=1e-5)


def test_log_odds_exact_where_probabilities_saturate():
    # logits 140 apart: the float32 probability underflows to 0 (e^-140 is below float32's smallest denormal), the
    # log odds stay exact
    logits = np.array([0.0, 70.0, -70.0], dtype=np.float32)
    e = np.exp(logits - logits.max())
    result = Result({"class_logits": logits, "class_probs": (e / e.sum()).astype(np.float32)},
                    ["gamma", "electron", "muon"])
    assert result.class_probs["muon"] == 0.0
    assert result.log_odds("electron", "muon") == 140.0


@pytest.mark.parametrize("bad",[np.zeros((0, 5)), np.zeros((10, 4)), np.full((10, 5), np.nan)])
def test_bad_hits_refused(model, bad):
    with pytest.raises(ValueError):
        Reconstructor(model)(bad.astype(np.float32))


def test_missing_or_wrong_metadata_refused(tmp_path):
    with pytest.raises(ValueError, match="no WatChMaL metadata"):
        Reconstructor(write_model(tmp_path / "bare.onnx"))
    with pytest.raises(ValueError, match="format"):
        Reconstructor(write_model(tmp_path / "old.onnx", metadata("watchmal-onnx/0")))


def test_sidecar_json_metadata(tmp_path):
    path = write_model(tmp_path / "bare.onnx")
    path.with_suffix(".json").write_text(json.dumps(metadata()))
    assert Reconstructor(path).classes == ["gamma", "electron", "muon"]


def test_self_test(model):
    events = [event(n) for n in (50, 300, 7)]
    refs = [reference(h) for h in events]
    check = {"hits": np.concatenate(events), "offsets": np.cumsum([0] + [len(h) for h in events])}
    check.update({name: np.concatenate([r[name] for r in refs]) for name in list(W) + ["class_logits"]})
    np.savez(model.with_suffix(".check.npz"), **check)
    reco = Reconstructor(model)
    assert max(reco.self_test().values()) < 1e-4
    check["momentum"] = check["momentum"] + 1.0
    np.savez(model.with_suffix(".check.npz"), **check)
    with pytest.raises(AssertionError, match="momentum"):
        reco.self_test()


@pytest.mark.skipif(not os.environ.get("WATCHMAL_ONNX_MODEL"), reason="set WATCHMAL_ONNX_MODEL to an exported .onnx")
def test_exported_model_self_test():
    reco = Reconstructor(os.environ["WATCHMAL_ONNX_MODEL"])
    print(reco.self_test())
