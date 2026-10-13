"""CPU contract checks, using explicitly synthetic miniature inputs."""

import hashlib
import json

import numpy as np
import pytest

from media.data import FEATURES, PreparedData, load_bundle, write_bundle
from media.prepare import load_channels, load_prediction


def tiny_data(tmp_path):
    mesh = tmp_path / "mesh"
    mesh.mkdir()
    (mesh / "synthetic.bin").write_bytes(b"synthetic-test-geometry")
    payload = (mesh / "synthetic.bin").read_bytes()
    (mesh / "manifest.json").write_text(
        json.dumps(
            {
                "coordinate_system": {"units": "um", "world_axes": ["ml", "ap", "dv"]},
                "lods": [
                    {
                        "resource": {
                            "path": "synthetic.bin",
                            "bytes": len(payload),
                            "sha256": hashlib.sha256(payload).hexdigest(),
                        }
                    }
                ],
            }
        )
    )
    prediction_affine = np.array(
        [[50, 0, 0, -50], [0, -50, 0, 50], [0, 0, -50, 0], [0, 0, 0, 1]], dtype=float
    )
    anatomy_affine = prediction_affine @ np.eye(4)[[1, 0, 2, 3]]
    return PreparedData(
        np.array([[-50, 0, -50], [50, 0, -50]], dtype=np.float32),
        {f: np.array([-90, -80], dtype=np.float32) for f in FEATURES},
        np.array([-1], dtype=np.int32),
        {f: np.array([-85], dtype=np.float32) for f in FEATURES},
        np.ones((3, 2, 4), dtype=np.uint16),
        np.array([0, -1], dtype=np.int32),
        anatomy_affine,
        np.full((2, 3, 4), -85, dtype=np.float32),
        prediction_affine,
        {f: (-95, -75) for f in FEATURES},
        np.zeros((256, 3), dtype=np.uint8),
        {"synthetic": True},
        mesh,
    )


def test_roundtrip_owns_arrays_and_preserves_bilateral_signed_values(tmp_path):
    original = tiny_data(tmp_path)
    original.values["spike_amplitude"][:] = [-0.001, 0.002]
    loaded = load_bundle(write_bundle(original, tmp_path / "bundle"))
    assert loaded.positions_um[:, 0].tolist() == [-50, 50]
    np.testing.assert_array_equal(loaded.values["rms_lf"], [-90, -80])
    np.testing.assert_array_equal(
        loaded.values["spike_amplitude"], original.values["spike_amplitude"]
    )
    assert loaded.positions_um.flags.owndata
    assert loaded.annotation.flags.owndata
    assert loaded.values["rms_lf"].flags.owndata


def test_bundle_corruption_rejected(tmp_path):
    path = write_bundle(tiny_data(tmp_path), tmp_path / "bundle")
    resource = path.parent / "prediction.npy"
    resource.write_bytes(resource.read_bytes()[:-1] + b"!")
    with pytest.raises(ValueError, match="SHA256"):
        load_bundle(path)


def test_grid_mismatch_rejected(tmp_path):
    data = tiny_data(tmp_path)
    data.prediction_affine[1, 3] += 50
    with pytest.raises(ValueError, match="grids do not match"):
        data.validate()


def test_annotation_lut_bounds_rejected(tmp_path):
    data = tiny_data(tmp_path)
    data.annotation[0, 0, 0] = 20
    with pytest.raises(ValueError, match="absent from ID LUT"):
        data.validate()


def test_channels_align_by_identity_not_row_order(tmp_path):
    pd = pytest.importorskip("pandas")
    pytest.importorskip("pyarrow")
    channels = pd.DataFrame(
        {"x": [-0.001, 0.001, 0.002], "y": [0, 0, 0], "z": [-0.001] * 3},
        index=[10, 20, 30],
    )
    features = pd.DataFrame(
        {
            "channel_labels": [0, 3, 0],
            "rms_lf": [-80, -70, -90],
            "rms_ap": [-60, -50, -70],
            "spike_amplitude": [-0.002, -0.003, -0.001],
        },
        index=[20, 30, 10],
    )
    source = {"files": []}
    for name, frame in (
        ("channels.pqt", channels),
        ("raw_ephys_features_denoised.pqt", features),
    ):
        path = tmp_path / name
        frame.to_parquet(path)
        source["files"].append(
            {
                "path": name,
                "bytes": path.stat().st_size,
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }
        )
    positions, values = load_channels(tmp_path, source)
    np.testing.assert_array_equal(positions[:, 0], [1000, -1000])
    np.testing.assert_array_equal(values["rms_lf"], [-80, -90])
    assert values["spike_amplitude"][0] < 0
    source["files"][0]["sha256"] = "0" * 64
    with pytest.raises(ValueError, match="SHA256"):
        load_channels(tmp_path, source)


def test_prediction_pack_coverage_and_axis_order(tmp_path):
    def save_resource(name, payload):
        path = tmp_path / name
        path.write_bytes(payload)
        return {
            "path": name,
            "bytes": len(payload),
            "sha256": hashlib.sha256(payload).hexdigest(),
        }

    block = np.arange(12, dtype="<f2").reshape(2, 3, 2)
    pack = {
        "axis": "i0",
        "first_slice": 0,
        "slice_count": 2,
        "decoded": {
            "dtype": "float16",
            "endianness": "little",
            "order": "C",
            "storage_axes": ["i0", "i1", "i2"],
            "shape": [2, 3, 2],
        },
        "resource": save_resource("pack.bin", block.tobytes()),
    }

    def manifest_with(packs):
        index = save_resource("index.json", json.dumps({"packs": packs}).encode())
        feature = {
            "representations": {
                "volume": {
                    "grid": {
                        "shape": [2, 3, 2],
                        "reference_space_id": "allen-ccf-2017",
                        "world_axes": ["ml", "ap", "dv"],
                        "index_to_world_um": np.eye(4).ravel().tolist(),
                    },
                    "validity": {"outside_value": 0},
                    "encoding": {"resource_index": {"resource": index}},
                }
            }
        }
        descriptor = save_resource("feature.json", json.dumps(feature).encode())
        return {"features": [{"id": "rms_lf", "descriptor": {"resource": descriptor}}]}

    volume, affine = load_prediction(tmp_path, manifest_with([pack]))
    np.testing.assert_array_equal(volume, block)
    assert volume.dtype == np.float32
    with pytest.raises(ValueError, match="incomplete"):
        load_prediction(tmp_path, manifest_with([]))
    with pytest.raises(ValueError, match="overlapping"):
        load_prediction(tmp_path, manifest_with([pack, pack]))


def test_mesh_resource_mutation_rejected(tmp_path):
    path = write_bundle(tiny_data(tmp_path), tmp_path / "bundle")
    (tmp_path / "mesh/synthetic.bin").write_bytes(b"corrupted")
    with pytest.raises(ValueError, match="byte count"):
        load_bundle(path)
