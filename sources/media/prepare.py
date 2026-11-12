"""Prepare pinned scientific inputs without loading Datoviz or modifying upstream repos.

Run as ``PYTHONPATH=sources python -m media.prepare --help`` from the paper repository.
"""

import argparse
import gzip
import json
from pathlib import Path
import re
import platform
from importlib.metadata import version

import numpy as np

from .data import FEATURES, PreparedData, checked_path, sha256, write_bundle

RELEASE = "2026_W39-ibl-review-20261007-v1"
ROOT_HASHES = {
    "channels": "6adc9fa963196d6db829125c5ac869c49bec7622ec7397e8503965f79476a2b8",
    "volume": "99bcd4075943b86f62e5f0a5be5fbbc1ec439a4a797f9ed705e7b0a37a7e4c71",
}


def resource(root, spec):
    spec = spec.get("resource", spec)
    payload = checked_path(root, spec).read_bytes()
    codec = spec.get("codec", {}).get("name", "none")
    if codec == "gzip":
        payload = gzip.decompress(payload)
    elif codec != "none":
        raise ValueError(f"unsupported codec: {codec}")
    decoded_bytes = spec.get("codec", {}).get("decoded_bytes")
    if decoded_bytes is not None and len(payload) != decoded_bytes:
        raise ValueError("decoded resource size mismatch")
    return payload


def array_resource(root, spec):
    if spec.get("endianness", "little") != "little" or spec.get("order", "C") != "C":
        raise ValueError("unsupported scientific array encoding")
    return (
        np.frombuffer(
            resource(root, spec), dtype=np.dtype(spec["dtype"]).newbyteorder("<")
        )
        .reshape(spec["shape"])
        .copy()
    )


def release_roots(web_root):
    roots = {}
    manifests = {}
    for role, dataset in (
        ("channels", "ephys_atlas_channels"),
        ("volume", "ephys_atlas_volumes"),
    ):
        root = Path(web_root) / "data" / "releases" / dataset / RELEASE
        path = checked_path(
            root, {"path": "manifest.json", "sha256": ROOT_HASHES[role]}
        )
        roots[role], manifests[role] = root, json.loads(path.read_text())
    return roots, manifests


def source_manifest(root, manifest):
    source = next(
        s for s in manifest["provenance"]["sources"] if s.get("path") == "source.json"
    )
    return json.loads(resource(root, source))


def load_channels(directory, source):
    import pandas as pd

    directory = Path(directory)
    specs = {Path(s["path"]).name: s for s in source["files"]}
    frames = {}
    for name in ("channels.pqt", "raw_ephys_features_denoised.pqt"):
        descriptor = dict(specs[name], path=name)
        frames[name] = pd.read_parquet(checked_path(directory, descriptor))
    channels, features = (
        frames["channels.pqt"],
        frames["raw_ephys_features_denoised.pqt"],
    )
    if not channels.index.is_unique or not features.index.is_unique:
        raise ValueError("channel identities must be unique in both source tables")
    # Match the published index join and QC selection. This does not guarantee
    # anatomical containment: retained contacts can have source atlas_id == 0.
    frame = features.join(
        channels.drop(columns=list(set(features.columns) & set(channels.columns))),
        how="inner",
        validate="one_to_one",
    )
    label = "channel_labels" if "channel_labels" in frame else "labels"
    if label not in frame:
        raise ValueError("canonical source must contain channel QC labels")
    frame = frame.loc[frame[label] != 3]
    positions = frame[["x", "y", "z"]].to_numpy(dtype=np.float64) * 1e6
    values = {f: frame[f].to_numpy(dtype=np.float32, copy=True) for f in FEATURES}
    if not np.isfinite(positions).all() or np.max(np.abs(positions)) > 20000:
        raise ValueError(
            "channel coordinates are not finite metre-valued mouse brain positions"
        )
    return positions.astype(np.float32), values


def download_source(directory, source):
    """Download only required pinned objects using existing ONE credentials; never prompt."""
    from one.api import ONE
    from one.remote import aws

    one = ONE(mode="remote", silent=True)
    s3, bucket = aws.get_s3_from_alyx(alyx=one.alyx)
    if bucket != source["canonical_source"]["bucket"]:
        raise ValueError("configured ONE bucket differs from pinned source")
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    for spec in source["files"]:
        name = Path(spec["path"]).name
        if name not in {"channels.pqt", "raw_ephys_features_denoised.pqt"}:
            continue
        destination = directory / name
        if destination.exists():
            checked_path(directory, dict(spec, path=name))
            continue
        key = source["canonical_source"]["prefix"] + name
        aws.s3_download_file(
            key, destination, s3=s3, bucket_name=bucket, overwrite=False
        )
        checked_path(directory, dict(spec, path=name))


def load_regional(root, manifest, channel_values=None):
    parcellation = next(p for p in manifest["parcellations"] if p["id"] == "allen")
    ids = array_resource(root, parcellation["region_index"])
    values, ranges = {}, {}
    for f in FEATURES:
        entry = next(e for e in manifest["features"] if e["id"] == f)
        feature_path = checked_path(root, entry["descriptor"]["resource"])
        feature = json.loads(feature_path.read_text())
        regional = next(
            p
            for p in feature["representations"]["regional"]["parcellations"]
            if p["parcellation_id"] == "allen"
        )
        values[f] = array_resource(feature_path.parent, regional["values"])
        statistics = json.loads(resource(feature_path.parent, regional["statistics"]))
        ranges[f] = (statistics["global"]["q05"], statistics["global"]["q95"])
        if channel_values is not None:
            finite = channel_values[f][np.isfinite(channel_values[f])]
            if len(finite) != statistics["global"]["count"]:
                raise ValueError(
                    f"channel population does not match published statistics: {f}"
                )
            # Source float64 quantiles are authoritative; float32 rendering arrays
            # introduce only expected rounding, never a second transform.
            if not np.allclose(
                np.quantile(finite, [0.05, 0.95]), ranges[f], rtol=2e-6, atol=1e-9
            ):
                raise ValueError(
                    f"channel values disagree with published quantiles: {f}"
                )
    return ids, values, ranges


def load_prediction(root, manifest):
    entry = next(e for e in manifest["features"] if e["id"] == "rms_lf")
    path = checked_path(root, entry["descriptor"]["resource"])
    feature = json.loads(path.read_text())["representations"]["volume"]
    grid = feature["grid"]
    if (
        grid["reference_space_id"] != "allen-ccf-2017"
        or grid["world_axes"] != ["ml", "ap", "dv"]
        or feature["validity"]["outside_value"] != 0
    ):
        raise ValueError("unexpected prediction coordinate or validity contract")
    index = json.loads(resource(path.parent, feature["encoding"]["resource_index"]))
    volume = np.empty(grid["shape"], dtype=np.float32)
    covered = np.zeros(grid["shape"][0], dtype=bool)
    for pack in index["packs"]:
        if pack["axis"] != "i0":
            continue
        start, stop = pack["first_slice"], pack["first_slice"] + pack["slice_count"]
        if start < 0 or stop > len(covered) or np.any(covered[start:stop]):
            raise ValueError("overlapping or out-of-bounds prediction pack")
        decoded = pack["decoded"]
        if decoded["storage_axes"] != ["i0", "i1", "i2"] or decoded["shape"] != [
            stop - start,
            *grid["shape"][1:],
        ]:
            raise ValueError("prediction pack axes mismatch")
        volume[start:stop] = array_resource(
            path.parent, dict(decoded, resource=pack["resource"])
        )
        covered[start:stop] = True
    if not covered.all():
        raise ValueError("incomplete prediction volume")
    return volume, np.array(grid["index_to_world_um"]).reshape(4, 4)


def load_anatomy(pack):
    pack = Path(pack)
    manifest = json.loads((pack / "manifest.json").read_text())
    if (
        manifest["reference_space_id"] != "allen-ccf-2017"
        or manifest["grid"]["array_axes"] != ["ap", "ml", "dv"]
        or manifest["grid"]["world_units"] != "um"
    ):
        raise ValueError("unexpected anatomy axes or units")
    spec = manifest["volumes"]["annotation"]
    raw = gzip.decompress(checked_path(pack, spec).read_bytes())
    import hashlib

    if (
        len(raw) != spec["decoded_bytes"]
        or hashlib.sha256(raw).hexdigest() != spec["decoded_sha256"]
    ):
        raise ValueError("annotation decoded integrity mismatch")
    annotation = (
        np.frombuffer(raw, dtype="<u2").reshape(manifest["grid"]["shape"]).copy()
    )
    regions = json.loads(resource(pack, manifest["region_catalog"]))["mappings"][
        "allen"
    ]
    ids = np.zeros(max(r["idx"] for r in regions) + 1, dtype=np.int32)
    for r in regions:
        ids[r["idx"]] = r["atlas_id"]
    return (
        annotation,
        ids,
        np.array(manifest["grid"]["index_to_world_um"]).reshape(4, 4),
    )


def palette_from_web(web_root):
    path = Path(web_root) / "web/src/application/colormap-palettes.ts"
    match = re.search(r"viridis:\s*'([0-9a-f]+)'", path.read_text())
    if not match or len(match[1]) != 256 * 6:
        raise ValueError("website Viridis LUT is not exactly 256 RGB colors")
    return np.frombuffer(bytes.fromhex(match[1]), dtype=np.uint8).reshape(
        256, 3
    ).copy(), sha256(path)


def prepare_envelope(
    annotation, anatomy_affine, *, variant="source-native", source=None
):
    """Select the shared Allen display default or an explicit voxel diagnostic."""
    if variant == "source-native":
        if source is None:
            raise ValueError(
                "source-native envelope requires --envelope-source; prepare the shared Allen asset first"
            )
        from dataclasses import asdict
        from ibl_anatomy import load_surface_asset

        surface = load_surface_asset(source)
        if surface.asset.reference_space_id != "allen-ccf-2017":
            raise ValueError("envelope reference space differs from the media atlas")
        return (
            (surface.positions_um, surface.normals, surface.indices),
            {
                "variant": variant,
                "reference_space_id": surface.asset.reference_space_id,
                "asset": asdict(surface.asset),
                "purpose": "Allen reference display envelope; scientific masks remain annotation-based",
            },
        )
    if variant != "annotation-boundary":
        raise ValueError("unsupported envelope variant")
    if source is not None:
        raise ValueError("--envelope-source applies only to source-native envelopes")
    from .envelope import brain_envelope
    import skimage

    return (
        brain_envelope(annotation, anatomy_affine),
        {
            "variant": variant,
            "reference_space_id": "allen-ccf-2017",
            "source": "verified annotation source indices != 0",
            "algorithm": "skimage.measure.marching_cubes, level 0.5, one-voxel exterior padding",
            "skimage_version": skimage.__version__,
            "smoothing": False,
            "decimation": False,
            "resolution_um": 50,
            "purpose": "explicit annotation-boundary diagnostic envelope",
        },
    )


def prepare(args):
    roots, manifests = release_roots(args.web_root)
    source = source_manifest(roots["channels"], manifests["channels"])
    if args.download_source:
        download_source(args.channel_source, source)
    if manifests["channels"]["provenance"]["recipe"]["feature_mode"] != "denoised":
        raise ValueError("pinned release no longer selects denoised channels")
    positions, values = load_channels(args.channel_source, source)
    ids, regional, ranges = load_regional(
        roots["channels"], manifests["channels"], values
    )
    annotation, annotation_ids, anatomy_affine = load_anatomy(args.anatomy_pack)
    prediction, prediction_affine = load_prediction(
        roots["volume"], manifests["volume"]
    )
    palette, palette_hash = palette_from_web(args.web_root)
    provenance = {
        "release": RELEASE,
        "root_manifest_sha256": ROOT_HASHES,
        "source": source,
        "channel_population": "channel_labels != 3, index inner join",
        "channel_positions": "source x/y/z metres multiplied by 1e6; bilateral retained",
        "features": "identity; RMS already dB rel V; signed amplitude retained",
        "regional": "published arithmetic means; IDs folded -abs(id)",
        "prediction": "published learned volume, zero outside",
        "palette_source_sha256": palette_hash,
        "range_policy": "published channel global q05/q95 shared across representations",
        "anatomy_manifest_sha256": sha256(Path(args.anatomy_pack) / "manifest.json"),
    }
    data = PreparedData(
        positions,
        values,
        ids,
        regional,
        annotation,
        annotation_ids,
        anatomy_affine,
        prediction,
        prediction_affine,
        ranges,
        palette,
        provenance,
        Path(args.mesh_pack),
    )
    shell, provenance["brain_envelope"] = prepare_envelope(
        annotation,
        anatomy_affine,
        variant=args.envelope,
        source=args.envelope_source,
    )
    data.brain_positions_um, data.brain_normals, data.brain_indices = shell
    provenance["unit_overlay"] = {
        "rms_lf": "dB rel. V",
        "rms_ap": "dB rel. V",
        "spike_amplitude": "V",
        "authority": "W39 RMS release descriptors and ibleatools waveform feature definition",
        "definition_repository": "int-brain-lab/ibleatools",
        "definition_commit": "9256bcb77d394fe72238b94b071c973a6ad7f924",
        "definition_path": "src/ephysatlas/features.py:ModelSpikeSharedFeatures.spike_amplitude",
        "note": "Local label overlay; published W39 amplitude unit metadata is absent. This newer definition does not change the source values or the release's scientific-code pin.",
    }
    provenance["preparation_environment"] = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "numpy": np.__version__,
        "pandas": version("pandas"),
        "pyarrow": version("pyarrow"),
        **(
            {"scikit_image": version("scikit-image")}
            if args.envelope == "annotation-boundary"
            else {}
        ),
    }
    provenance["preparation_code_sha256"] = {
        name: sha256(Path(__file__).with_name(name))
        for name in ("prepare.py", "data.py", "envelope.py")
    }
    return write_bundle(data, args.output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("web-root", "channel-source", "anatomy-pack", "mesh-pack", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument(
        "--envelope",
        choices=("source-native", "annotation-boundary"),
        default="source-native",
        help="Allen reference display default, or an explicit voxel boundary",
    )
    parser.add_argument(
        "--envelope-source",
        type=Path,
        help="Verified Allen root OBJ or materialized surface directory (offline)",
    )
    parser.add_argument(
        "--download-source",
        action="store_true",
        help="acquire the two exact W39 parquets using existing ONE credentials",
    )
    args = parser.parse_args()
    try:
        print(prepare(args))
    except (ValueError, FileNotFoundError, ImportError) as error:
        parser.exit(1, f"Preparation failed: {error}\n")


if __name__ == "__main__":
    main()
