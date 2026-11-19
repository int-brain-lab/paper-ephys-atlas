"""Package a trained model directory for the Hugging Face Hub, and optionally upload it.

Command-line front end to :mod:`ephys_atlas.publishing`. Takes a local model directory that holds
its weights and ``ephysatlas_model.json`` and makes it self-describing and self-testing: model card
(``README.md``), ``LICENSE``, a golden ``example/`` checked by the model's ``selftest()``, and
``checksums.json``.

Packaging is always safe to run. Uploading is opt-in and requires ``--upload`` plus a write-scoped
token in ``HF_TOKEN``; without both, this script only writes local files. Uploads are **always
private** -- make the repo public in the Hub UI once reviewed. ``predictions.pqt`` and the ``run/``
training scratch are never published.

The channel- and unit-level interpolation models are normally trained, packaged and uploaded in one
go by ``scripts/run_channel_model.py`` / ``scripts/run_unit_model.py``; this script is for
re-packaging or publishing an existing model directory.

Usage::

    # 1. package locally and self-test -- no network, no token
    python sources/scripts/publish_model_to_hf.py --model-dir <dir> --features <agg_full dir>

    # 2. upload to a PRIVATE repo, pushing main and tagging the model version
    HF_TOKEN=... python sources/scripts/publish_model_to_hf.py --model-dir <dir> \\
        --features <agg_full dir> --repo-id int-brain-lab/ea-decoder-channel-xgboost \\
        --revision 0.0.1 --upload
"""

import argparse
import logging
import os
import sys
from pathlib import Path

from ephys_atlas.publishing import (  # noqa: F401  (re-exported for callers of this script)
    CARD_RENDERERS,
    LICENSE_TEXT,
    _default_repo_id,
    _render_card,
    _values_classifier_card,
    _values_encoder_card,
    _values_transformer_card,
    _values_unit_card,
    build_encoder_example,
    build_example,
    build_transformer_example,
    build_unit_example,
    package_model,
    publish_model,
    read_index,
    write_card,
    write_example_and_selftest,
)

# Kept under their historical private names for existing callers.
_resolve_index = read_index
_write_example_and_selftest = write_example_and_selftest

logging.basicConfig(level=logging.INFO, format="%(levelname)-8s %(name)s: %(message)s")
_logger = logging.getLogger("publish_model_to_hf")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=None, help="local model directory")
    parser.add_argument(
        "--features", type=Path, default=None, help="agg_full dir to build example/ from"
    )
    parser.add_argument("--n-example-channels", type=int, default=500)
    parser.add_argument(
        "--method",
        default=None,
        help="unused; the semantic method label is recorded in the manifest at training time.",
    )
    parser.add_argument(
        "--repo-id",
        default=None,
        help="target Hugging Face repo, e.g. int-brain-lab/ea-encoder-channel. "
        "Required with --upload; otherwise only used in the model card's quickstart.",
    )
    parser.add_argument(
        "--revision", default=None, help="tag to publish under (default: the manifest's model_version)"
    )
    parser.add_argument(
        "--upload",
        action="store_true",
        help="actually push to the hub (requires HF_TOKEN with write scope)",
    )
    args = parser.parse_args(argv)

    if args.model_dir is None:
        parser.error("--model-dir is required")
    path_model = args.model_dir.resolve()
    try:
        package_model(
            path_model,
            repo_id=args.repo_id,
            revision=args.revision,
            features=args.features,
            n_examples=args.n_example_channels,
        )
    except FileNotFoundError as err:
        parser.error(str(err))

    if not args.upload:
        _logger.info("packaging only. Re-run with --upload (and HF_TOKEN set) to publish.")
        return 0
    token = os.environ.get("HF_TOKEN")
    if not token:
        _logger.error("--upload given but HF_TOKEN is not set; refusing to publish")
        return 1
    if not args.repo_id:
        _logger.error("--upload requires --repo-id; refusing to guess a destination")
        return 1
    publish_model(path_model, repo_id=args.repo_id, revision=args.revision, token=token)
    return 0


if __name__ == "__main__":
    sys.exit(main())
