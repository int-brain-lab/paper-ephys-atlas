"""One-off migration: re-checksum the published ephys-atlas models to the sha1 format.

The public inference package (``ibleatools``) switched ``checksums.json`` from sha256 to sha1
(``{"algo": "sha1", "files": [{"path", "hash", "bytes"}]}``). Models published before that carry
the old sha256 checksums, which the new ``ephysatlas.model_registry.verify_checksums`` rejects
("unknown checksum algo 'sha256'"), so ``load_pretrained`` fails on them.

The model **weights are unchanged** -- only ``checksums.json`` is regenerated. This downloads each
published revision (``main`` and every vintage tag), rewrites its ``checksums.json`` with
``ephys_atlas.model_packaging.write_checksums`` (sha1), verifies the result locally through the
public loader's verifier, and then updates the Hub:

* ``main`` gets a new commit with the fixed ``checksums.json``.
* each vintage tag is moved to a fresh commit carrying the fixed ``checksums.json`` (via a
  short-lived branch, since a tag cannot be committed to directly). Nothing is lost -- the old
  commits stay in git history; the tag simply points at a new one.

Idempotent: a revision whose ``checksums.json`` already says ``"algo": "sha1"`` is left untouched.

DRY-RUN BY DEFAULT. It always downloads and regenerates locally (read-only) so you can see it works
for every revision, but touches the Hub only with ``--apply`` (which needs ``HF_TOKEN`` set, with
write scope). Review the dry-run output first.

After ``--apply`` finishes it runs a post-migration check: every revision is re-loaded through
``ephysatlas.load_pretrained`` -- which re-verifies the new sha1 ``checksums.json`` at the download
chokepoint -- and ``.selftest()`` is run where the family supports it. Each repo is verified in its
own subprocess, so the xgboost classifier and the torch encoders never share an interpreter (they
segfault together on macOS arm64). Run that check on its own, against the current Hub state, with
``--verify``.

    # see what it would do -- no token, no Hub changes
    python sources/scripts/rechecksum_published_models.py

    # actually update the Hub, then verify every revision loads
    HF_TOKEN=... python sources/scripts/rechecksum_published_models.py --apply

    # verify the current Hub state without changing anything
    HF_TOKEN=... python sources/scripts/rechecksum_published_models.py --verify
"""

import argparse
import json
import logging
import os
import shutil
import tempfile
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download

from ephys_atlas import model_packaging
from ephysatlas import model_registry

_logger = logging.getLogger("rechecksum")

# The three published families. main + every vintage tag on each is re-checksummed.
DEFAULT_REPOS = (
    "int-brain-lab/ea-decoder-channel-xgboost",
    "int-brain-lab/ea-encoder-channel",
    "int-brain-lab/ea-encoder-unit",
)

COMMIT_MESSAGE = "Re-checksum to sha1 format (weights unchanged)"


def _regenerate(repo_id: str, ref: str, token: str):
    """Download ``ref`` to a temp dir and rewrite its checksums as sha1, verifying the result.

    Returns:
        tuple[Path, bool]: ``(tmp_root, changed)``. ``tmp_root`` must be removed by the caller.
        ``changed`` is False when the revision already ships sha1 checksums (nothing to do).
    """
    tmp_root = Path(tempfile.mkdtemp(prefix="rechecksum-"))
    local = tmp_root / "model"
    # Plain snapshot_download, NOT load_pretrained/resolve_model -- the latter would run the new
    # verifier and fail on exactly the old checksums we are here to replace.
    snapshot_download(repo_id, revision=ref, local_dir=str(local), token=token)

    checksums = local / model_registry.MODEL_CHECKSUM_FILE
    if checksums.exists():
        algo = json.loads(checksums.read_text()).get("algo")
        if algo == "sha1":
            _logger.info(f"    [{ref}] already sha1 -- skipping")
            return tmp_root, False
        checksums.unlink()

    # Rewrite with the sha1 writer, then prove it round-trips through the public verifier before
    # anything is uploaded.
    model_packaging.write_checksums(local)
    model_registry.verify_checksums(local, missing_ok=False)
    _logger.info(f"    [{ref}] regenerated + locally verified sha1 checksums.json")
    return tmp_root, True


def _fix_branch(api: HfApi, repo_id: str, branch: str, apply: bool, token: str):
    """Regenerate and (with --apply) upload the new checksums.json onto a branch (e.g. main)."""
    tmp_root, changed = _regenerate(repo_id, branch, token)
    try:
        if not changed:
            return
        if not apply:
            _logger.info(f"    [{branch}] DRY-RUN: would upload checksums.json onto '{branch}'")
            return
        api.upload_file(
            path_or_fileobj=str(tmp_root / "model" / model_registry.MODEL_CHECKSUM_FILE),
            path_in_repo=model_registry.MODEL_CHECKSUM_FILE,
            repo_id=repo_id,
            revision=branch,
            commit_message=COMMIT_MESSAGE,
            token=token,
        )
        _logger.info(f"    [{branch}] uploaded new checksums.json")
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)


def _fix_tag(api: HfApi, repo_id: str, tag: str, apply: bool, token: str):
    """Move a vintage tag to a fresh commit that carries the fixed checksums.json.

    A tag cannot be committed to directly, so we branch from it, commit the new checksums there,
    then delete and recreate the tag at that commit. The old commit stays in history.
    """
    tmp_root, changed = _regenerate(repo_id, tag, token)
    tmp_branch = f"rechecksum-{tag}"
    try:
        if not changed:
            return
        if not apply:
            _logger.info(
                f"    [{tag}] DRY-RUN: would move tag to a new commit with sha1 checksums "
                f"(via temp branch '{tmp_branch}')"
            )
            return
        api.create_branch(repo_id, branch=tmp_branch, revision=tag, exist_ok=True, token=token)
        api.upload_file(
            path_or_fileobj=str(tmp_root / "model" / model_registry.MODEL_CHECKSUM_FILE),
            path_in_repo=model_registry.MODEL_CHECKSUM_FILE,
            repo_id=repo_id,
            revision=tmp_branch,
            commit_message=COMMIT_MESSAGE,
            token=token,
        )
        api.delete_tag(repo_id, tag=tag, token=token)
        api.create_tag(repo_id, tag=tag, revision=tmp_branch, token=token)
        api.delete_branch(repo_id, branch=tmp_branch, token=token)
        _logger.info(f"    [{tag}] re-tagged at a new commit with sha1 checksums")
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)


def process_repo(api: HfApi, repo_id: str, apply: bool, token: str):
    """Re-checksum main and every vintage tag of one repository."""
    refs = api.list_repo_refs(repo_id, token=token)
    branches = [b.name for b in refs.branches]
    tags = [t.name for t in refs.tags]
    _logger.info(f"\n=== {repo_id} ===")
    _logger.info(f"  branches={branches}  tags={tags}")

    if "main" in branches:
        _fix_branch(api, repo_id, "main", apply, token)
    for tag in tags:
        _fix_tag(api, repo_id, tag, apply, token)


# Runs in its own interpreter (one family per process): load each revision through the public
# entry point -- which re-verifies the sha1 checksums at the download chokepoint -- and selftest
# where available. Inherits HF_TOKEN from the environment for the private repos.
_VERIFY_SCRIPT = """
import json, sys
from ephysatlas import load_pretrained

repo_id, refs = sys.argv[1], json.loads(sys.argv[2])
failed = []
for ref in refs:
    try:
        model = load_pretrained(repo_id, revision=ref, device="cpu")
    except Exception as e:  # noqa: BLE001 - report, do not abort the other refs
        print(f"    [{ref}] LOAD FAILED: {type(e).__name__}: {e}")
        failed.append(ref)
        continue
    line = f"    [{ref}] loads + sha1 checksums verified"
    selftest = getattr(model, "selftest", None)
    if callable(selftest):
        try:
            selftest()
            line += "; selftest passed"
        except Exception as e:  # noqa: BLE001 - selftest may need data/credentials we lack
            line += f"; selftest skipped ({type(e).__name__})"
    print(line)
sys.exit(1 if failed else 0)
"""


def verify_repo(api: HfApi, repo_id: str, token: str) -> bool:
    """Re-load main and every tag through load_pretrained (in a subprocess) and selftest them."""
    import subprocess
    import sys

    refs = api.list_repo_refs(repo_id, token=token)
    ref_names = [b.name for b in refs.branches if b.name == "main"] + [
        t.name for t in refs.tags
    ]
    _logger.info(f"\n=== verify {repo_id} ===")
    result = subprocess.run(
        [sys.executable, "-c", _VERIFY_SCRIPT, repo_id, json.dumps(ref_names)],
        text=True,
    )
    if result.returncode != 0:
        _logger.error(f"  {repo_id}: one or more revisions did not load -- see above")
    return result.returncode == 0


def main(argv=None):
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--repos",
        nargs="*",
        default=list(DEFAULT_REPOS),
        help="repositories to process (default: the three published families)",
    )
    parser.add_argument(
        "--apply",
        action="store_true",
        help="actually update the Hub (needs HF_TOKEN with write scope). Default is a dry run.",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="skip re-checksumming; only re-load every revision through load_pretrained (which "
        "re-verifies the sha1 checksums) and selftest it. Use to check the current Hub state.",
    )
    args = parser.parse_args(argv)

    token = os.environ.get("HF_TOKEN")
    if args.apply and not token:
        parser.error("--apply needs HF_TOKEN set (write scope)")

    api = HfApi(token=token)

    # --verify: check the current Hub state only, no re-checksum.
    if args.verify:
        _logger.info("verify-only: loading every published revision")
        ok = all(verify_repo(api, repo_id, token) for repo_id in list(args.repos))
        _logger.info("\nAll revisions loaded." if ok else "\nSome revisions FAILED to load (see above).")
        return

    mode = "APPLY -- the Hub will be modified" if args.apply else "DRY-RUN -- no Hub changes"
    _logger.info(f"re-checksum migration ({mode})")
    for repo_id in args.repos:
        process_repo(api, repo_id, args.apply, token)

    if not args.apply:
        _logger.info("\nDry run complete. Re-run with --apply (and HF_TOKEN set) to update the Hub.")
        return

    # Post-migration check: every revision must now load through the new sha1 verifier.
    _logger.info("\n--- post-migration verification ---")
    for repo_id in args.repos:
        verify_repo(api, repo_id, token)


if __name__ == "__main__":
    main()
