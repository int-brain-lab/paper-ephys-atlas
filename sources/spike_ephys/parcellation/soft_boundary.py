from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter
from spike_ephys.config import LOCAL_DATA_PATH


def generate_soft_boundaries(
    ba,
    mapping="Draco",
    sigma=2,
    out_dir=LOCAL_DATA_PATH,
) -> None:
    """
    generate the template of soft boundaries for each region in the atlas, save as a memory-mapped file
    Args:
        ba: brain atlas (e.g. EncodingAtlas())
        mapping: mapping of the brain atlas
        sigma: sigma for gaussian smoothing
        out_dir: output directory
    Returns:
        None
    """
    save_dir = Path(out_dir) / "probe_localizer"
    save_dir.mkdir(parents=True, exist_ok=True)
    out_file = save_dir / f"soft_boundaries_{mapping}.npy"

    assert (
        mapping in ba.regions.mappings.keys()
    ), f"Mapping {mapping} not found in brain atlas"

    # load the label volume
    aids = np.sort(ba.regions.id[np.unique(ba.regions.mappings[mapping])])
    volume = ba.regions.mappings[mapping][ba.label]
    nr = aids.size

    w, h, d = volume.shape
    # Create a memory-mapped file for soft boundaries
    soft_boundaries = np.memmap(
        out_file,
        dtype=np.float16,
        mode="w+",
        shape=(volume.size, aids.size),
    )

    # Process each region iteratively
    for i, aid in enumerate(aids):
        rid = np.where(ba.regions.id == aid)[0][0]
        print(f"Processing region {i+1}/{nr}: {rid}, {aid}, {ba.regions.name[rid]}")

        # Compute Gaussian-smoothed boundary on the fly and write to memmap
        smoothed = (
            gaussian_filter((volume == rid).astype(np.float32), sigma=sigma)
            .astype(np.float16)
            .flatten()
        )
        soft_boundaries[:, i] = smoothed  # Directly write to memmap to save RAM

        print(f"NaN count: {np.isnan(smoothed).sum()}")

    # Normalize in each row
    for i in range(nr):
        soft_boundaries[:, i] /= np.sum(soft_boundaries, axis=1)

    assert np.isnan(soft_boundaries).sum() == 0  # Ensure no NaNs

    # Flush memmap changes to disk
    soft_boundaries.flush()

    # Save cosmos_aids separately
    np.savez(
        save_dir / f"soft_boundaries_{mapping}_meta.npz",
        aids=aids,
    )

    print(f"Soft boundaries saved to {out_file}")
