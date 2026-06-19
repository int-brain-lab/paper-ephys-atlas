import SimpleITK as sitk
import os
import re
import numpy as np
from oneibl.one import ONE
from spike_ephys.config import HISTOLOLOGY_DIR


def find_subfolders_with_name(parent_folder, target_name, excluded_folders=None):
    """
    Searches for subfolders with the specified name in the parent folder,
    excluding results within certain folders.

    :param parent_folder: The directory to search in.
    :param target_name: The name of the folder to search for.
    :param excluded_folders: List of folder names to exclude (optional).
    :return: List of matching folder paths.
    """
    excluded_folders = excluded_folders or []
    matching_folders = []

    for root, dirs, _ in os.walk(parent_folder):
        # Exclude specific directories
        if any(excluded in root for excluded in excluded_folders):
            continue

        # Check for matching folder names
        if target_name in dirs:
            matching_folders.append(os.path.join(root, target_name))

    return matching_folders


def tif2nrrd(tif_file):
    reader = sitk.ImageFileReader()
    reader.SetImageIO("TIFFImageIO")
    reader.SetFileName(str(tif_file))
    img = reader.Execute()
    # img = sitk.RescaleIntensity(img, outputMinimum=0, outputMaximum=255)
    new_img = sitk.PermuteAxes(img, [2, 1, 0])
    new_img = sitk.Flip(new_img, [True, False, False])
    new_img.SetSpacing([1, 1, 1])

    return new_img


# Function to find the upper bound for rescaling based on value occurrence
def find_upper_bound(channel, min_occurrences):
    unique, counts = np.unique(
        channel, return_counts=True
    )  # Get unique values and their counts
    value_counts = dict(zip(unique, counts))  # Map values to their counts
    # Filter values that occur more than `min_occurrences`
    valid_values = [
        value for value, count in value_counts.items() if count > min_occurrences
    ]
    return (
        max(valid_values) if valid_values else channel.max()
    )  # Use max valid value or fallback to max


# Function to rescale channels with a custom upper bound
def rescale_channel(channel, upper_bound):
    lower_bound = channel.min()  # Find the minimum value
    if upper_bound == lower_bound:  # Avoid division by zero for constant channels
        return np.zeros_like(channel, dtype=np.uint8)

    # Replace NaNs or infinities with zeros
    channel = np.nan_to_num(
        channel, nan=lower_bound, posinf=upper_bound, neginf=lower_bound
    )

    # Perform rescaling
    rescaled = (channel - lower_bound) / (upper_bound - lower_bound) * 255  # Rescale
    rescaled = np.clip(rescaled, 0, 255)  # Ensure values are within range
    return rescaled.astype(np.uint8)


def load_histology(pid, xyz, one=None):
    if one is None:
        one = ONE(base_url="https://alyx.internationalbrainlab.org")
    session, probe = one.pid2eid(pid)
    # Example usage:
    parent_folder = HISTOLOLOGY_DIR  # Replace with the folder you want to search in
    session, probe = one.pid2eid(pid)
    session_info = one.eid2ref(session)
    target_name = session_info[
        "subject"
    ]  # Replace with the name of the folder you're looking for

    # Define excluded folder names
    excluded_folders = ["AllenRefAtlas", "ATLAS", "atlas", "rawDataArchive"]

    # Search for matching folders, excluding certain directories
    matching_folders = find_subfolders_with_name(
        parent_folder, target_name, excluded_folders
    )

    if matching_folders:
        print(f"Found the following folders with name '{target_name}':")
        for folder in matching_folders:
            print(folder)
    else:
        print(f"No folders with name '{target_name}' found.")
        return None

    histology_folder = matching_folders[0] + "/downsampledStacks_25/sample2ARA"

    # Find RD.tif file
    RD_tif_file = None
    for root, dirs, files in os.walk(histology_folder):
        for file in files:
            if re.match(r".*RD\.tif$", file):
                RD_tif_file = os.path.join(root, file)
                break
        if RD_tif_file:
            break

    if RD_tif_file:
        RD_new_img = tif2nrrd(RD_tif_file)
    else:
        raise FileNotFoundError("RD.tif file not found in the specified folder.")

    # Find GR.tif file
    GR_tif_file = None
    for root, dirs, files in os.walk(histology_folder):
        for file in files:
            if re.match(r".*GR\.tif$", file):
                GR_tif_file = os.path.join(root, file)
                break
        if GR_tif_file:
            break

    if GR_tif_file:
        GR_new_img = tif2nrrd(GR_tif_file)
    else:
        raise FileNotFoundError("GR.tif file not found in the specified folder.")

    brain_atlas = atlas.AllenAtlas(25)
    index = brain_atlas.bc.xyz2i(xyz)[:, brain_atlas.xyz2dims]

    RD_nda = sitk.GetArrayFromImage(RD_new_img)
    GR_nda = sitk.GetArrayFromImage(GR_new_img)

    RGB_nda = np.stack([RD_nda, GR_nda, np.zeros_like(RD_nda)], axis=-1)
    # # Rescale each channel using the new upper bound
    # min_occurrences = 10  # Threshold for occurrences
    # rescaled_RGB = np.zeros_like(RGB_nda, dtype=np.uint8)
    # for c in range(RGB_nda.shape[-1]):  # Loop over each channel
    #     upper_bound = find_upper_bound(RGB_nda[..., c], min_occurrences)
    #     rescaled_RGB[..., c] = rescale_channel(RGB_nda[..., c], upper_bound)

    RGB_nda = np.transpose(RGB_nda, (2, 0, 1, 3))

    return RGB_nda[index[:, 0], :, index[:, 2], :]
