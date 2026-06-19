import numpy as np

# from iblatlas.regions import BrainRegions
from ephys_atlas.anatomy import EncodingRegions

COSMOS_ID = [315, 698, 1089, 703, 623, 549, 1097, 313, 1065, 512]
# the region IDs included in the cosmos parcellation, void and root not included
# ['void', 'Isocortex', 'OLF', 'HPF', 'CTXsp', 'CNU', 'TH', 'HY', 'MB', 'HB', 'CB']
ROOT_ID = [1009, 73]
# root ids including 'fiber tracts' and 'ventricular systems'
VOID_ID = 0


def get_Lyra_id() -> list:
    """
    Lyra: Cosmos labels + fiber tracts and ventricular systems separated (not lumped into root).

    Returns:
        list: Lyra region IDs.
    """
    return [VOID_ID] + COSMOS_ID + ROOT_ID


def get_Draco_id(br) -> list:
    """
    Draco: the next level of parcellation compared to Cosmos, named after a constellation in the northern sky.

    Parameters:
        br (BrainRegions): Instance of BrainRegions to extract descendants.

    Returns:
        list: Draco region IDs.
    """
    ids = [VOID_ID]  # Include void region
    for idx in COSMOS_ID:
        descendants_dict = br.descendants(idx)
        level = descendants_dict["level"]
        descendants_id = descendants_dict["id"]
        next_level_list = list(
            descendants_id[level == (level[0] + 1)]
        )  # Get next-level descendants
        ids.extend(next_level_list)
    ids += ROOT_ID  # Include root regions
    return ids


class LyraRegions(EncodingRegions):
    """BrainRegions subclass with Lyra parcellation: Cosmos + separated fiber tracts and VS."""

    def __init__(self):
        super().__init__()
        lyra_ids = get_Lyra_id()
        self.mappings["Lyra"] = self._mapping_from_regions_list(
            np.array(lyra_ids), lateralize=False
        )
        self.mappings["Lyra-lr"] = self._mapping_from_regions_list(
            np.array(lyra_ids), lateralize=True
        )


class DracoRegions(EncodingRegions):
    """BrainRegions subclass with an additional Draco parcellation."""

    def __init__(self):
        super().__init__()  # Initialize the parent class

        # Generate the Draco region ID list
        draco_ids = get_Draco_id(self)

        # Define Draco mappings
        self.mappings["Draco"] = self._mapping_from_regions_list(
            np.array(draco_ids), lateralize=False
        )
        self.mappings["Draco-lr"] = self._mapping_from_regions_list(
            np.array(draco_ids), lateralize=True
        )
