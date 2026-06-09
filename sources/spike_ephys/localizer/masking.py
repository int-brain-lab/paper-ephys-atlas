import numpy as np
from tqdm import tqdm


class TargetMasker:
    """
    Class to return a mask of the possible regions in the atlas, given the coordinates of the target locations.
    """

    def __init__(self, atlas, mapping, radius_um=1000, voxel_size_um=50):
        """
        Parameters
        ----------
        atlas : ephys_atlas.Anatomy
            The atlas object containing the brain region labels.
        target_coords : np.ndarray
            The coordinates of the target locations in the atlas.
        radius_um : float
            The radius of the target region in micrometers.
        voxel_size_um : float, optional
            The size of a voxel in micrometers. The default is 50.
        """
        self.atlas = atlas
        self.rid_aid_map = {}
        self.aids = np.sort(
            self.atlas.regions.id[np.unique(self.atlas.regions.mappings[mapping])]
        )
        for aid in self.aids:
            rid = np.where(self.atlas.regions.id == aid)[0][0]
            self.rid_aid_map[rid] = aid
        volume = self.atlas.regions.mappings[mapping][self.atlas.label]
        self.mapped_volume = self.apply_value_mapping(volume)
        self.radius_um = radius_um
        self.voxel_size_um = voxel_size_um

    def apply_value_mapping(self, volume):
        """
        Map the volume to the aids.

        Parameters
        ----------
        volume : np.ndarray
            The volume of the atlas.
        rid_aid_map : dict
            The mapping of the region id to the atlas id.

        Returns
        -------
        np.ndarray
            The volume mapped to the atlas ids.
        """
        mapped_volume = np.zeros(volume.shape)
        for rid, aid in self.rid_aid_map.items():
            mapped_volume[volume == rid] = aid
        return mapped_volume

    def get_region_masks(self, target_coords):
        """
        Returns
        -------
        np.ndarray
            A booleen mask of the target region in the atlas.
        np.ndarray
            The labels of the output regions.
        """
        idx = self.atlas.bc.xyz2i(target_coords, round=True, mode="clip")[:, [1, 0, 2]]
        region_mask = np.zeros((len(target_coords), len(self.aids)), dtype=bool)
        for n, target_coord in enumerate(tqdm(idx)):
            i, j, k = target_coord
            radius_vox = int(np.ceil(self.radius_um / self.voxel_size_um))

            # Define bounds (clipped to matrix shape)
            i_min = max(i - radius_vox, 0)
            i_max = min(i + radius_vox + 1, self.mapped_volume.shape[0])
            j_min = max(j - radius_vox, 0)
            j_max = min(j + radius_vox + 1, self.mapped_volume.shape[1])
            k_min = max(k - radius_vox, 0)
            k_max = min(k + radius_vox + 1, self.mapped_volume.shape[2])

            # Generate coordinate grid
            x, y, z = np.ogrid[i_min:i_max, j_min:j_max, k_min:k_max]
            dist_squared = ((x - i) ** 2 + (y - j) ** 2 + (z - k) ** 2) * (
                self.voxel_size_um**2
            )

            # Create mask for spherical region
            mask = dist_squared <= self.radius_um**2

            # Extract values within the sphere
            spherical_values = self.mapped_volume[
                i_min:i_max, j_min:j_max, k_min:k_max
            ][mask]
            # import pdb

            # pdb.set_trace()

            region_mask[n] = np.isin(list(self.aids), spherical_values)

        return region_mask, [str(i) for i in list(self.aids)]
