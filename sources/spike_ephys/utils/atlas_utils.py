from spike_ephys.config import DRACO_COSMOS_MAP_PATH
import json
import numpy as np
from iblatlas.regions import BrainRegions
from iblatlas.atlas import sph2cart, cart2sph


class DracoCosmosMap:
    """
    map the finner segmentation of Draco to the coarser segmentation of Cosmos
    """

    def __init__(self):
        with open(DRACO_COSMOS_MAP_PATH) as f:
            self.map = json.load(f)

        self.map["0"] = "0"
        self.map["1009"] = "997"
        self.map["73"] = "997"
        self.map["997"] = "997"
        self.map["2000"] = "2000"
        self.unique_cosmos_labels = np.unique(list(self.map.values()))
        self.cosmos_label_to_index = {
            label: idx for idx, label in enumerate(self.unique_cosmos_labels)
        }

    def probability_map(
        self,
        draco_prediction: np.ndarray,
        draco_labels: list[str],
    ) -> np.ndarray:
        """
        Map the probability of Draco to Cosmos.

        Args:
            draco_prediction: 2D array of probabilities, shape (N, C)
            draco_labels: List of Draco labels
            unique_cosmos_labels: List of unique cosmos labels

        Returns:
            2D array of Cosmos probabilities, shape (N, unique cosmos classes)
        """
        assert draco_prediction.shape[1] == len(draco_labels)

        # Check that all Draco labels and Cosmos labels exist in self.map
        for label in draco_labels:
            assert str(label) in self.map, f"Draco label {label} not found in map"

        cosmos_prediction = np.zeros(
            (draco_prediction.shape[0], len(self.unique_cosmos_labels))
        )

        for i, draco_label in enumerate(draco_labels):
            cosmos_label = self.map[str(draco_label)]
            cosmos_index = self.cosmos_label_to_index[cosmos_label]
            cosmos_prediction[:, cosmos_index] += draco_prediction[:, i]

        return cosmos_prediction

    def label_map(self, draco_labels: list[str]) -> list[str]:
        """
        Map the Draco labels to Cosmos labels

        Args:
            draco_labels: List of Draco labels

        Returns:
            List of Cosmos labels
        """
        cosmos_labels = [self.map[str(label)] for label in draco_labels]
        return cosmos_labels


class RegionParcellator:
    """
    Parcellate the region based on the allen atlas tree
    """

    def __init__(self):
        self.br = BrainRegions()

    def level_parcellate(self, region_idx: int) -> dict:
        """
        parcellate the given region based on the allen atlas tree
        """
        descendants_dict = self.br.descendants(region_idx)
        level = descendants_dict["level"]
        acronym = descendants_dict["acronym"]
        indices = descendants_dict["id"]
        next_level_acronym = list(acronym[level == [level[0] + 1]])
        next_level_indices = list(indices[level == [level[0] + 1]])
        return {
            "next_level_acronym": next_level_acronym,
            "next_level_indices": next_level_indices,
        }


def rodrigues_rotation(v: np.ndarray, k: np.ndarray, theta: float) -> np.ndarray:
    """
    Rotate vector v around axis k by angle theta using Rodrigues' rotation formula.
    Parameters
    ----------
    v : np.ndarray
        The vector to be rotated, shape (3,)
    k : np.ndarray
        The axis of rotation (should be a unit vector), shape (3,)
    theta : float
        The angle of rotation in radians
    Returns
    -------
    np.ndarray
        The rotated vector, shape (3,)
    Notes
    -----
    https://en.wikipedia.org/wiki/Rodrigues%27_rotation_formula
    """
    k = k / np.linalg.norm(k)  # Ensure k is a unit vector
    return (
        v * np.cos(theta)
        + np.cross(k, v) * np.sin(theta)
        + k * np.dot(k, v) * (1 - np.cos(theta))
    )


def tilt_spherical(
    theta: float, phi: float, tilt_angle: float = -5
) -> tuple[float, float]:
    """
    Rotate the coordinates (theta, phi) around the x-axis by tilt_angle degrees.
    Parameters
    ----------
    theta : float
        Polar angle from z+ (up) in degrees
    phi : float
        Azimuthal angle from x+ (right), counter-clockwise, in degrees
    tilt_angle : float, optional
        The angle of rotation around the x-axis in degrees. Default is -5.
        A positive tilt_angle lifts the mouse chin upwards.
    Returns
    -------
    theta_ : float
        The new polar angle in degrees after tilt correction
    phi_ : float
        The new azimuthal angle in degrees after tilt correction,
        normalized to the range [0, 360)
    Notes
    -----
    This function uses the Rodrigues rotation formula to apply the tilt.
    """
    v = np.array(sph2cart(1, theta, phi))  # unit vector
    k = np.array([1, 0, 0])  # rotation axis
    vrot = rodrigues_rotation(v, k, np.deg2rad(tilt_angle))
    _, theta_, phi_ = cart2sph(*vrot)
    return theta_, (phi_ % 360 + 360) % 360
