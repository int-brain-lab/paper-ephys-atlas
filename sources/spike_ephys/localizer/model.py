from pathlib import Path

import numpy as np
from spike_ephys.config import (
    COSMOS_SOFT_BOUNDARY_PATH,
    DRACO_SOFT_BOUNDARY_PATH,
    DRACO_NPZ_PATH,
    GREEDY_PARCELLATION_SOFT_BOUNDARY_PATH,
    GREEDY_PARCELLATION_NPZ_PATH,
)
import ephys_atlas.anatomy
from spike_ephys.localizer.loss import cross_entropy_error, hierarchical_cross_entropy_error

import scipy.optimize
from iblatlas.atlas import sph2cart, Insertion
import copy

try:
    import torch
except ImportError:
    torch = None


def build_aggregation_matrix(fine_aids, ba, source_map, target_map):
    """Build a binary aggregation matrix mapping fine classes to coarse parent groups.

    Args:
        fine_aids: array of fine-level region IDs (one per class column)
        ba: brain atlas with regions.remap
        source_map: source mapping name (e.g. "Draco", "greedy_parcellation")
        target_map: target coarser mapping name (e.g. "Cosmos")

    Returns:
        agg_matrix: (C_fine, C_coarse) binary matrix
    """
    coarse_ids = ba.regions.remap(np.array(fine_aids), source_map, target_map)
    unique_coarse = sorted(set(int(c) for c in coarse_ids))
    coarse_to_idx = {c: i for i, c in enumerate(unique_coarse)}

    n_fine = len(fine_aids)
    n_coarse = len(unique_coarse)
    agg_matrix = np.zeros((n_fine, n_coarse), dtype=np.float32)
    for k, cid in enumerate(coarse_ids):
        agg_matrix[k, coarse_to_idx[int(cid)]] = 1.0
    return agg_matrix


def _sph2cart_torch(r, theta_deg, phi_deg):
    """Spherical to Cartesian (torch-differentiable). Angles in degrees."""
    theta_rad = theta_deg * (torch.pi / 180.0)
    phi_rad = phi_deg * (torch.pi / 180.0)
    x = r * torch.cos(phi_rad) * torch.sin(theta_rad)
    y = r * torch.sin(phi_rad) * torch.sin(theta_rad)
    z = r * torch.cos(theta_rad)
    return x, y, z


def _trilinear_interpolate(volume_flat, continuous_dims_idx, dims_shape):
    """
    Differentiable trilinear interpolation from a flat volume array.

    Gradients flow through interpolation weights (fractional indices).
    Corner values fetched from numpy are treated as constants.

    Args:
        volume_flat: numpy array (total_voxels, C), can be memmap
        continuous_dims_idx: torch.Tensor (N, 3), continuous voxel indices
            in the volume's storage dimension order
        dims_shape: 3-tuple, volume shape (n0, n1, n2)

    Returns:
        torch.Tensor (N, C) interpolated values
    """
    n0, n1, n2 = dims_shape

    # Clamp to valid range (border padding)
    c0 = continuous_dims_idx[:, 0].clamp(0, n0 - 1)
    c1 = continuous_dims_idx[:, 1].clamp(0, n1 - 1)
    c2 = continuous_dims_idx[:, 2].clamp(0, n2 - 1)

    # Floor indices (detached for fetching corner values)
    i0_lo = c0.detach().floor().long()
    i1_lo = c1.detach().floor().long()
    i2_lo = c2.detach().floor().long()
    i0_hi = (i0_lo + 1).clamp(max=n0 - 1)
    i1_hi = (i1_lo + 1).clamp(max=n1 - 1)
    i2_hi = (i2_lo + 1).clamp(max=n2 - 1)

    # Fractional parts (carry gradients)
    f0 = c0 - i0_lo.to(c0.dtype)
    f1 = c1 - i1_lo.to(c1.dtype)
    f2 = c2 - i2_lo.to(c2.dtype)

    stride1 = n1 * n2
    stride2 = n2

    def flat_idx(a0, a1, a2):
        return (a0 * stride1 + a1 * stride2 + a2).numpy()

    # Fetch 8 corners and compute trilinear blend
    result = None
    for b0, a0 in enumerate([i0_lo, i0_hi]):
        for b1, a1 in enumerate([i1_lo, i1_hi]):
            for b2, a2 in enumerate([i2_lo, i2_hi]):
                idx = flat_idx(a0, a1, a2)
                vals = torch.from_numpy(
                    np.array(volume_flat[idx], dtype=np.float32)
                )
                w = (
                    (f0 if b0 else 1 - f0)
                    * (f1 if b1 else 1 - f1)
                    * (f2 if b2 else 1 - f2)
                ).unsqueeze(-1)
                if result is None:
                    result = w * vals
                else:
                    result = result + w * vals

    return result


def _xyz_to_continuous_dims(xyz_t, xyz0, dxyz, xyz2dims):
    """Convert CCF xyz (torch tensor) to continuous voxel indices in volume dim order.

    Args:
        xyz_t: torch.Tensor (N, 3), coordinates in CCF space (meters)
        xyz0: numpy array (3,), origin of the volume in CCF
        dxyz: numpy array (3,), voxel spacing in CCF
        xyz2dims: numpy array (3,), permutation from xyz to volume dims

    Returns:
        torch.Tensor (N, 3), continuous voxel indices in volume storage order
    """
    xyz0_t = torch.tensor(xyz0, dtype=xyz_t.dtype)
    dxyz_t = torch.tensor(dxyz, dtype=xyz_t.dtype)
    i_xyz = (xyz_t - xyz0_t) / dxyz_t
    return i_xyz[:, xyz2dims]


class InverseLocalizer:
    """
    Inverse localizer class, localize individual probe localtions based on the predicted probability of region classes per channel
    """

    def __init__(
        self,
        mapping: str = "Cosmos",
        xyz_tol: float = 5e-4,
        theta_tol: float = 15,
        phi_tol: float = 15,
        scaling_tol: float = 0.2,
        probe_geom: str = "NP1",
        soft_boundary_path: str = None,
        hierarchy_weight: float = 0.0,
        coarse_mapping: str = "Cosmos",
        method: str = "discrete",
        n_restarts: int = 1,
        class_weights: np.ndarray = None,
    ):
        if mapping not in ["Cosmos", "Draco", "greedy_parcellation"]:
            raise ValueError(
                "mapping must be either 'Cosmos', 'Draco' or 'greedy_parcellation'"
            )

        self.mapping = mapping
        self.xyz_tol = xyz_tol
        self.theta_tol = theta_tol
        self.phi_tol = phi_tol
        self.scaling_tol = scaling_tol
        self.soft_boundary_path = soft_boundary_path
        self.hierarchy_weight = hierarchy_weight
        self.coarse_mapping = coarse_mapping
        self.n_restarts = n_restarts
        self.class_weights = class_weights
        self.ba = ephys_atlas.anatomy.EncodingAtlas()
        self.volume = self.ba.label

        if probe_geom == "NP1":
            self.depths = np.arange(0, 3840, 20).repeat(2) / 1e6
        else:
            raise ValueError("Probe geometry not implemented yet!")
        self.load_soft_boundaries()

        # Build aggregation matrix for hierarchical loss
        self.agg_matrix = None
        if self.hierarchy_weight > 0 and self.mapping != self.coarse_mapping:
            self.agg_matrix = build_aggregation_matrix(
                self.brain_template["aids"], self.ba,
                self.mapping, self.coarse_mapping,
            )

        self.method = method
        if method == "continuous":
            self._prepare_continuous()

    def _prepare_continuous(self):
        """Prepare atlas metadata for differentiable optimization."""
        if torch is None:
            raise ImportError("PyTorch is required for method='continuous'")
        bc = self.ba.bc
        self._xyz0 = np.array([bc.x0, bc.y0, bc.z0], dtype=np.float64)
        self._dxyz = np.array(bc.dxyz, dtype=np.float64)
        self._xyz2dims = self.ba.xyz2dims
        self._dims_shape = tuple(self.ba.label.shape)

    def load_soft_boundaries(self):
        """
        Load soft assignment from path
        """
        if self.soft_boundary_path is not None:
            # load from custom path: .npy memmap + sibling _meta.npz
            sb_path = Path(self.soft_boundary_path)
            meta_path = sb_path.parent / (sb_path.stem + "_meta.npz")
            npz = np.load(meta_path)
            aids = npz["aids"]
            self.n_classes = len(aids)
            self.ba.regions.mappings[self.mapping] = (
                self.ba.regions._mapping_from_regions_list(aids, lateralize=False)
            )
            soft_boundary = np.memmap(
                str(sb_path),
                dtype=np.float16,
                mode="r",
                shape=(self.volume.size, self.n_classes),
            )
            self.brain_template = {
                "soft_boundaries": soft_boundary,
                "aids": aids,
            }
            return

        if self.mapping == "Cosmos":
            npz = np.load(COSMOS_SOFT_BOUNDARY_PATH)
            self.n_classes = len(npz["cosmos_aids"])
            self.brain_template = {
                "soft_boundaries": npz["soft_boundaries"],
                "aids": npz["cosmos_aids"],
            }
        elif self.mapping == "Draco":
            npz = np.load(DRACO_NPZ_PATH)
            self.ba.regions.mappings["Draco"] = (
                self.ba.regions._mapping_from_regions_list(
                    npz["aids"], lateralize=False
                )
            )
            self.n_classes = len(npz["aids"])
            soft_boundary = np.memmap(
                DRACO_SOFT_BOUNDARY_PATH,
                dtype=np.float16,
                mode="r",
                shape=(self.volume.size, self.n_classes),
            )

            self.brain_template = {
                "soft_boundaries": soft_boundary,
                "aids": npz["aids"],  # the saved name is wrong...
            }
        elif self.mapping == "greedy_parcellation":
            npz = np.load(GREEDY_PARCELLATION_NPZ_PATH)
            self.ba.regions.mappings["greedy_parcellation"] = (
                self.ba.regions._mapping_from_regions_list(
                    npz["aids"], lateralize=False
                )
            )
            self.n_classes = len(npz["aids"])
            soft_boundary = np.memmap(
                GREEDY_PARCELLATION_SOFT_BOUNDARY_PATH,
                dtype=np.float16,
                mode="r",
                shape=(self.volume.size, self.n_classes),
            )

            self.brain_template = {
                "soft_boundaries": soft_boundary,
                "aids": npz["aids"],
            }
        else:
            raise ValueError("Mapping not implemented yet!")

    def fit(self, predictions, channels, init_localization, neuron_depths=None):
        """
        !!!ALERT!!!: the predictions should be organised in the order of self.brain_template["aids"]
        predictions: 2D array of shape (N, C) with columns being the predicted proibability for all region classes for each channel
        channels: 1D array of shape (N,) with the channel indices (ignored when neuron_depths is provided)
        init_localization: 1D tuple with shape (6,) with initial values for [x, y, z, theta, phi, scaling]
        neuron_depths: optional 1D array of shape (N,) with per-neuron depths along probe shank in metres.
                       When provided, used instead of self.depths[channels] for arbitrary neuron positions.
        """
        if self.method == "continuous":
            return self._fit_continuous(predictions, channels, init_localization,
                                        neuron_depths=neuron_depths)

        self.predictions = predictions
        self.channels = channels
        if neuron_depths is not None:
            self.channel_depths = np.asarray(neuron_depths, dtype=np.float64)
        else:
            self.channel_depths = self.depths[self.channels]
        self.history = [self.loss(init_localization)]

        def record_history(x, convergence=None):
            self.history.append(self.loss(x))

        opt = scipy.optimize.differential_evolution(
            self.loss,
            bounds=[
                np.array([-1, 1]) * self.xyz_tol + init_localization[0],
                np.array([-1, 1]) * self.xyz_tol + init_localization[1],
                np.array([-1, 1]) * self.xyz_tol + init_localization[2],
                np.array([-1, 1]) * self.theta_tol + init_localization[3],
                np.array([-1, 1]) * self.phi_tol + init_localization[4],
                np.array([-1, 1]) * self.scaling_tol + init_localization[5],
            ],
            x0=init_localization,
            callback=record_history,
        )
        # Save the optimized values
        self.opt_x = opt.x
        # Return the channel coordinates in CCF space
        return self.forward(*self.opt_x)

    def _forward_continuous(self, params):
        """Differentiable forward: params -> channel xyz -> interpolated soft proba.

        Args:
            params: torch.Tensor (6,) [x, y, z, theta, phi, scaling]

        Returns:
            torch.Tensor (N, C) soft probabilities via trilinear interpolation
        """
        x, y, z, theta, phi, scaling = (
            params[0], params[1], params[2], params[3], params[4], params[5],
        )
        channel_depths = torch.tensor(
            self.channel_depths, dtype=params.dtype,
        )
        dx, dy, dz = _sph2cart_torch(channel_depths * scaling, theta, phi)
        xyz_t = torch.stack([dx + x, dy + y, dz + z], dim=-1)

        i_dims = _xyz_to_continuous_dims(
            xyz_t, self._xyz0, self._dxyz, self._xyz2dims,
        )
        return _trilinear_interpolate(
            self.brain_template["soft_boundaries"], i_dims, self._dims_shape,
        )

    def _loss_continuous(self, params, log_pred, log_pred_coarse=None):
        """Differentiable loss for gradient-based optimization."""
        soft_proba = self._forward_continuous(params)
        N = soft_proba.shape[0]
        elementwise = soft_proba * log_pred
        if self.class_weights is not None:
            cw_t = torch.tensor(self.class_weights, dtype=params.dtype)
            elementwise = elementwise * cw_t.unsqueeze(0)
        fine_loss = -torch.sum(elementwise) / N

        if self.agg_matrix is not None and log_pred_coarse is not None:
            agg_t = torch.tensor(self.agg_matrix, dtype=params.dtype)
            soft_coarse = soft_proba @ agg_t
            coarse_loss = -torch.sum(soft_coarse * log_pred_coarse) / N
            return fine_loss + self.hierarchy_weight * coarse_loss

        return fine_loss

    def _fit_continuous(self, predictions, channels, init_localization,
                        neuron_depths=None):
        """Fit using L-BFGS-B with trilinear interpolation of soft boundaries.

        When n_restarts > 1, runs multiple optimizations from random starting
        points within the tolerance bounds and keeps the best result.
        """
        self.predictions = predictions
        self.channels = channels
        if neuron_depths is not None:
            self.channel_depths = np.asarray(neuron_depths, dtype=np.float64)
        else:
            self.channel_depths = self.depths[self.channels]

        predictions_t = torch.tensor(predictions, dtype=torch.float64)
        log_pred = torch.log2(predictions_t + 1e-7)

        log_pred_coarse = None
        if self.agg_matrix is not None:
            agg_t = torch.tensor(self.agg_matrix, dtype=torch.float64)
            log_pred_coarse = torch.log2(predictions_t @ agg_t + 1e-7)

        bounds = [
            (init_localization[0] - self.xyz_tol, init_localization[0] + self.xyz_tol),
            (init_localization[1] - self.xyz_tol, init_localization[1] + self.xyz_tol),
            (init_localization[2] - self.xyz_tol, init_localization[2] + self.xyz_tol),
            (init_localization[3] - self.theta_tol, init_localization[3] + self.theta_tol),
            (init_localization[4] - self.phi_tol, init_localization[4] + self.phi_tol),
            (init_localization[5] - self.scaling_tol, init_localization[5] + self.scaling_tol),
        ]
        bounds_arr = np.array(bounds)

        def loss_and_grad(x, history):
            params = torch.tensor(x, dtype=torch.float64, requires_grad=True)
            loss = self._loss_continuous(params, log_pred, log_pred_coarse)
            loss.backward()
            history.append(loss.item())
            return loss.item(), params.grad.numpy().copy()

        best_loss = np.inf
        best_x = None
        best_history = None

        for i in range(self.n_restarts):
            if i == 0:
                x0 = np.array(init_localization, dtype=np.float64)
            else:
                x0 = np.random.uniform(bounds_arr[:, 0], bounds_arr[:, 1])

            history_i = []
            opt = scipy.optimize.minimize(
                loss_and_grad,
                x0=x0,
                args=(history_i,),
                method="L-BFGS-B",
                jac=True,
                bounds=bounds,
            )

            if opt.fun < best_loss:
                best_loss = opt.fun
                best_x = opt.x
                best_history = history_i

        self.opt_x = best_x
        self.history = best_history
        return self.forward(*self.opt_x)

    def loss(self, localization):
        """
        localization:  with columns being the optimized values for [x, y, z, theta, phi, scaling]
        ground_truth: 2D array of shape (N, C) with columns being the one-hot encoded ground truth labels
        return: scalar loss value
        """
        x, y, z, theta, phi, scaling = localization
        xyz = self.forward(x, y, z, theta, phi, scaling)
        soft_proba = self.brain_template["soft_boundaries"][
            self.ba._lookup(xyz, mode="clip"), :
        ]
        if self.agg_matrix is not None:
            return hierarchical_cross_entropy_error(
                self.predictions, soft_proba, self.agg_matrix,
                self.hierarchy_weight, class_weights=self.class_weights,
            )
        return cross_entropy_error(
            self.predictions, soft_proba, class_weights=self.class_weights,
        )

    def forward(self, x, y, z, theta, phi, scaling):
        """
        x,y,z : tip electrode coordinates in CCF space
        ML (x, Right: positive), AP (y, A: positive), DV (z, D: positive) stereotaxic axis and zeroed at Bregma, (m)
        phi: azimuth from right (x+) in degrees  [0 - 360]
        theta: polar angle from vertical (z+) in degrees [0 - 180]
        depths: dephts along the shank of the probe (m), starting from 0 at the tip and positive going up the shank
        """
        xyz = np.c_[sph2cart(self.channel_depths * scaling, theta, phi)] + np.array(
            (x, y, z)
        )
        return xyz

    def one_hot_real_encoder(self, real_labels):
        """
        real_labels: 1D array of real labels
        return: 2D array of one-hot encoded labels
        """
        label_idx_map = {
            label: idx for idx, label in enumerate(self.brain_template["aids"])
        }
        real_labels = [label_idx_map[label] for label in real_labels]
        return np.eye(self.n_classes)[real_labels]

    def region_prediction_from_localization(self):
        """
        localization:  with columns being the optimized values for [x, y, z, theta, phi, scaling]
        return: 1D array of region predictions
        """
        x, y, z, theta, phi, scaling = self.opt_x
        xyz = self.forward(x, y, z, theta, phi, scaling)
        prob = self.decode_region_from_xyz(xyz)
        return prob

    def decode_region_from_xyz(self, xyz):
        """
        xyz: 2D array of shape (N, 3) with the coordinates in CCF space
        return: 1D array of region predictions
        """
        prob = self.brain_template["soft_boundaries"][
            self.ba._lookup(xyz, mode="clip"), :
        ]
        return prob


class ProbeAligner:
    """
    Inverse aligner class, align individual probe localtions based on the predicted probability of region classes per channel, only allows shifting and rescaling along the probe.
    """

    def __init__(
        self,
        mapping: str = "Cosmos",
        shift_tol: float = 2e-3,
        scaling_tol: float = 0.2,
        probe_geom: str = "NP1",
        hierarchy_weight: float = 0.0,
        coarse_mapping: str = "Cosmos",
        method: str = "discrete",
        n_restarts: int = 1,
        soft_boundary_path: str = None,
    ):
        if mapping not in ["Cosmos", "Draco", "greedy_parcellation"]:
            raise ValueError(
                "mapping must be either 'Cosmos', 'Draco' or 'greedy_parcellation'"
            )

        self.mapping = mapping
        self.shift_tol = shift_tol
        self.scaling_tol = scaling_tol
        self.hierarchy_weight = hierarchy_weight
        self.coarse_mapping = coarse_mapping
        self.n_restarts = n_restarts
        self.soft_boundary_path = soft_boundary_path
        self.ba = ephys_atlas.anatomy.EncodingAtlas()
        self.volume = self.ba.label
        if probe_geom == "NP1":
            self.depths = np.arange(0, 3840, 20).repeat(2) / 1e6
        else:
            raise ValueError("Probe geometry not implemented yet!")
        self.load_soft_boundaries()

        # Build aggregation matrix for hierarchical loss
        self.agg_matrix = None
        if self.hierarchy_weight > 0 and self.mapping != self.coarse_mapping:
            self.agg_matrix = build_aggregation_matrix(
                self.brain_template["aids"], self.ba,
                self.mapping, self.coarse_mapping,
            )

        self.method = method
        if method == "continuous":
            self._prepare_continuous()

    def _prepare_continuous(self):
        """Prepare atlas metadata for differentiable optimization."""
        if torch is None:
            raise ImportError("PyTorch is required for method='continuous'")
        bc = self.ba.bc
        self._xyz0 = np.array([bc.x0, bc.y0, bc.z0], dtype=np.float64)
        self._dxyz = np.array(bc.dxyz, dtype=np.float64)
        self._xyz2dims = self.ba.xyz2dims
        self._dims_shape = tuple(self.ba.label.shape)

    def load_soft_boundaries(self):
        """
        Load soft assignment from path
        """
        if self.soft_boundary_path is not None:
            sb_path = Path(self.soft_boundary_path)
            meta_path = sb_path.parent / (sb_path.stem + "_meta.npz")
            npz = np.load(meta_path)
            aids = npz["aids"]
            self.n_classes = len(aids)
            self.ba.regions.mappings[self.mapping] = (
                self.ba.regions._mapping_from_regions_list(aids, lateralize=False)
            )
            soft_boundary = np.memmap(
                str(sb_path),
                dtype=np.float16,
                mode="r",
                shape=(self.volume.size, self.n_classes),
            )
            self.brain_template = {
                "soft_boundaries": soft_boundary,
                "aids": aids,
            }
            return

        if self.mapping == "Cosmos":
            npz = np.load(COSMOS_SOFT_BOUNDARY_PATH)
            self.n_classes = len(npz["cosmos_aids"])
            self.brain_template = {
                "soft_boundaries": npz["soft_boundaries"],
                "aids": npz["cosmos_aids"],
            }
        elif self.mapping == "Draco":
            npz = np.load(DRACO_NPZ_PATH)
            self.ba.regions.mappings["Draco"] = (
                self.ba.regions._mapping_from_regions_list(
                    npz["aids"], lateralize=False
                )
            )
            self.n_classes = len(npz["aids"])
            soft_boundary = np.memmap(
                DRACO_SOFT_BOUNDARY_PATH,
                dtype=np.float16,
                mode="r",
                shape=(self.volume.size, self.n_classes),
            )

            self.brain_template = {
                "soft_boundaries": soft_boundary,
                "aids": npz["aids"],  # the saved name is wrong...
            }
        elif self.mapping == "greedy_parcellation":
            npz = np.load(GREEDY_PARCELLATION_NPZ_PATH)
            self.ba.regions.mappings["greedy_parcellation"] = (
                self.ba.regions._mapping_from_regions_list(
                    npz["aids"], lateralize=False
                )
            )
            self.n_classes = len(npz["aids"])
            soft_boundary = np.memmap(
                GREEDY_PARCELLATION_SOFT_BOUNDARY_PATH,
                dtype=np.float16,
                mode="r",
                shape=(self.volume.size, self.n_classes),
            )

            self.brain_template = {
                "soft_boundaries": soft_boundary,
                "aids": npz["aids"],
            }
        else:
            raise ValueError("Mapping not implemented yet!")

    def fit(self, predictions, channels, insertion, neuron_depths=None, init_shift=0.0):
        """
        !!!ALERT!!!: the predictions should be organised in the order of self.brain_template["aids"]
        predictions: 2D array of shape (N, C) with columns being the predicted proibability for all region classes for each channel
        channels: 1D array of shape (N,) with the channel indices (ignored when neuron_depths is provided)
        insertion: iblatlas.atlas.Insertion object with the initial insertion information
        neuron_depths: optional 1D array of shape (N,) with per-neuron depths along probe shank in metres.
                       When provided, used instead of self.depths[channels] for arbitrary neuron positions.
        """
        if self.method == "continuous":
            return self._fit_continuous(predictions, channels, insertion,
                                        neuron_depths=neuron_depths)

        self.predictions = predictions
        self.channels = channels
        if neuron_depths is not None:
            self.channel_depths = np.asarray(neuron_depths, dtype=np.float64)
        else:
            self.channel_depths = self.depths[self.channels]
        self.insertion = insertion
        init_alignment = [init_shift, 1]  # initialize with given shift and no scaling
        self.history = [self.loss(init_alignment)]

        self.insertion.depth = 3840.0 * 1e-6

        def record_history(x, convergence=None):
            self.history.append(self.loss(x))

        opt = scipy.optimize.differential_evolution(
            self.loss,
            bounds=[
                np.array([-1, 1]) * self.shift_tol,
                np.array([-1, 1]) * self.scaling_tol + 1,
            ],
            x0=init_alignment,
            callback=record_history,
        )
        # Save the optimized values
        self.opt_x = opt.x

        # Return the channel coordinates in CCF space
        return self.shift_scaling2xyz(self.opt_x)

    def _forward_continuous(self, params, base_tip_t, theta_t, phi_t, tip_per_shift_t):
        """Differentiable forward: shift/scaling -> channel xyz -> interpolated soft proba.

        Args:
            params: torch.Tensor (2,) [shift, scaling]
            base_tip_t: torch.Tensor (3,), tip xyz at base depth
            theta_t: torch.Tensor scalar, polar angle in degrees
            phi_t: torch.Tensor scalar, azimuth in degrees
            tip_per_shift_t: torch.Tensor (3,), d(tip)/d(shift) direction

        Returns:
            torch.Tensor (N, C) soft probabilities via trilinear interpolation
        """
        shift, scaling = params[0], params[1]

        channel_depths = torch.tensor(
            self.channel_depths, dtype=params.dtype,
        )
        tip = base_tip_t + shift * tip_per_shift_t
        dx, dy, dz = _sph2cart_torch(channel_depths * scaling, theta_t, phi_t)
        xyz_t = torch.stack([dx + tip[0], dy + tip[1], dz + tip[2]], dim=-1)

        i_dims = _xyz_to_continuous_dims(
            xyz_t, self._xyz0, self._dxyz, self._xyz2dims,
        )
        return _trilinear_interpolate(
            self.brain_template["soft_boundaries"], i_dims, self._dims_shape,
        )

    def _fit_continuous(self, predictions, channels, insertion,
                        neuron_depths=None):
        """Fit using L-BFGS-B with trilinear interpolation of soft boundaries.

        When n_restarts > 1, runs multiple optimizations from random starting
        points within the tolerance bounds and keeps the best result.
        """
        self.predictions = predictions
        self.channels = channels
        if neuron_depths is not None:
            self.channel_depths = np.asarray(neuron_depths, dtype=np.float64)
        else:
            self.channel_depths = self.depths[self.channels]
        self.insertion = insertion
        self.insertion.depth = 3840.0 * 1e-6

        # Precompute base tip and direction of tip movement with shift
        base_tip = np.array(self.insertion.tip, dtype=np.float64)
        theta = float(self.insertion.theta)
        phi = float(self.insertion.phi)

        # Numerically compute d(tip)/d(shift)
        eps = 1e-9
        ins_shifted = copy.deepcopy(self.insertion)
        ins_shifted.depth = self.insertion.depth + eps
        tip_shifted = np.array(ins_shifted.tip, dtype=np.float64)
        tip_per_shift = (tip_shifted - base_tip) / eps

        base_tip_t = torch.tensor(base_tip, dtype=torch.float64)
        theta_t = torch.tensor(theta, dtype=torch.float64)
        phi_t = torch.tensor(phi, dtype=torch.float64)
        tip_per_shift_t = torch.tensor(tip_per_shift, dtype=torch.float64)

        predictions_t = torch.tensor(predictions, dtype=torch.float64)
        log_pred = torch.log2(predictions_t + 1e-7)

        log_pred_coarse = None
        if self.agg_matrix is not None:
            agg_t = torch.tensor(self.agg_matrix, dtype=torch.float64)
            log_pred_coarse = torch.log2(predictions_t @ agg_t + 1e-7)

        bounds = [
            (-self.shift_tol, self.shift_tol),
            (1 - self.scaling_tol, 1 + self.scaling_tol),
        ]
        bounds_arr = np.array(bounds)

        def loss_and_grad(x, history):
            params = torch.tensor(x, dtype=torch.float64, requires_grad=True)
            soft_proba = self._forward_continuous(
                params, base_tip_t, theta_t, phi_t, tip_per_shift_t,
            )
            N = soft_proba.shape[0]
            loss = -torch.sum(soft_proba * log_pred) / N

            if self.agg_matrix is not None and log_pred_coarse is not None:
                agg_t_local = torch.tensor(self.agg_matrix, dtype=torch.float64)
                soft_coarse = soft_proba @ agg_t_local
                coarse_loss = -torch.sum(soft_coarse * log_pred_coarse) / N
                loss = loss + self.hierarchy_weight * coarse_loss

            loss.backward()
            history.append(loss.item())
            return loss.item(), params.grad.numpy().copy()

        best_loss = np.inf
        best_x = None
        best_history = None

        for i in range(self.n_restarts):
            if i == 0:
                x0 = np.array([0.0, 1.0])
            else:
                x0 = np.random.uniform(bounds_arr[:, 0], bounds_arr[:, 1])

            history_i = []
            opt = scipy.optimize.minimize(
                loss_and_grad,
                x0=x0,
                args=(history_i,),
                method="L-BFGS-B",
                jac=True,
                bounds=bounds,
            )

            if opt.fun < best_loss:
                best_loss = opt.fun
                best_x = opt.x
                best_history = history_i

        self.opt_x = best_x
        self.history = best_history
        return self.shift_scaling2xyz(self.opt_x)

    def loss(self, shift_scaling):
        """
        shift: probe shift along the probe axis
        scaling: probe scaling along the probe axis
        ground_truth: 2D array of shape (N, C) with columns being the one-hot encoded ground truth labels
        return: scalar loss value
        """
        xyz = self.shift_scaling2xyz(shift_scaling)
        soft_proba = self.brain_template["soft_boundaries"][
            self.ba._lookup(xyz, mode="clip"), :
        ]
        if self.agg_matrix is not None:
            return hierarchical_cross_entropy_error(
                soft_proba, self.predictions, self.agg_matrix,
                self.hierarchy_weight,
            )
        return cross_entropy_error(self.predictions, soft_proba)

    def fit_combined(self, channel_preds, channels, insertion,
                     neuron_preds, neuron_depths, neuron_weight=0.5, init_shift=0.0):
        """Fit alignment using weighted combination of channel and neuron losses.

        Args:
            channel_preds: (N_ch, C) per-channel probabilities
            channels: channel indices
            insertion: Insertion object
            neuron_preds: (N_n, C) per-neuron probabilities
            neuron_depths: (N_n,) neuron depths in metres
            neuron_weight: weight for neuron loss (channel weight = 1 - neuron_weight).
                           If -1, auto-set to n_neurons / (n_neurons + n_channels).
        """
        self.predictions = channel_preds
        self.channels = channels
        self.channel_depths = self.depths[self.channels]
        self.insertion = insertion
        self.insertion.depth = 3840.0 * 1e-6

        # Store neuron data
        self._neuron_preds = neuron_preds
        self._neuron_depths = np.asarray(neuron_depths, dtype=np.float64)
        if neuron_weight == -1:
            n_n = len(neuron_depths)
            n_ch = len(channels)
            neuron_weight = n_n / (n_n + n_ch)
        self._neuron_weight = neuron_weight

        init_alignment = [init_shift, 1]
        self.history = [self._combined_loss(init_alignment)]

        def record_history(x, convergence=None):
            self.history.append(self._combined_loss(x))

        opt = scipy.optimize.differential_evolution(
            self._combined_loss,
            bounds=[
                np.array([-1, 1]) * self.shift_tol,
                np.array([-1, 1]) * self.scaling_tol + 1,
            ],
            x0=init_alignment,
            callback=record_history,
        )
        self.opt_x = opt.x
        # Clean up
        self._neuron_preds = None
        self._neuron_depths = None
        self._neuron_weight = None
        return self.shift_scaling2xyz(self.opt_x)

    def _combined_loss(self, shift_scaling):
        """Weighted sum of channel-level and neuron-level CE losses."""
        w_n = self._neuron_weight
        w_c = 1.0 - w_n

        # Channel loss
        xyz_ch = self.shift_scaling2xyz(shift_scaling)
        soft_ch = self.brain_template["soft_boundaries"][
            self.ba._lookup(xyz_ch, mode="clip"), :
        ]
        loss_ch = cross_entropy_error(self.predictions, soft_ch)

        # Neuron loss: compute xyz at neuron depths
        shift, scaling = shift_scaling[0], shift_scaling[1]
        insertion_copy = copy.deepcopy(self.insertion)
        insertion_copy.depth = insertion_copy.depth + shift
        x, y, z, phi, theta = (
            *insertion_copy.tip, insertion_copy.phi, insertion_copy.theta,
        )
        xyz_n = np.c_[sph2cart(self._neuron_depths * scaling, theta, phi)] + np.array(
            (x, y, z)
        )
        soft_n = self.brain_template["soft_boundaries"][
            self.ba._lookup(xyz_n, mode="clip"), :
        ]
        loss_n = cross_entropy_error(self._neuron_preds, soft_n)

        return w_c * loss_ch + w_n * loss_n

    def shift_scaling2xyz(self, shift_scaling):
        shift, scaling = shift_scaling[0], shift_scaling[1]
        insertion_copy = copy.deepcopy(self.insertion)
        insertion_copy.depth = (
            insertion_copy.depth + shift
        )  # shift the probe along the probe axis
        x, y, z, phi, theta = (
            *insertion_copy.tip,
            insertion_copy.phi,
            insertion_copy.theta,
        )
        xyz = self.forward(x, y, z, theta, phi, scaling)
        return xyz

    def forward(self, x, y, z, theta, phi, scaling):
        """
        x,y,z : tip electrode coordinates in CCF space
        ML (x, Right: positive), AP (y, A: positive), DV (z, D: positive) stereotaxic axis and zeroed at Bregma, (m)
        phi: azimuth from right (x+) in degrees  [0 - 360]
        theta: polar angle from vertical (z+) in degrees [0 - 180]
        depths: dephts along the shank of the probe (m), starting from 0 at the tip and positive going up the shank
        """
        xyz = np.c_[sph2cart(self.channel_depths * scaling, theta, phi)] + np.array(
            (x, y, z)
        )
        return xyz

    def one_hot_real_encoder(self, real_labels):
        """
        real_labels: 1D array of real labels
        return: 2D array of one-hot encoded labels
        """
        label_idx_map = {
            label: idx for idx, label in enumerate(self.brain_template["aids"])
        }
        real_labels = [label_idx_map[label] for label in real_labels]
        return np.eye(self.n_classes)[real_labels]

    def region_prediction_from_localization(self):
        """
        localization:  with columns being the optimized values for [x, y, z, theta, phi, scaling]
        return: 1D array of region predictions
        """
        xyz = self.shift_scaling2xyz(self.opt_x)
        prob = self.decode_region_from_xyz(xyz)
        return prob

    def decode_region_from_xyz(self, xyz):
        """
        xyz: 2D array of shape (N, 3) with the coordinates in CCF space
        return: 1D array of region predictions
        """
        prob = self.brain_template["soft_boundaries"][
            self.ba._lookup(xyz, mode="clip"), :
        ]
        return prob
