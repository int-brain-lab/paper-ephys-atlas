from spike_ephys.utils.probe_simulator import (
    xyz_to_ephys,
    simulate_probe_insertions_model_based,
    jitter_probes_with_roll,
    GeneToEphysEncoder,
    agea_encoder_train,
)

from spike_ephys.utils.encoding_utils import (
    extract_features_at_indices_per_probe,
    standardize_without_zeros,
    apply_3d_gaussian_blur,
    filter_bad_probes,
)
from iblatlas.genomics import agea
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from spike_ephys.config import BAD_INSERTION_LIST_PATH

from torch.utils.data import TensorDataset, DataLoader
import torch
import numpy as np
import json


class SyntheticDataGenerator:
    def __init__(
        self,
        agea_pca_n: int = 275,
        normalize_agea: str = "train",
        blur_features: bool = False,
    ):
        self.mean = None  # feature mean
        self.std = None  # feature std
        self.agea_mean = None  # agea mean
        self.agea_std = None  # agea std
        assert normalize_agea in [
            "train",
            "volume",
        ], "normalize_agea must be 'train' or 'volume'"
        self.agea_vol_pca, self.atlas = self.agea_prepare(
            blur_features, agea_pca_n, normalize=(normalize_agea == "volume")
        )
        self.normalize_agea = (
            normalize_agea == "train"
        )  # whether to normalize agea features based on training data
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.agea_vol_pca = self.agea_vol_pca.to(self.device)
        self.agea_to_ephys_model: None | GeneToEphysEncoder = (
            None  # will be set after training
        )

    def data_preparation(
        self, df_features, feature_list: list[str], split_val: bool = True
    ):
        """
        df_features: dataframe with features and xyz coordinates
        Prepare feature data:
        - standardize features
        - store mean and std for later use
        """
        probe_positions = []
        X_per_probe = []
        for pid, df_pid in df_features.groupby(level="pid"):
            xyz = np.zeros(
                (384, 3), dtype=np.float32
            )  # assume 384 is the max number of channels

            # Get channel indices
            channel_indices = df_pid.index.get_level_values("channel").to_numpy()

            # Get corresponding xyz positions
            xyz_values = df_pid[["x", "y", "z"]].values

            # Fill in only the existing channels
            xyz[channel_indices] = xyz_values[
                ::-1, :
            ].copy()  # Reversing the probe order to be up -> down

            probe_positions.append(xyz)

            x = np.zeros((384, len(feature_list)), dtype=np.float32)

            # Get the channel indices
            channel_idx = df_pid.index.get_level_values("channel").to_numpy()

            # Stack features into [C_available, F]
            values = np.stack([df_pid[feat].values for feat in feature_list], axis=-1)

            # Fill into correct channel positions
            x[channel_idx] = values
            X_per_probe.append(
                x[::-1, :].copy()
            )  # Reversing the probe order to be up -> down

        ephys_features = np.stack(X_per_probe)  # shape: [N, 384, F]
        probe_positions = np.stack(probe_positions)  # shape: [N, 384, 3]

        # Get unique pids in order of appearance (or sorted, if needed)
        unique_pids = df_features.index.get_level_values("pid").unique()

        # Filter probes where more than half of the positions are zeros
        bad_probe_filter = filter_bad_probes(probe_positions, unique_pids)

        with open(BAD_INSERTION_LIST_PATH, "r") as f:
            filter_pids = json.load(f)  # load the bad insertion list to be filtered

        filter_indices = [
            index
            for index, item in enumerate(unique_pids)
            if (item not in set(filter_pids + bad_probe_filter))
        ]

        if split_val:
            # shuffle the filtered indices
            np.random.seed(0)
            np.random.shuffle(filter_indices)

            train_ind = filter_indices[: int(0.875 * len(filter_indices))]
            val_ind = filter_indices[
                int(0.875 * len(filter_indices)) : len(filter_indices)
            ]
        else:
            train_ind = filter_indices

        agea_features = extract_features_at_indices_per_probe(
            self.agea_vol_pca, probe_positions, self.atlas.bc, device=self.device
        )  # shape: [N, 384, agea_pca_n]

        # Split to train-val-test sets
        agea_train = agea_features[train_ind]
        ephys_train = torch.tensor(ephys_features[train_ind], device=self.device)
        # standardize ephys features
        ephys_train, self.mean, self.std = standardize_without_zeros(ephys_train)
        if self.normalize_agea:
            agea_train, self.agea_mean, self.agea_std = standardize_without_zeros(
                agea_train
            )
        if split_val:
            agea_val = agea_features[val_ind]
            ephys_val = torch.tensor(ephys_features[val_ind], device=self.device)

            # standardize ephys features

            ephys_val, _, _ = standardize_without_zeros(ephys_val, self.mean, self.std)

            if self.normalize_agea:
                agea_val, _, _ = standardize_without_zeros(
                    agea_val, self.agea_mean, self.agea_std
                )
        else:
            agea_val = None
            ephys_val = None

        return (
            ephys_train,
            ephys_val,
            agea_train,
            agea_val,
            # probe_positions[train_ind],
            # probe_positions[val_ind],
        )

    def agea_prepare(
        self, blur_features: bool = False, pca_n: int = 275, normalize: bool = False
    ):
        """
        Prepare AGEA data
        pca_n: number of PCA components to keep
        """
        # Load agea data
        df_genes, gene_vols, atlas = agea.load(label="processed")
        if blur_features:
            print("Applying Gaussian blur to AGEA features...")
            gene_vols = (
                apply_3d_gaussian_blur(
                    torch.tensor(gene_vols, device=self.device), kernel_size=15, sigma=3
                )
                .cpu()
                .numpy()
            )
        size_x, size_z, size_y = gene_vols.shape[1:]

        xgenes = gene_vols.reshape(gene_vols.shape[0], -1).T.astype(np.float32)
        scaler = StandardScaler().fit(xgenes)
        xgenes = scaler.transform(xgenes)
        pca = PCA(n_components=pca_n).fit(xgenes)
        X_pca = pca.transform(xgenes)
        X_pca = X_pca.reshape(size_x, size_z, size_y, pca_n)
        if normalize:
            scaler = StandardScaler().fit(X_pca.reshape(-1, pca_n))
            X_pca = scaler.transform(X_pca.reshape(-1, pca_n)).reshape(
                size_x, size_z, size_y, pca_n
            )
            self.agea_mean = torch.tensor(0)
            self.agea_std = torch.tensor(1)
        agea_vol_pca = torch.tensor(np.moveaxis(X_pca, -1, 0))
        return agea_vol_pca, atlas

    def train(self, df_features, feature_list: list[str]):
        (
            ephys_train,
            ephys_val,
            agea_train,
            agea_val,
            # probe_positions_train,
            # probe_positions_val,
        ) = self.data_preparation(df_features, feature_list, split_val=False)

        train_loader = DataLoader(
            TensorDataset(agea_train, ephys_train), batch_size=32, shuffle=True
        )
        if agea_val is not None and ephys_val is not None:
            val_loader = DataLoader(
                TensorDataset(agea_val, ephys_val), batch_size=32, shuffle=True
            )
        else:
            val_loader = None

        print("Training agea->ephys model")

        self.agea_to_ephys_model = GeneToEphysEncoder(
            input_dim=agea_train.shape[-1],
            latent_dim=ephys_train.shape[-1],
            hidden=256,
            nhead=4,
            nlayers_enc=2,
            dropout=0.0,
            max_channels=384,
        ).to(self.device)

        # Train the model
        self.agea_to_ephys_model = agea_encoder_train(
            self.agea_to_ephys_model,
            train_loader,
            val_loader,
            epochs=20,
            lr=1e-3,
            weight_decay=1e-4,
            device=self.device,
            patience=10,
            delta=1e-4,
            model_path="gene2ephys_model.pth",
            early_stop=False,
        )

        # Quick R^2 report on the held-out split
        with torch.no_grad():
            ephys_pred = self.std * self.agea_to_ephys_model(agea_val) + self.mean
            ephys_val_orig = ephys_val * self.std + self.mean

        r2_list = []
        for i in range(ephys_pred.shape[2]):
            ss_res = torch.sum((ephys_val_orig[:, :, i] - ephys_pred[:, :, i]) ** 2)
            ss_tot = torch.sum(
                (ephys_val_orig[:, :, i] - torch.mean(ephys_val_orig[:, :, i])) ** 2
            )
            r2_list.append((1 - ss_res / ss_tot).item())
        print(f"R² per feature: {r2_list}")

        # Save R² list to a text file
        with open("r2_per_feature.txt", "w") as f:
            for r2 in r2_list:
                f.write(f"{r2}\n")

    def generate_synthetic_data(self, n_probes: int = 100, original_scale: bool = True):
        """
        Generate synthetic ephys data by simulating probe insertions
        n_probes: number of probes to simulate
        jitter: whether to apply jitter to the probe insertions
        """
        assert (
            self.agea_to_ephys_model is not None
        ), "Model not trained yet. Please call train() first."

        print("Simulating probes")
        sim_positions, ephys_features = simulate_probe_insertions_model_based(
            self.agea_to_ephys_model,
            self.agea_mean,
            self.agea_std,
            self.agea_vol_pca,
            self.atlas,
            num_insertions=n_probes,
            z_spacing_um=20,
            xy_spacing_um=0,
            device=self.device,
        )
        if original_scale:
            ephys_features = (
                ephys_features.cpu().numpy() * self.std.cpu().numpy()
                + self.mean.cpu().numpy()
            )

        sim_positions = sim_positions * 1e-6  # to meters

        print("Simulating target probes")
        simulated_targets = jitter_probes_with_roll(
            sim_positions,
            offset_mean=0,
            offset_std=3e-4,
            offset_clip=1e-3,
            roll_std_deg=20.0,
            roll_max_deg=60.0,
            anchor="centroid",
            brain_bounds=(
                (self.atlas.bc.xlim[0], self.atlas.bc.xlim[1]),
                (self.atlas.bc.ylim[1], self.atlas.bc.ylim[0]),
                (self.atlas.bc.zlim[1], self.atlas.bc.zlim[0]),
            ),
        )
        return simulated_targets, ephys_features, sim_positions
