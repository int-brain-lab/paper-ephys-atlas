import iblatlas.atlas
from spike_ephys.utils.visualization import plot_ref_histology
from spike_ephys.config import LOCAL_DATA_PATH
from ephys_atlas.plots import plot_cumulative_probas, plot_brain_regions
from ephys_atlas.data import load_voltage_features
from ephys_atlas.features import voltage_features_set
from matplotlib.gridspec import GridSpec
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import gaussian_kde
import scipy.stats
import seaborn as sns
from pathlib import Path


class InverseLocalizeViz:
    def __init__(self, save_dir, ba, brain_template, df_channels, df_features):
        self.save_dir = Path(save_dir)
        self.ba = ba
        self.br = ba.regions

        self.brain_template = brain_template
        self.df_channels = df_channels
        self.df_features = df_features

        features_list = voltage_features_set()
        self.df_features = self.df_features[features_list]

    def plot_inverse_localization(
        self,
        pid,
        planned_xyz,
        planned_tip,
        planned_opt,
        planned_xyz_opt,
        # planned_opt_history,
        xyz,
        # depths,
        pred_proba,
        # allen_ids,
        channels,
        region_ids,
        neuron_probs=None,
        neuron_depths=None,
    ):
        """
        Plot the inverse localization of the probe
        """
        depths = self.df_channels.loc[(pid, channels), "axial_um"].values
        allen_ids = self.df_channels.loc[(pid, channels), "atlas_id"].values
        ins = iblatlas.atlas.Insertion.from_track(xyz, brain_atlas=self.ba)
        x0, y0, z0, phi0, theta0 = (*ins.tip, ins.phi, ins.theta)
        xyz_svd = np.c_[iblatlas.atlas.sph2cart(depths / 1e6, theta0, phi0)] + np.array(
            (x0, y0, z0)
        )

        br = self.ba.regions

        # Define the figure and grid layout
        n_cols = 11 if neuron_probs is not None else 10
        fig = plt.figure(figsize=(24 + (2.4 if neuron_probs is not None else 0), 16))
        fig.suptitle(f"Probe {pid}", fontsize=16)

        # Create a GridSpec layout
        gs = GridSpec(2, n_cols, figure=fig, height_ratios=[1, 1])

        # --- First Row: Subplots from the planned insertion ---

        ax0 = fig.add_subplot(gs[0, 0:5])  # Combine three columns for coronal slice
        self.ba.plot_cslice(
            ap_coordinate=np.median(xyz[:, 1]), volume="annotation", ax=ax0, alpha=0.7
        )
        # ax0.plot(planned_opt[0] * 1e6, planned_opt[2] * 1e6, "r*")
        ax0.plot(
            planned_xyz_opt[:, 0] * 1e6,
            planned_xyz_opt[:, 2] * 1e6,
            label="optimized from planned insertion",
            linewidth=2,
        )

        ax0.plot(
            xyz[:, 0] * 1e6,
            xyz[:, 2] * 1e6,
            ".r",
            label="aligned channels",
            linewidth=2,
        )
        ax0.plot(planned_tip[0] * 1e6, planned_tip[2] * 1e6, "g*")
        ax0.plot(
            planned_xyz[:, 0] * 1e6,
            planned_xyz[:, 2] * 1e6,
            label="planned trajectory",
            linewidth=2,
        )
        ax0.plot(
            xyz_svd[:, 0] * 1e6,
            xyz_svd[:, 2] * 1e6,
            label="forward trajectory",
            linewidth=2,
        )
        ax0.set(title="Coronal Slice")
        ax0.legend()

        # Sagittal slice (subplot 1, 2)
        ax1 = fig.add_subplot(gs[0, 5:10])  # Combine three columns for sagittal slice
        self.ba.plot_sslice(
            ml_coordinate=np.median(xyz[:, 0]), volume="annotation", ax=ax1, alpha=0.7
        )
        # ax1.plot(planned_opt[1] * 1e6, planned_opt[2] * 1e6, "r*")
        ax1.plot(
            planned_xyz_opt[:, 1] * 1e6,
            planned_xyz_opt[:, 2] * 1e6,
            label="optimized from planned insertion",
            linewidth=2,
        )

        ax1.plot(
            xyz[:, 1] * 1e6,
            xyz[:, 2] * 1e6,
            ".r",
            label="aligned channels",
            linewidth=2,
        )
        ax1.plot(planned_tip[1] * 1e6, planned_tip[2] * 1e6, "g*")
        ax1.plot(
            planned_xyz[:, 1] * 1e6,
            planned_xyz[:, 2] * 1e6,
            label="planned trajectory",
            linewidth=2,
        )
        ax1.plot(
            xyz_svd[:, 1] * 1e6,
            xyz_svd[:, 2] * 1e6,
            label="forward trajectory",
            linewidth=2,
        )
        ax1.set(title="Sagittal Slice")
        ax1.legend()

        # ax2 = fig.add_subplot(gs[0, 8:10])
        # ax2.plot(planned_opt_history, label="planned")

        # ax2.legend()

        # ax2.set(title="Opt History")
        # ax2.set(xlabel="Iteration")
        # ax2.set(ylabel="Loss")

        # --- Third Row: Subplots from the Second Figure ---

        # Heatmap (subplot 2, 1)
        ax3 = fig.add_subplot(gs[1, 0:2])  # First column for heatmap
        sns.heatmap(
            scipy.stats.zscore(self.df_features.loc[pid, :]),
            ax=ax3,
            vmin=-2,
            vmax=2,
            cmap="Spectral",
            cbar=True,
        )
        ax3.set(title="z-scored features")
        ax3.invert_yaxis()

        ax4 = fig.add_subplot(gs[1, 2:4])
        plot_ref_histology(pid, self.df_channels, self.ba, ax4)

        # Brain regions: Allen (subplot 2, 2)
        ax5 = fig.add_subplot(gs[1, 4])
        plot_brain_regions(
            allen_ids,
            channel_depths=depths,
            brain_regions=br,
            display=True,
            ax=ax5,
            title="Allen",
        )

        # Brain regions: Real (subplot 2, 3)
        ax6 = fig.add_subplot(gs[1, 5])
        plot_brain_regions(
            region_ids,
            channel_depths=depths,
            brain_regions=br,
            display=True,
            ax=ax6,
            title="Real",
        )

        # Soft assignment probabilities (subplot 2, 4)
        ax7 = fig.add_subplot(gs[1, 6])
        plot_cumulative_probas(
            probas=self.brain_template["soft_boundaries"][
                self.ba._lookup(xyz, mode="clip"), :
            ],
            depths=depths,
            aids=self.brain_template["aids"],
            regions=self.ba.regions,
            ax=ax7,
            legend=False,
        )
        ax7.set(title="Soft assignment real")

        ax8 = fig.add_subplot(gs[1, 7])
        pr = self.brain_template["soft_boundaries"][
            self.ba._lookup(planned_xyz, mode="clip"), :
        ]
        plot_cumulative_probas(
            probas=pr,  # (ndepths x nregions) array of probabilities for each region that sum to 1 for each depth
            depths=depths,
            aids=self.brain_template["aids"],
            regions=self.ba.regions,
            ax=ax8,
            legend=False,
        )
        ax8.set(title="Soft assignment planned")

        # pdb.set_trace()

        # Classifier prediction (subplot 2, 5)
        ax9 = fig.add_subplot(gs[1, 8])
        plot_cumulative_probas(
            probas=pred_proba,
            depths=depths,
            aids=self.brain_template["aids"],
            regions=br,
            ax=ax9,
            legend=False,
        )
        ax9.set(title="Classifier Prediction")

        ax10 = fig.add_subplot(gs[1, 9])
        pr = self.brain_template["soft_boundaries"][
            self.ba._lookup(planned_xyz_opt, mode="clip"), :
        ]

        plot_cumulative_probas(
            probas=pr,  # (ndepths x nregions) array of probabilities for each region that sum to 1 for each depth
            depths=depths,
            aids=self.brain_template["aids"],
            regions=self.ba.regions,
            ax=ax10,
            legend=False,
        )
        ax10.set(title="Localized from Planned")

        # Per-neuron predictions panel (only in combined mode)
        if neuron_probs is not None and neuron_depths is not None:
            ax11 = fig.add_subplot(gs[1, 10])
            neuron_depths_um = np.asarray(neuron_depths) * 1e6
            aids = self.brain_template["aids"]
            pred_aid_idx = np.argmax(neuron_probs, axis=1)
            pred_aids = np.array([aids[i] for i in pred_aid_idx])
            aid_to_rgb = {int(self.br.id[i]): self.br.rgb[i] / 255
                          for i in range(len(self.br.id))}
            colors = np.array([aid_to_rgb.get(int(a), [0.5, 0.5, 0.5]) for a in pred_aids])
            jitter = np.random.uniform(-0.3, 0.3, size=len(neuron_depths_um))
            ax11.scatter(
                jitter,
                neuron_depths_um,
                c=colors,
                s=80,
                marker='o',
                alpha=0.7,
            )
            ax11.set_xlim(-0.5, 0.5)
            ax11.set_yticks([])
            ax11.set_xticks([])
            ax11.set(title="Neuron Pred.")

        # Synchronize ylim across all region/probability panels
        depth_ylim = (depths.min(), depths.max())
        shared_axes = [ax5, ax6, ax7, ax8, ax9, ax10]
        if neuron_probs is not None:
            shared_axes.append(ax11)
        for ax in shared_axes:
            ax.set_ylim(depth_ylim)

        fig.tight_layout()

        fig.savefig(self.save_dir.joinpath(f"probe_{pid}_localization.png"))

        plt.close(fig)


def plot_density_scatter(df1, df2, 
                             compare_column1='mse', compare_column2='mse',
                             xlabel="MSE", ylabel="Target MSE",
                             cmap='viridis', figsize=(6, 5), ax=None, log_scale=True,
):
    """
    Plot a log-log scatter of MSE values between alignment and localization DataFrames
    with point density estimated via Gaussian KDE.

    Parameters
    ----------
    df1 : pd.DataFrame
        DataFrame containing alignment/localization results (must include `compare_column1`).
    df2 : pd.DataFrame
        DataFrame containing alignment/localization results (must include `compare_column2`).
    compare_column1 : str, optional
        Column name in df1 for MSE values.
    compare_column2 : str, optional
        Column name in df2 for MSE values.
    xlabel : str, optional
        Label for the x-axis.
    ylabel : str, optional
        Label for the y-axis.
    cmap : str, optional
        Colormap for the scatter plot.
    figsize : tuple, optional
        Figure size (width, height).

    Returns
    -------
    fig, ax : matplotlib Figure and Axes
        The generated figure and axes objects.
    """

    # Compute min/max values across both DataFrames
    min_val = min(df1[compare_column1].min(), df2[compare_column2].min())
    max_val = max(df1[compare_column1].max(), df2[compare_column2].max())
    line_vals = np.logspace(np.log10(min_val), np.log10(max_val), 100) if log_scale else np.linspace(min_val, max_val, 100)

    # Extract x and y values
    x = df1[compare_column1].values
    y = df2[compare_column2].values

    # Log-transform for KDE if log_scale=True
    if log_scale:
        valid_mask = (x > 0) & (y > 0)
        x, y = x[valid_mask], y[valid_mask]
        log_x, log_y = np.log10(x), np.log10(y)
        xy = np.vstack([log_x, log_y])
    else:
        xy = np.vstack([x, y])

    # import pdb
    # pdb.set_trace()

    z = gaussian_kde(xy)(xy)

    # Sort by density
    idx = z.argsort()
    x, y, z = x[idx], y[idx], z[idx]

    # Create or use existing axis
    created_fig = False
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
        created_fig = True
    else:
        fig = ax.figure

    sc = ax.scatter(x, y, c=z, s=5, cmap=cmap, alpha=0.8)
    ax.plot(line_vals, line_vals, 'r--', label="y = x (Reference Line)")
    
    # Axis scaling
    if log_scale:
        ax.set_xscale('log')
        ax.set_yscale('log')

    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)

    # compute the mean values and show in the title
    ax.set_title(f'Mean {xlabel}: {np.mean(x):.2f}, Mean {ylabel}: {np.mean(y):.2f}')
    ax.legend()
    fig.colorbar(sc, ax=ax, label='Density')
    plt.tight_layout()

    if created_fig:
        plt.show()
    return fig, ax

