import numpy as np
import matplotlib.pyplot as plt
import iblatlas.atlas as atlas


def plot_ref_histology(pid, df_channels, ba, ax=None):

    localCoordinates = df_channels.loc[pid, ["lateral_um", "axial_um"]].values

    depth_lim = [0, np.max(localCoordinates)]
    cmin, cmax = np.quantile(ba.image, [0.1, 0.98])

    xyz_samples = df_channels.loc[pid, ["x", "y", "z"]].values * 1e6
    traj = atlas.Trajectory.fit(xyz_samples / 1e6)
    vector_perp = np.array([1, -1 * traj.vector[0] / traj.vector[2]])
    extent = 2000
    steps = np.ceil(extent * 2 / ba.res_um).astype(int)
    image = np.zeros((xyz_samples.shape[0], steps))
    for i, xyz in enumerate(xyz_samples):
        origin = np.array([xyz[0], xyz[2]])
        anchor = np.r_[[origin + extent * vector_perp], [origin - extent * vector_perp]]
        xargmin = np.argmin(anchor[:, 0])
        xargmax = np.argmax(anchor[:, 0])
        perp_ml = np.linspace(anchor[xargmin, 0], anchor[xargmax, 0], steps)
        perp_ap = np.ones_like(perp_ml) * xyz[1]
        perp_dv = np.linspace(anchor[xargmin, 1], anchor[xargmax, 1], steps)
        idx = ba.bc.xyz2i(np.c_[perp_ml, perp_ap, perp_dv] / 1e6, mode="clip")
        idx[idx[:, 2] >= ba.image.shape[2], 2] = ba.image.shape[2] - 1
        image[i, :] = ba.image[idx[:, 1], idx[:, 0], idx[:, 2]]
    image = np.flipud(image)
    y_extent = [np.min(localCoordinates[:, 1]), np.max(localCoordinates[:, 1])]

    if ax is None:
        _, ax = plt.subplots(1, 1)

    ax.imshow(
        image,
        aspect="auto",
        extent=np.r_[[0, 4000], y_extent],
        cmap="bone",
        alpha=1,
        vmin=cmin,
        vmax=cmax,
    )
    ax.scatter(localCoordinates[:, 0] + extent, localCoordinates[:, 1], s=2, c="k")
    ax.set_ylim(depth_lim)
