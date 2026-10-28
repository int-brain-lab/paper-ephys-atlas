"""Panel labels of the paper's figures, placed by one rule in every figure.

Each label sits at the top left of its panel, outside everything the panel draws (tick labels, axis
labels, titles, legends), so it never overlaps the plot. The labels of the panels of one row share
one height, and the labels of the panels of one column share one left edge.

Register the labels while building a figure, then place them all right before saving it:

    panel_label(ax, "a")               # a panel of one axes
    panel_label([ax1, ax2, cax], "b")  # a panel of several axes: their union
    place_panel_labels(fig)
"""

import numpy as np
from matplotlib.transforms import Bbox

FONT_SIZE = 9  # pt, bold
PAD_PT = 1.5  # between the top of a panel and the bottom of its label
ROW_TOL = 0.025  # figure fraction: panels whose frames start this close in height share a row
COL_TOL = 0.03  # figure fraction: panels whose left edges are this close share a column
LEFT_TOL = 0.15  # figure fraction: the first panels of the rows within this of the left edge share it


def panel_label(axes, label: str, **_ignored):
    """Register ``label`` for the panel made of ``axes`` (one axes or a list); drawn by
    :func:`place_panel_labels`. Extra keywords of the former per-figure helpers are ignored."""
    axes = list(axes) if isinstance(axes, (list, tuple, np.ndarray)) else [axes]
    fig = axes[0].figure
    if not hasattr(fig, "_panel_labels"):
        fig._panel_labels = {}
    fig._panel_labels[label] = axes


def _clusters(values, tol):
    """Groups of indices whose sorted values are within ``tol`` of their neighbour."""
    order = np.argsort(values)
    groups, current = [], [order[0]]
    for i, j in zip(order[:-1], order[1:]):
        if values[j] - values[i] <= tol:
            current.append(j)
        else:
            groups.append(current)
            current = [j]
    groups.append(current)
    return groups


def place_panel_labels(fig, *, fontsize: float = FONT_SIZE, pad_pt: float = PAD_PT, row_tol: float = ROW_TOL,
                       col_tol: float = COL_TOL, rows=None, columns=None, verbose: bool = True):
    """Draw the registered labels of ``fig``.

    ``rows``: optional list of label strings (e.g. ``["ab", "cde"]``) that fixes which labels share
    a height, when the frames alone do not tell (panels of different heights in one row).
    ``columns``: optional label strings that share a left edge on top of the automatic columns
    (e.g. ``["ac"]`` for a panel whose tick labels reach farther left than the one above it).
    """
    registry = getattr(fig, "_panel_labels", {})
    if not registry:
        return []
    fig.draw_without_rendering()
    renderer = fig._get_renderer()
    to_fig = fig.transFigure.inverted()
    labels = list(registry)
    tight, frame = [], []
    for lab in labels:
        axes = [ax for ax in registry[lab] if ax.get_visible()]
        tight.append(Bbox.union([ax.get_tightbbox(renderer) for ax in axes]).transformed(to_fig))
        frame.append(Bbox.union([ax.get_position() for ax in axes]))
    top = np.array([b.y1 for b in tight])
    left = np.array([b.x0 for b in tight])

    if rows is None:
        row_groups = _clusters(-np.array([b.y1 for b in frame]), row_tol)
    else:
        row_groups = [[labels.index(c) for c in r] for r in rows]
    y = np.empty(len(labels))
    for g in row_groups:
        y[g] = top[g].max()
    x = np.empty(len(labels))
    col_groups = _clusters(left, col_tol)
    # The first label of every row starts the left column, one label on top of the other.
    firsts = [labels[min(g, key=lambda i: left[i])] for g in row_groups]
    firsts = [lab for lab in firsts if left[labels.index(lab)] - left.min() <= LEFT_TOL]
    for c in [firsts] + list(columns or []):  # merge the automatic columns of these labels
        members = {labels.index(lab) for lab in c}
        merged = [i for g in col_groups if members & set(g) for i in g]
        col_groups = [g for g in col_groups if not members & set(g)] + [merged]
    for g in col_groups:
        x[g] = left[g].min()

    pad = pad_pt / 72.0 / fig.get_size_inches()[1]
    texts = [fig.text(xi, yi + pad, lab, fontsize=fontsize, fontweight="bold", ha="left", va="bottom")
             for lab, xi, yi in zip(labels, x, y)]

    if verbose:  # a label that overlaps another panel (the rows are too close)
        fig.draw_without_rendering()
        others = [ax.get_tightbbox(renderer).transformed(to_fig) for ax in fig.axes if ax.get_visible()]
        for t, lab in zip(texts, labels):
            box = t.get_window_extent(renderer).transformed(to_fig)
            own = Bbox.union([ax.get_tightbbox(renderer).transformed(to_fig) for ax in registry[lab]])
            for b in others:
                if b.overlaps(box) and not (b.x0 >= own.x0 - 1e-6 and b.x1 <= own.x1 + 1e-6 and b.y1 <= own.y1 + 1e-6):
                    inter = Bbox.intersection(b, box)
                    if inter is not None and inter.width * inter.height > 1e-5:
                        print(f"[panel labels] '{lab}' overlaps an axes at {np.round(b.bounds, 3)}")
                        break
    return texts
