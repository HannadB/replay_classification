import fklab.plot.plotfunctions
import matplotlib.patches
import matplotlib.pyplot as plt
import numpy as np

__all__ = [
    "plot_multiple_replay",
    "plot_replay_groups",
    "plot_replay_event",
    "plot_shuffle_scores",
]


def _check_props(props, default, n):

    if isinstance(props, dict):
        props = (dict(default, **props),) * n
    elif props is None:
        props = (default,) * n
    else:
        props = tuple(default if p is None else dict(default, **p) for p in props)

    return props


def plot_multiple_replay(
    data,
    binsize=0.02,
    axes=None,
    image_props=None,  # vmin, vmax, cmap, ...
    labels=None,
    label_props=None,
    borders=None,
    border_props=None,
    hlines=None,
    hline_props=None,
    spacing=2,
    x=0,
    ymin=0,
    ymax=1,
):

    # set default image properties
    default_image_props = dict(
        vmin=0, vmax=None, cmap="viridis", origin="lower", interpolation="none"
    )

    image_props = _check_props(image_props, default_image_props, len(data))

    global_vmin = min([np.min(k) for k in data])
    global_vmax = max([np.max(k) for k in data])

    for p in image_props:
        if p["vmin"] is None:
            p["vmin"] = global_vmin
        if p["vmax"] is None:
            p["vmax"] = global_vmax

    if labels is None:
        labels = [None] * len(data)

    default_label_props = dict(
        color="black", fontsize="medium", va="bottom", ha="center"
    )

    label_props = _check_props(label_props, default_label_props, len(data))

    if borders is None or isinstance(borders, bool):
        borders = [borders] * len(data)

    default_border_props = dict(linewidth=1, edgecolor="black", facecolor="none", lw=1)

    border_props = _check_props(border_props, default_border_props, len(data))

    if axes is None:
        fig, axes = plt.subplots(1, 1)

    default_hline_props = dict(color="white", lw=0.5, alpha=0.5)
    if isinstance(hline_props, dict):
        hline_props = dict(default_hline_props, **hline_props)

    spans = []

    for k, (val, image_prop, label, label_prop, border, border_prop) in enumerate(
        zip(data, image_props, labels, label_props, borders, border_props)
    ):

        n = val.shape[0]

        span = x, x + n * binsize

        axes.imshow(val.T, aspect="auto", extent=[*span, ymin, ymax], **image_prop)

        if border:
            rect = matplotlib.patches.Rectangle(
                (x, ymin), n * binsize, ymax - ymin, clip_on=False, **border_prop
            )
            axes.add_patch(rect)

        if not hlines is None:
            for l in hlines:
                axes.hlines(ymin + l * (ymax - ymin), *span, **hline_props)

        if label:
            axes.text(np.mean(span), ymax, label, **label_prop)

        x += (n + spacing) * binsize
        spans.append(span)

    return axes, spans


def _select_props(props, group):
    return [props[k] for k in group] if isinstance(props, (tuple, list)) else props


def plot_replay_groups(
    data,
    binsize=0.02,
    axes=None,
    show_empty_groups=True,
    groups=None,
    group_labels=None,
    group_label_props=None,
    scalebar=0.25,
    image_props=None,
    labels=None,
    label_props=None,
    borders=None,
    border_props=None,
    xspacing=1,
    yspacing=0.2,
    hlines=None,
    hline_props=None,
):

    N = len(data)

    if group_labels is None:
        group_labels = [""] * N
    elif isinstance(group_labels, str):
        group_labels = [group_labels] * N

    default_group_label_props = dict(color="black", fontsize="medium")

    group_label_props = _check_props(group_label_props, default_group_label_props, N)

    if groups is None:
        # single group
        groups = [np.arange(N)]

    y = -1
    yticklabels = []
    xmax = 0

    for groupid, group in enumerate(groups):

        if isinstance(group, slice):
            group = np.arange(*group.indices(N))

        if len(group) > 0:
            _, spans = plot_multiple_replay(
                [data[k] for k in group],
                binsize=binsize,
                axes=axes,
                ymin=y - 0.5 * (1 - yspacing),
                ymax=y + 0.5 * (1 - yspacing),
                spacing=xspacing,
                image_props=_select_props(image_props, group),
                label_props=_select_props(label_props, group),
                border_props=_select_props(border_props, group),
                labels=labels
                if labels is None or isinstance(labels, str)
                else [labels[k] for k in group],
                borders=borders
                if borders is None or isinstance(borders, bool)
                else [borders[k] for k in group],
                hlines=hlines,
                hline_props=hline_props,
            )

            xmax = max([xmax, spans[-1][-1]])

        if len(group) > 0 or show_empty_groups:
            y -= 1
            yticklabels.append(str(group_labels[groupid]).format(group=groupid + 1))

    axes.set(
        yticks=range(-len(yticklabels), 0),
        yticklabels=yticklabels[::-1],
        xlim=(0, xmax),
        ylim=(-len(yticklabels) - 1, 0),
        frame_on=False,
    )

    if scalebar:
        fklab.plot.plots.add_scalebar(
            axes,
            matchy=False,
            matchx=False,
            sizex=scalebar,
            sizey=0,
            hidex=True,
            hidey=False,
            loc="lower left",
            labelx="{} ms".format(1000 * scalebar),
        )

    return (0, xmax), len(yticklabels)


def plot_replay_event(
    posteriors, fit_result, maze, x=None, dt=0.02, animal_xy=None, title=""
):

    nt, nx = posteriors.shape

    if x is None:
        x = np.arange(nx)

    vmax = max(np.max(posteriors), np.max(fit_result.posteriors))

    node_points = np.cumsum([0.0] + maze.edgelengths.tolist())

    fig, ax = plt.subplots(
        1, 3, figsize=(12, 4), gridspec_kw={"width_ratios": [1, 1, 1.75]}
    )

    for k, y in enumerate([posteriors, fit_result.posteriors]):

        img = ax[k].imshow(
            y.T,
            vmin=0,
            vmax=vmax,
            aspect="auto",
            interpolation="none",
            origin="lower",
            extent=[0, 1000 * nt * dt, x[0], x[-1]],
        )

        for l in node_points[1:-1]:
            ax[k].axhline(l, color="white", lw=1, alpha=0.5)

    ax[0].set(ylabel="linearized position [cm]", xlabel="time [ms]", title="original")
    ax[1].set(xlabel="time [ms]", title="trajectory fit")

    peak_xy = maze.path2point(x[fit_result.peaks])

    maze.plot_path(axes=ax[2], color="black", alpha=0.2, lw=4)

    sz = 1 / (1 + np.sqrt(fit_result.variance))
    sz = 25 + (sz * 20) * 40

    scatter = ax[2].scatter(
        peak_xy[:, 0],
        peak_xy[:, 1],
        s=sz,
        c=1000 * (np.arange(nt) + 0.5) * dt,
        alpha=0.5,
        vmin=0,
        vmax=1000 * nt * dt,
    )

    if not animal_xy is None:
        ax[2].plot(
            *animal_xy, color="orange", marker=(7, 2, 0), ms=25, lw=0, label="rat"
        )

    ax[2].legend(markerscale=0.5, frameon=False)
    ax[2].set(xlabel="x location [pixels]", ylabel="y location [pixels]", title=title)

    plt.colorbar(img, ax=ax[:2], label="posterior probability")
    plt.colorbar(scatter, ax=ax[2], label="time [ms]")


def plot_shuffle_scores(shuffle_stats, candidate=0, metrics="similarity", **kwargs):

    if isinstance(metrics, str):
        metrics = [metrics]

    fig, ax = plt.subplots(
        len(metrics),
        len(shuffle_stats["shuffle_scores"]),
        sharex="row",
        sharey="row",
        **kwargs
    )

    ax = np.atleast_2d(ax)

    for m, metric in enumerate(metrics):
        for k, (shuffle_method, shuffle) in enumerate(
            shuffle_stats["shuffle_scores"].items()
        ):

            ax[m, k].hist(shuffle[metric][candidate], bins=21, color="lightgray")

            if "scores" in shuffle_stats:
                ax[m, k].axvline(shuffle_stats["scores"][metric][candidate], color="k")

            ax[m, k].set(xlabel=metric)

            if m == 0:
                ax[m, k].set(title=shuffle_method)

            if "pvalues" in shuffle_stats:
                p = shuffle_stats["pvalues"][shuffle_method][metric][candidate]
                ax[m, k].text(
                    0.5,
                    0.95,
                    "p={:.2f}".format(p),
                    ha="center",
                    va="top",
                    transform=ax[m, k].transAxes,
                    color="darkgreen" if p < 0.05 else "black",
                )

        ax[m, 0].set(ylabel="# shuffles")
