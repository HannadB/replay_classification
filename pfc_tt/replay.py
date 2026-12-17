import dataclasses
import functools
import itertools

import fklab.decode_tools
import fklab.statistics.distances
import fklab.statistics.particlefilter as pf
import numpy as np
import scipy.interpolate
from joblib import delayed
from joblib import Parallel

from .data import load_trajectory_fit_from_hdf5
from .data import save_trajectory_fit_to_hdf5

__all__ = [
    "setup_decoding",
    "TrajectoryFitResult",
    "TrajectoryFitter",
    "setup_trajectory_fit",
    "compute_trajectory_fit",
    "combine_pvalues",
    "compute_shuffle_statistics",
    "trajectory_span",
    "trajectory_coverage",
]


def setup_decoding(maze, pos_t, pos, tt_data, options):
    """Set up position decoding on maze for tetrode spiking data.

    Parameters
    ----------
    maze : shape
    pos_t : (n,) array
        Time vector for position data.
    pos : (n,2) array
        Array with (x,y) coordinates.
    tt_data : dict of dicts
        Dictionary with for each tetrode a dictionary with at least
        time and amplitude fields.
    options : dict
        Dictionary with decoding options. Required options are:
        grid_resolution, fine_grid_resolution, pos_bw, amp_bw,
        amp_threshold, video_tracking_fs, compression, decode_bin

    Returns
    -------
    dict

    """

    maze_data, maze_converter = fklab.decode_tools.prepare_maze_for_encoding(
        maze,
        dx=options["grid_resolution"],
        oversampling=options["grid_resolution"] / options["fine_grid_resolution"],
    )

    pos_space, pos_grid = fklab.decode_tools.space_and_grid_from_maze(
        maze_data, bandwidth=options["pos_bw"], direction=False
    )

    # map all xy positions to maze
    linear_pos = maze.point2path(pos)[0]

    # create nearest neighbor interpolator for mapped positions for future use
    linear_pos_interpolator = scipy.interpolate.interp1d(
        pos_t, linear_pos[:, None], axis=0, kind="nearest", bounds_error=False
    )   

    spike_space = fklab.decode_tools.spike_amp_encoding_space(
        n=4, bandwidth=options["amp_bw"]
    )

    stim_time, stim, valid_epochs = fklab.decode_tools.prepare_maze_stimulus(
        time=pos_t,
        position=linear_pos,
        direction=None,
        select_position=None,
        convert_position=None,
    )

    spike_data = fklab.decode_tools.prepare_spike_data(
        data=tt_data,
        stimulus=linear_pos,
        stimulus_time=pos_t,
        select_tt=None,
        select_amp=options["amp_threshold"],
        select_width=None,
    )

    # let's use the factory function to create our decoder building function for our data
    build_decoder = fklab.decode_tools.decoder_factory(
        stimulus_space=pos_space,
        stimulus_grid=pos_grid,
        stimulus_duration=1.0 / options["video_tracking_fs"],
        compression=options["compression"],
        stimulus=stim,
        stimulus_time=stim_time,
        event_time=list(spike_data["time"].values()),
        event_data=list(spike_data["amplitude"].values()),
        event_stimulus=[v[:, None] for v in spike_data["stimulus"].values()],
        event_space=spike_space,
    )

    # let's use the factory function to create our data building function for our data
    build_data = fklab.decode_tools.data_factory(
        decode_bin=options["decode_bin"],
        event_time=list(spike_data["time"].values()),
        event_data=list(spike_data["amplitude"].values()),
    )

    return {
        "maze_data": maze_data,
        "maze_converter": maze_converter,
        "pos_space": pos_space,
        "pos_grid": pos_grid,
        "linear_pos": linear_pos,
        "linear_pos_interpolator": linear_pos_interpolator,
        "spike_space": spike_space,
        "stim_time": stim_time,
        "stim": stim,
        "valid_epochs": valid_epochs,
        "spike_data": spike_data,
        "build_decoder": build_decoder,
        "build_data": build_data,
    }


@dataclasses.dataclass(frozen=True)
class TrajectoryFitResult:
    variance: np.ndarray
    peaks: np.ndarray
    metrics: dict
    posteriors: np.ndarray = None

    def to_hdf5(self, group):
        if not self.posteriors is None:
            group.create_dataset("posteriors", data=self.posteriors)
        group.create_dataset("variance", data=self.variance)
        group.create_dataset("peaks", data=self.peaks)

        metrics = group.require_group("metrics")
        for key, value in self.metrics.items():
            metrics.attrs[key] = value

    @staticmethod
    def from_hdf5(group):
        return TrajectoryFitResult(
            posteriors=None if not "posteriors" in group else group["posteriors"][:],
            variance=group["variance"][:],
            peaks=group["peaks"][:],
            metrics={key: value for key, value in group["metrics"].attrs.items()},
        )

    def save_to_hdf5(self, filename, groupname):
        pass

    @staticmethod
    def load_from_hdf5(filename, groupname):
        pass

    @staticmethod
    def merge(results):
        variances = np.stack([x.variance for x in results])

        if all([x.posteriors is None for x in results]):
            posteriors = None
        else:
            posteriors = np.stack(
                [
                    np.full_like(x.posteriors, np.nan)
                    if x.posteriors is None
                    else x.posteriors
                    for x in pseudo_result[5]
                ]
            )

        peaks = np.stack([x.peaks for x in results])

        metrics = functools.reduce(set.union, (set(x.metrics.keys()) for x in results))

        metrics = {
            m: np.stack([x.metrics.get(m, np.nan) for x in results]) for m in metrics
        }

        return TrajectoryFitResult(
            posteriors=posteriors, variance=variances, peaks=peaks, metrics=metrics
        )


# define helper class for fitting trajectory on maze from posteriors

# note that we should really be using the likelihoods, but because
# we have used a uniform prior, the likelihood and posterior are
# the same up to a scaling factor.


class TrajectoryFitter:
    def __init__(self, model, distance_matrix, cross_distance_matrix, nparticles=1000):

        self._particle_filter = pf.ParticleFilter(model, nparticles=nparticles)
        self._model = model
        self._distance_matrix = distance_matrix
        self._cross_distance_matrix = cross_distance_matrix

        # pre-computation of the model's transition matrix
        self._model.transition_matrix()

    def fit(self, candidate, bandwidth=2.5, keep_posterior=True, metrics=None):

        if metrics is None:
            # possible values: 'mean variance', 'similarity', 'weighted rms',
            # 'hellinger', 'weighted distance', 'bhattacharyya coefficient',
            # 'bhattacharyya distance'
            metrics = ("mean variance", "similarity")

        # bayesian smoothing
        real_particles, real_weights = self._particle_filter.smooth(candidate)

        # compute posteriors
        posterior = np.row_stack(
            [
                pf.discrete_kernel_density(
                    self._cross_distance_matrix.T,
                    self._model.statespace.states[real_particles[t], 0],
                    bandwidth=bandwidth,
                    weights=real_weights[t],
                )
                for t in range(candidate.shape[0])
            ]
        )

        posterior /= np.sum(posterior, axis=1, keepdims=True)

        # find peak in posterior
        # and compute variance
        variance = np.zeros(candidate.shape[0])
        peak = np.zeros(len(posterior), dtype=int)

        for k, p in enumerate(posterior):
            peak[k] = np.argmax(p)
            variance[k] = np.sum(p * (self._distance_matrix[peak[k]] ** 2))

        # compute metrics comparing pre- and post-fit posteriors
        scores = {}

        for metric in metrics:
            if metric == "mean variance":
                scores[metric] = np.sqrt(np.sum(variance))
            elif metric == "similarity":
                scores[metric] = np.mean(np.sum(candidate * posterior, axis=1))
            elif metric == "hellinger":
                scores[metric] = np.mean(
                    fklab.statistics.distances.hellinger_distance(
                        posterior, candidate, axis=1
                    )
                )
            elif metric == "weighted distance":
                scores[metric] = np.mean(
                    fklab.statistics.distances.prob_weighted_distance(
                        posterior,
                        candidate,
                        distances=self._distance_matrix,
                        axis=1,
                        exponent=1,
                    )
                )
            elif metric == "weighted rms":
                scores[metric] = np.mean(
                    fklab.statistics.distances.prob_weighted_distance(
                        posterior,
                        candidate,
                        distances=self._distance_matrix,
                        axis=1,
                        exponent=2,
                    )
                )
            elif metric == "bhattacharyya coefficient":
                scores[metric] = np.mean(
                    fklab.statistics.distances.bhattacharyya_coefficient(
                        posterior, candidate, axis=1
                    )
                )
            elif metric == "bhattacharyya distance":
                scores[metric] = np.mean(
                    fklab.statistics.distances.bhattacharyya_distance(
                        posterior, candidate, axis=1
                    )
                )

        return TrajectoryFitResult(
            variance=variance,
            peaks=peak,
            metrics=scores,
            posteriors=posterior if keep_posterior else None,
        )


def setup_trajectory_fit(maze, likelihood_grid, return_full=False, **options):
    # create a connected graph of discrete points Px on the maze
    # the discrete locations Px represent the possible particle locations
    connected_maze_graph, Px = pf.graph_to_nx(
        maze, options["nodes"], dx=options["particle_dx"]
    )

    Lx = likelihood_grid

    # pre-compute the distance matrix between
    # the particle and decoding locations
    DLP = np.abs(
        maze.distance(
            Lx[:, None] + np.zeros((1, len(Px))), Px[None, :] + np.zeros((len(Lx), 1))
        )
    )

    # pre-compute the distance matrix between
    # decoding locations
    DL = np.abs(
        maze.distance(
            Lx[:, None] + np.zeros((1, len(Lx))), Lx[None, :] + np.zeros((len(Lx), 1))
        )
    )

    # Create model on maze graph with desired swap and step size probability functions
    # the likelihood function uses a kernel method to interpolate
    # the likelihood at particle locations
    trajectory_model = pf.discrete_graph_model(
        graph=connected_maze_graph,
        swapfcn=pf.swapfcn(options["pswap"]),
        stepfcn=pf.halfnormal_stepfcn(mu=options["stepsize"]),
        # likelihoodfcn=functools.partial(_helper, bandwidth=options['interp_bw'], DLP=DLP)
        likelihoodfcn=lambda x, y: pf.discrete_kernel_density(
            DLP, weights=y, bandwidth=options["interp_bw"]
        )[x[:, 0]],
    )

    trajectory_fit = TrajectoryFitter(
        model=trajectory_model,
        distance_matrix=DL,
        cross_distance_matrix=DLP,
        nparticles=options["nparticles"],
    )

    if return_full:
        extra = dict(
            connected_graph=connected_maze_graph,
            Px=Px,
            Lx=Lx,
            DLP=DLP,
            DL=DL,
            model=trajectory_model,
        )
        return trajectory_fit, extra
    else:
        return trajectory_fit


def _trajectory_fit_helper(
    candidate, trajectory_fitter, shuffle_fcn, nshuffles=100, **kwargs
):

    return [
        trajectory_fitter(shuffle_fcn(candidate), **kwargs)
        for shuffle in range(nshuffles)
    ]


def compute_trajectory_fit(
    data=None,
    fitter=None,
    shuffle_fcn=None,
    nshuffles=100,
    bandwidth=2.5,
    keep_posterior=None,
    metrics=("similarity",),
    save=True,
    folder="",
    label="",
    keys=None,
    recompute=False,
    parallel=True,
    n_jobs=-1,
    verbose=True,
):

    options = {
        "bandwidth": bandwidth,
        "keep_posterior": (
            keep_posterior
            if not keep_posterior is None
            else (True if shuffle_fcn is None else False)
        ),
        "metrics": metrics,
    }

    filebase = "replay_trajectory_fit"

    if not recompute:
        try:
            fit_result, options = load_trajectory_fit_from_hdf5(
                folder=folder, label=label, filebase=filebase
            )
        except OSError:
            # file does not exist
            recompute = True

    if recompute:

        if data is None or fitter is None:
            raise ValueError("Please provide data to recompute.")

        if not parallel:
            if shuffle_fcn is None:
                fit_result = [fitter(candidate, **options) for candidate in data]
            else:
                fit_result = [
                    _trajectory_fit_helper(
                        candidate, fitter, shuffle_fcn, nshuffles=nshuffles, **options
                    )
                    for candidate in data
                ]

                fit_result = [
                    TrajectoryFitResult.merge(result) for result in fit_result
                ]

        else:
            if shuffle_fcn is None:
                fit_result = Parallel(
                    n_jobs=n_jobs, prefer="processes", verbose=11 if verbose else 0
                )(delayed(fitter)(candidate, **options) for candidate in data)
            else:
                fit_result = Parallel(
                    n_jobs=n_jobs, prefer="processes", verbose=11 if verbose else 0
                )(
                    delayed(_trajectory_fit_helper)(
                        candidate, fitter, shuffle_fcn, nshuffles=nshuffles, **options
                    )
                    for candidate in data
                )

                fit_result = [
                    TrajectoryFitResult.merge(result) for result in fit_result
                ]

                # fit_result = dask.compute(
                #     dask.delayed(_trajectory_fit_helper)(
                #         candidate, fitter, shuffle_fcn,
                #         nshuffles=nshuffles,
                #         **options
                #     ) for candidate in data
                # )
                # futures = client.map(
                #     lambda n: _trajectory_fit_helper(
                #         n, trajectory_fitter=fitter,
                #         shuffle_fcn=shuffle_fcn,
                #         nshuffles=nshuffles,
                #         **options
                #     ),
                #     data
                # )
                # fit_result = client.gather(futures)

        if not keys is None:
            fit_result = {key: value for key, value in zip(keys, fit_result)}

        if save:
            save_trajectory_fit_to_hdf5(
                fit_result,
                folder=folder,
                label=label,
                filebase=filebase,
                options=options,
            )

    return fit_result, options


def combine_pvalues(p, method="fisher"):
    # See: https://stats.stackexchange.com/a/160804/94255
    if method == "nichols":
        return np.max(p)
    elif method == "friston":
        return np.max(p) ** len(p)
    
        """ some versions of scipy have a bug and the p-value for pearson may need to be inverted"""
        # elif method=='pearson':
        #     return 1 - scipy.stats.combine_pvalues(p, method=method)[1]
    else:
        return scipy.stats.combine_pvalues(p, method=method)[1]
        


def compute_shuffle_statistics(
    fit_result, shuffle_result, metrics, pval_combine_method="fisher", alpha=0.05
):

    scores = {m: np.stack([k.metrics[m] for k in fit_result]) for m in metrics}

    shuffle_scores = dict()

    for key, shuffles in shuffle_result.items():
        shuffle_scores[key] = {
            m: np.stack([k.metrics[m] for k in shuffles]) for m in metrics
        }

    # compute p-values for each type of shuffle and each metric
    pval = {
        key: {
            m: fklab.statistics.core.monte_carlo_pvalue(
                value[m].T,
                scores[m],
                tails=(
                    "right"
                    if m in ("similarity", "bhattacharyya coefficient")
                    else "left"
                ),
            )
            for m in metrics
        }
        for key, value in shuffle_scores.items()
    }

    # compute p-values for all possible combinations of shuffles
    # we pick a method for combining p-values
    # see: https://stats.stackexchange.com/a/160804/94255
    # available methods: 'nichols', 'friston', 'fisher', 'stouffer', 'tippett', 'pearson', 'mudholkar_george'
    shuffle_types = list(shuffle_scores.keys())

    for n in range(1, len(shuffle_types)):

        pval.update(
            {
                " x ".join(x): {
                    m: np.stack(
                        [
                            combine_pvalues(p, method=pval_combine_method)
                            for p in np.column_stack([pval[y][m] for y in x])
                        ]
                    )
                    for m in metrics
                }
                for x in itertools.combinations(shuffle_types, n + 1)
            }
        )

    significant = {
        key: {m: value[m] < alpha for m in metrics} for key, value in pval.items()
    }

    significant_percent = {
        key: {m: 100 * np.mean(value[m]) for m in metrics}
        for key, value in significant.items()
    }

    return {
        "scores": scores,
        "shuffle_scores": shuffle_scores,
        "pvalues": pval,
        "significant": significant,
        "significant_percent": significant_percent,
        "alpha": alpha,
        "pval_combine_method": pval_combine_method,
    }


def trajectory_span(peaks, distances):

    # pairwise distances between all peaks
    d = distances[peaks[:, None], peaks[None, :]]

    # look for maximum distance
    m = np.max(d)

    # find largest time span
    t = np.argwhere(np.triu(d) == m)
    t = t[np.argmax(t[:, 1] - t[:, 0]), :]

    return m, peaks[t], t


def trajectory_coverage(peaks, distances, narms=4):

    dpairs = distances[peaks[:, None], peaks[None, :]]

    d = distances[peaks]

    coverage = np.any(
        np.isclose(d[:-1, :] + d[1:, :], np.diag(dpairs, 1)[:, None]), axis=0
    )

    coverage_per_arm = 100 * np.mean(np.reshape(coverage, (narms, -1)), axis=1)

    return coverage, coverage_per_arm
