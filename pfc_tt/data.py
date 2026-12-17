import pathlib
from collections import defaultdict

import fklab.geometry.shapes
import fklab.io.neuralynx as nlx
import fklab.segments
import fklab.signals.multirate
import fklab.utilities.yaml as yaml
import h5py
import numpy as np
import pandas as pd

from .utilities import construct_plus_maze
from .utilities import extend_trial_times

__all__ = [
    "load_maze",
    "load_trial_times",
    "load_lfp_signals",
    "load_spike_data",
    "save_cv_to_hdf5",
    "load_cv_from_hdf5",
    "save_replay_decoding_to_hdf5",
    "load_replay_decoding_from_hdf5",
    "save_trajectory_fit_to_hdf5",
    "load_trajectory_fit_from_hdf5",
]


def load_maze(analysis_folder, data_folder=None, force=False, save=True):

    maze_file = analysis_folder.joinpath("maze.yaml")

    if force or not maze_file.exists():

        if data_folder is None:
            raise ValueError("Need raw data folder to load original maze definition.")

        # load maze (amaze output)
        with open(data_folder.joinpath("epochs", "training", "plusmaze"), "r") as file:
            maze = yaml.load(file, Loader=yaml.FullLoader)

        print("Creating plus maze definition", end="...")

        region_map = {
            "Center": "center",
            "P1": "platform1",
            "P2": "platform2",
            "P3": "platform3",
            "P4": "platform4",
        }

        regions = {
            region_map[key]: value["shape"]
            for key, value in maze["maze"]["shapes"].items()
            if key in region_map
        }

        reward_platforms = [
            region_map[key]
            for key, value in maze["maze"]["shapes"].items()
            if key in region_map
            and any([tag.strip() == "reward" for tag in value["tags"]])
        ]

        graph_maze = construct_plus_maze(
            regions["center"].center,
            [
                regions[region].center
                for region in ["platform{}".format(k) for k in [1, 2, 3, 4]]
            ],
            armlength=60.0,
        )

        if save:
            print("saving", end="...")
            with open(maze_file, "w") as fid:
                yaml.dump(
                    {
                        "maze": graph_maze,
                        "regions": regions,
                        "reward_platforms": reward_platforms,
                    },
                    fid,
                )

        print("done.")

    else:
        print("Loading plus maze definition.")
        with open(maze_file, "r") as file:
            data = yaml.load(file, Loader=yaml.FullLoader)
            graph_maze = data["maze"]
            regions = data["regions"]
            reward_platforms = data["reward_platforms"]

    return graph_maze, regions, reward_platforms


def load_trial_times(
    analysis_folder, data_folder=None, extension_time=10, force=False, save=True
):

    # extension_time argument only used
    # when extended trial times are (re)computed

    trial_file = analysis_folder.joinpath("trial_times.hdf5")

    if force or not trial_file.exists():

        if data_folder is None:
            raise ValueError("Need raw data folder to load original trial times.")

        print("Creating extended trial times", end="...")

        # to get zero time, find first non-empty ncs file in data folder
        for ncs_file in data_folder.glob("*.ncs"):
            if ncs_file.stat().st_size > nlx.NLXHEADERSIZE:
                break
        else:
            raise ValueError("No ncs file found. Cannot determine zero time.")

        zerotime = nlx.NlxOpen(ncs_file).starttime

        # trial times mark the start of a trial (as animal is put on the start platform)
        # and end of a trial (1 second after entering the reward platform)
        trialinfo = pd.read_csv(next(data_folder.glob("*trialtimes*")))
        trial_times = [
            [trialinfo["Begin_s"][trial], trialinfo["End_s"][trial]]
            for trial in range(len(trialinfo))
        ]
        trial_times = fklab.segments.Segment(np.array(trial_times) + zerotime)

        graph_maze, regions, reward_platforms = load_maze(analysis_folder)

        with h5py.File(
            data_folder.joinpath("epochs", "training", "position.hdf5"), "r"
        ) as behavior:
            behavior_time = behavior["time"][:]
            xypos = behavior["position"][:]

        extended_trial_times = extend_trial_times(
            trial_times,
            {key: value for key, value in regions.items() if key in reward_platforms},
            behavior_time,
            xypos,
            extension_time=extension_time,
        )

        if save:
            print("saving", end="...")
            with h5py.File(trial_file, "w") as fid:
                fid["load_trajectory_fit_from"] = trial_times
                fid["extended_trials"] = extended_trial_times
                fid.attrs["extension"] = extension_time

        print("done.")

    else:
        print("Loading extended trial times.")
        # load trial times
        with h5py.File(trial_file, "r") as fid:
            trial_times = fklab.segments.Segment(fid["trials"][:])
            extended_trial_times = fklab.segments.Segment(fid["extended_trials"][:])
            extension_time = fid.attrs["extension"]

    return extended_trial_times, trial_times, extension_time


def load_lfp_signals(data_folder, filenames, extra_time=0, fs=None, epochs=None):

    if epochs is None:
        epochs = [-np.inf, np.inf]

    epochs = fklab.segments.Segment(epochs)

    if not fs is None:
        fs = float(fs)

    tetrode_signals = []

    for f in filenames:

        print("Opening file {}".format(f), end="...")
        file = nlx.NlxOpen(data_folder.joinpath(f))

        file_fs = file.header["SamplingFrequency"]

        print("Loading data", end="...")
        tmp = [
            file.readdata(start=start - extra_time, stop=stop + extra_time)
            for start, stop in epochs
        ]

        if not fs is None and fs < file_fs:

            factor = int(file_fs // fs)

            if ~np.isclose(factor * fs, file_fs):
                raise ValueError(
                    "Desired sampling frequency {} is not an integer multiple of the original sampling frequency {} for file {}".format(
                        fs, file_fs, f
                    )
                )

            print("Downsampling", end="...")
            tmp = [
                (t[::factor], fklab.signals.multirate.decimate(x, factor))
                for t, x in tmp
            ]

        print("Done!")
        tetrode_signals.append(tmp)

    tetrode_trial_time = [x[0] for x in tetrode_signals[0]]
    tetrode_signals = [[y[1] for y in x] for x in tetrode_signals]

    return tetrode_trial_time, tetrode_signals


def load_spike_data(folder, tetrodes):
    """Load spikes of selected tetrodes, compute spike waveform features.

    Parameters
    ----------
    folder : str or Path
        Directory where Neiuralynx .ntt files are stored.
    tetrodes : [str,]
        Names of tetrodes. Files names are constructed by
        appending ".ntt".

    Returns
    -------
    dict of dicts
        For each tetrode a dictionary with spike time, amplitude,
        width and asymmetry.

    """

    folder = pathlib.Path(folder)

    result = {}

    for tt in tetrodes:
        print("Load spikes for tetrode {: <4}".format(tt), end="...")
        f = nlx.NlxOpen(folder.joinpath("{}.ntt".format(tt)), correct_inversion=True)
        time, waveform = f.data.spikes[:]

        print("Determine spike peak amplitude", end="...")
        with np.errstate(invalid="ignore"):
            # spikes are negative (hence looking for minimum)
            # but we define peak amplitude as positive
            amp = np.abs(np.min(waveform, axis=1))

            # get waveform on channel with largest peak amplitude
            peak_channel = np.argmax(amp, axis=1)
            peak_waveform = np.take_along_axis(
                waveform, peak_channel[:, None, None], axis=2
            )

            # compute width (in ms) as difference between overall
            # spike peak and trough
            # (a better way may be to look for the (first) trough following the peak)
            width = (
                np.argmax(peak_waveform, axis=1) - np.argmin(peak_waveform, axis=1)
            ).ravel()
            width = 1000.0 * width / f.header["SamplingFrequency"]

            # compute asymmetry between peak and trough amplitude
            wmin = np.abs(np.min(peak_waveform, axis=1))
            wmax = np.abs(np.max(peak_waveform, axis=1))
            asymmetry = (wmin - wmax) / (wmin + wmax)

        print("Done.")
        result[tt] = dict(time=time, amplitude=amp, width=width, asymmetry=asymmetry)

    return result


def save_cv_to_hdf5(cvresults, folder="", options={}):

    folder = pathlib.Path(folder)

    with h5py.File(folder.joinpath("decoding_cross_validation.hdf5"), "w") as fid:

        # save options
        for k, v in options.items():
            fid.attrs[k] = v

        fid.attrs["nfolds"] = len(cvresults)

        # save data
        for k, cvresult in enumerate(cvresults):
            group = fid.require_group("fold{}".format(k))
            cvresult.to_hdf5(group)


def load_cv_from_hdf5(filename):

    data = []

    with h5py.File(filename, "r") as fid:

        # load options
        options = {k: v for k, v in fid.attrs.items() if k != "nfolds"}

        nfolds = fid.attrs["nfolds"]

        for k in range(nfolds):
            data.append(
                fklab.decode_tools.maze.CVResult.from_hdf5(fid["fold{}".format(k)])
            )

    return data, options


def save_replay_decoding_to_hdf5(replay, folder="", options={}):

    folder = pathlib.Path(folder)

    with h5py.File(folder.joinpath("decoding_replay.hdf5"), "w") as fid:

        # save options
        for k, v in options.items():
            fid.attrs[k] = v

        group = fid.require_group("replay")
        group.attrs["n"] = len(replay)

        for k, x in enumerate(replay):
            group.create_dataset(str(k), data=x)

        # fid.attrs['trials'] = list(replay.keys())

        # for trial, data in replay.items():
        #     group = fid.require_group("trial{}".format(trial))
        #     group.attrs['n'] = len(data)
        #     for k, datum in enumerate(data):
        #         group.create_dataset(str(k), data=datum)


def load_replay_decoding_from_hdf5(filename):

    # data = defaultdict(list)
    data = []

    with h5py.File(filename, "r") as fid:

        # load options
        options = {k: v for k, v in fid.attrs.items() if k != "trials"}

        group = fid["replay"]
        n = group.attrs["n"]

        for k in range(n):
            data.append(group[str(k)][:])

        # trials = fid.attrs['trials'][:]

        # for trial in trials:
        #     group = fid['trial{}'.format(trial)]
        #     n = group.attrs['n']
        #     data[trial] = [group[str(k)][:] for k in range(n)]

    return data, options


def _save_to_group(result, group):

    if isinstance(result, (tuple, list)):
        group.attrs["n"] = len(result)
        group.attrs["_type"] = "list"
        for k, value in enumerate(result):
            subgroup = group.require_group(str(k))
            _save_to_group(value, subgroup)
    elif isinstance(result, dict):
        group.attrs["n"] = len(result)
        group.attrs["keys"] = list(result.keys())
        group.attrs["_type"] = "dict"
        for k, (key, value) in enumerate(result.items()):
            subgroup = group.require_group(str(k))
            subgroup.attrs["key"] = key
            _save_to_group(value, subgroup)
    else:
        try:
            result.to_hdf5(group)
            group.attrs["_type"] = type(result).__name__
            group.attrs["_module"] = type(result).__module__
        except AttributeError:
            group.create_dataset("data", data=result)


def _load_from_group(group):

    obj_type = None

    if "_type" in group.attrs:
        obj_type = group.attrs["_type"]

    if obj_type is None:
        return group["data"][:]
    elif obj_type == "list":
        n = group.attrs["n"]
        return [_load_from_group(group[str(k)]) for k in range(n)]
    elif obj_type == "dict":
        n = group.attrs["n"]
        return {
            group[str(k)].attrs["key"]: _load_from_group(group[str(k)])
            for k in range(n)
        }
    else:
        obj_mod = group.attrs["_module"]
        import importlib

        module = importlib.import_module(obj_mod)
        try:
            result = eval("module." + obj_type + ".from_hdf5(group)")
        except NameError:
            raise ValueError(
                "Could not load data of type {}. Please import.".format(obj_type)
            )

        return result


def save_trajectory_fit_to_hdf5(
    result, folder="", label="", filebase="replay_trajectory_particlefilter", options={}
):

    folder = pathlib.Path(folder)

    filename = "{base}{connector}{label}.hdf5".format(
        base=filebase, connector="_" if label else "", label=label
    )

    with h5py.File(folder.joinpath(filename), "w") as fid:

        # save options
        for k, v in options.items():
            fid.attrs[k] = v

        group = fid.require_group("result")

        _save_to_group(result, group)


def load_trajectory_fit_from_hdf5(
    folder, label="", filebase="replay_trajectory_fit" #particlefilter
):

    folder = pathlib.Path(folder)

    filename = "{base}{connector}{label}.hdf5".format(
        base=filebase, connector="_" if label else "", label=label
    )

    with h5py.File(folder.joinpath(filename), "r") as fid:

        # load options
        options = {k: v for k, v in fid.attrs.items()}

        group = fid.require_group("result")

        return _load_from_group(group), options
