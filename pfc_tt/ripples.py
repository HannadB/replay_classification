import pathlib
from collections import defaultdict

import fklab.segments
import h5py

__all__ = ["save_ripples_to_hdf5", "load_ripples_from_hdf5", "select_tt_csc_files"]


def save_ripples_to_hdf5(data, folder="", method="classical", options={}):
    """Save the result of ripple detection to file.

    Parameters
    ----------
    data : list of (n,2) array-like
        Per-trial ripple segments.
    folder : str or Path
        Destination folder.
    method : str
        Ripple detection method.
    options : dict
        Options used for ripple detection.

    """

    folder = pathlib.Path(folder)

    with h5py.File(folder.joinpath("ripples_{}.hdf5".format(method)), "w") as fid:

        # save options
        for k, v in options.items():
            fid.attrs[k] = v

        fid.attrs["method"] = method

        # save ripple segments by trial
        group = fid.require_group("ripples")

        group.attrs["ntrials"] = len(data)

        for trial, r in enumerate(data):
            group.create_dataset(str(trial), data=r)


def load_ripples_from_hdf5(filename):
    """Load the result of ripple detection from file.

    Parameters
    ----------
    filename : str or Path

    Returns
    -------
    data : list of Segment
        Per-trial ripple segments.
    options : dict
        Ripple detection options.

    """

    with h5py.File(filename, "r") as fid:

        # load options
        options = {k: v for k, v in fid.attrs.items()}

        ntrials = fid["ripples"].attrs["ntrials"]

        data = [
            fklab.segments.Segment(fid["ripples/{}".format(trial)][:])
            for trial in range(ntrials)
        ]

        return data, options


def select_tt_csc_files(tetrode_groups, one_channel_per_tetrode=True):
    """Select tetrodes and convert name to file name.

    Parameters
    ----------
    tetrode_groups : [str, [str,], ...]
    one_channel_per_tetrode : bool

    Returns
    -------
    filenames : [str,]

    """

    tetrode_names = []
    for x in tetrode_groups:
        if isinstance(x, (tuple, list)):
            for y in x:
                if not y in tetrode_names:
                    tetrode_names.append(y)
        else:
            if not x in tetrode_names:
                tetrode_names.append(x)

    tetrodes = defaultdict(list)

    # create dict with channel numbers for each tetrode
    for (tt, ch) in [x.split("_") for x in list(tetrode_names)]:
        tetrodes[tt].append(ch)

    if one_channel_per_tetrode:
        # construct file names from first channel for each tetrode
        filenames = ["CSC_{}_{}.ncs".format(tt, ch[0]) for tt, ch in tetrodes.items()]
    else:
        filenames = []
        for tt, ch in tetrodes.items():
            filenames.extend(["CSC_{}_{}.ncs".format(tt, k) for k in ch])

    return filenames
