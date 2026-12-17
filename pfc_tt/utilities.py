import pathlib

import fklab.behavior.task_analysis
import fklab.geometry
import fklab.utilities.general
import fklab.utilities.yaml as yaml
import numpy as np

__all__ = [
    "get_session_folder",
    "get_animal_parameters",
    "construct_plus_maze",
    "extend_trial_times",
    "shuffle_arms",
]


def get_session_folder(folder, animal, date):

    folder = pathlib.Path(folder)
    folder = folder.joinpath("Alldata" + animal)

    subfolders = [f for f in folder.iterdir() if f.is_dir()]

    session_folder = [f for f in subfolders if "_" + date in f.stem]

    if len(session_folder) == 0:
        session_folder = [f for f in subfolders if date in f.stem]

    if len(session_folder) == 0:
        raise ValueError(
            "Could not find folder for animal {} and date {}.".format(animal, date)
        )
    elif len(session_folder) > 1:
        raise ValueError(
            "Found multiple folders for animal {} and date {}.".format(animal, date)
        )

    return session_folder[0]


def get_animal_parameters(animal, folder="."):

    filepath = pathlib.Path(folder).joinpath("config.yaml")

    with open(filepath, "r") as file:
        config = yaml.load(file, Loader=yaml.FullLoader)

    return config[animal]


def construct_plus_maze(center, platforms, armlength=60.0):
    """Construct a plus-maze from center and platform coordinates.

    Parameters
    ----------
    center : array-like with shape (2,)
        Coordinates of the plus-maze center.
    platforms : array-like with shape (4,2)
        Coordinates of the four platform centers. The coordinates should be ordered
        such that the first and third platforms are start-arms and the second and
        fourth platforms are target arms (if relevant for the application).
    armlength : float
        Length of the arms in cm. This will scale the linearized position along the maze
        even if the original coordinates are in pixels.

    Returns
    -------
    graph object

    """

    center = np.asarray(center)
    platforms = np.asarray(platforms)

    if center.shape != (2,) or platforms.shape != (4, 2):
        raise ValueError("Incorrect shapes for center and platform coordinates.")

    nodes_xy = np.vstack((center, platforms))

    graph_maze = fklab.geometry.shapes.graph(
        [
            fklab.geometry.shapes.polyline(
                [platforms[0], center], forced_length=armlength
            ),
            fklab.geometry.shapes.polyline(
                [center, platforms[1]], forced_length=armlength
            ),
            fklab.geometry.shapes.polyline(
                [platforms[2], center], forced_length=armlength
            ),
            fklab.geometry.shapes.polyline(
                [center, platforms[3]], forced_length=armlength
            ),
        ],
        nodes=nodes_xy,
    )

    return graph_maze


def extend_trial_times(
    trial_times, reward_platforms, behavior_time, xypos, extension_time=10.0
):
    """Add time to the end of trials when subject is still on platform.

    Parameters
    ----------
    trial_times : (n,2) array
    reward_platforms : dict of shapes
        Dictionary with the shapes of reward platforms
    behavior_time : 1d array
    xypos : (n,2) array
    extension_time : float

    Returns
    -------
    (n,2) array

    """

    extended_trial_times = fklab.segments.Segment(trial_times)

    _, visits, _ = fklab.behavior.task_analysis.detect_visit_sequence(
        behavior_time, xypos, reward_platforms
    )

    for trial, (starttime, endtime) in enumerate(trial_times):
        extension = [endtime, endtime + extension_time]
        extension = fklab.segments.segment_intersection(extension, visits)

        if len(extension) > 0:
            extended_trial_times[trial] = [starttime, extension[-1, -1]]

    return extended_trial_times


def shuffle_arms(posteriors, arm_shuffle="arm type", flip=False):
    """Randomly perturb posterior distributions on plus-maze.

    Parameters
    ----------
    posteriors : 2d array
        Array of posteriors with first dimension time and second dimension
        location on the plus-maze. It is assumes that the sample grid for
        decoding has the same number of points for all 4 arms of the plus maze.
        It is further assumed that the sample points are ordered according to:
        platformA...center...platformB|platformC...center...platformD, where
        platforms A and C are start platforms, and platforms B and D are
        target platforms.
    arm_shuffle : str
        Type os shuffle to perform on the arms. 'none': arms are not
        randomized. 'all arms': randomize arms irrespective of start/target
        arm type. 'arm type': swap start arms and target arms, but do not
        change the arm type.
    flip : bool
        Randomly reverse the order of locations on an arm.

    Returns
    -------
    posteriors : 2d array
        Shuffled posteriors.

    """

    nt, n = posteriors.shape

    # shuffle the arms using a reshaping trick

    # for 'arm type', the array is reshaped to (ntime, 2, 2, nx)
    # where nx is the number of sample points per arm
    # the third dimension represents the arm type (start vs target arm)
    # the second dimension represents the different arms of a given type

    # a shuffle randomization is perform along the second dimension
    # keeping all sample points on the arms together
    # and independently for the time and arm type dimensions

    # for 'all arms', a similar procedure is followed but the array
    # is reshaped to (ntime, 4, nx).

    if arm_shuffle == "arm type":
        s = (2, 2)
    elif arm_shuffle == "all arms":
        s = (4,)
    elif arm_shuffle != "none":
        raise ValueError(
            "Unknown arm_shuffle argument. Valid values are 'none', 'arm type' and 'all arms'"
        )

    if arm_shuffle != "none":
        posteriors = fklab.utilities.general.randomize(
            np.reshape(posteriors, (nt, *s, n // 4)), axis=1, group=len(s) + 1
        )[0].reshape(nt, n)

    if flip:
        # precompute which arms in which time bins to flip
        p = np.random.binomial(1, 0.5, size=(nt, n // 4))

        # loop through all time bins and all arms
        for t in range(nt):
            for a in range(4):
                if p[t, a]:
                    # reverse the positions
                    sl = slice(a * (n // 4), (a + 1) * n // 4)
                    posteriors[t, sl] = np.flip(posteriors[t, sl])

    return posteriors
