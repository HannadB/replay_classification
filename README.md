# Replay classification with a correlated random walk

Code and data for:

> den Bakker, H. & Kloosterman, F. *Multi-arm maze incorporation in replay sequence classifications.* (in preparation)

The repository contains the 500 decoded sharp-wave ripples analysed in the paper,
their classifications by four methods (correlated random walk, linear fit, isotonic
regression, manual scoring), the prefrontal LFP around each ripple, and the code to
reproduce every data figure and every number in the Results.

## Data

| What | Where |
|---|---|
| 500 randomly selected decoded ripples; contains the posterior probabilities over 120 maze bins and N time bins, and the LFP recorded simultaneously in the prefrontal cortex | `data/decoded_ripples.h5` in this repository |
| Results of the manual scoring (done by the first author of the paper)  | `data/results/manual.h5` in this repository |
| Results of the linear classification  | `data/results/linear.h5` in this repository |
| Results of the isotonic fit classification  | `data/results/isotonic.h5` in this repository |
| Results of the correlated random walk classification  | `data/results/crw.h5` in this repository |

## Installation

Clone the repositoy, open a terminal (Linux/macOS) or an Anaconda Prompt (Windows), go to the repository folder and run:

```
cd path/to/your/replay_classification
conda env create -f environment.yml
conda activate replay
spyder
```

In Spyder, set the working directory to the repository folder (`Tools > Preferences > Current working directory`) or create a project (`Projects > New project`). 

### Which file makes which figure

| Figure | Panels | Output files |
|---|---|---|
