#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Jan  9 20:41:47 2023

@author: hanna
"""

#import libraries

#general imports
import numpy as np
#import scipy.stats as scistats
from pathlib import Path
import functools

#from fklab resources
import fklab.utilities.yaml as yaml #import tools to parse YAML
import fklab.geometry.shapes # to recognize YAML representations of shapes
import fklab.segments # import utilities to work with time segments
import fklab.replay

import pfc_tt
import utilities

#%% settings

pvalmeth = 'both' #method to combine p-values
alpha = 0.05 #alpha for determining statistical significance
Ndecodedripples = 500 #the number of decoded ripples to analyze

settings = utilities.get_decodingsettings('HC') #load the settings used for decoding
traject_options = settings['traject_options'] #parameters for the correlated random walk

#%% load the PF classifications from the previously saved fitting results

# load pvalues and line fits
crw_linefits=[]
crw_score = []

for N in range(Ndecodedripples):
    replay_segments = utilities.load_decoded_ripple(N)
    modeled_posterior = replay_segments["modeled_posterior"]
    pvalue_armsflip = replay_segments["pvalue_armsflip"]
    pvalue_pseudo = replay_segments["pvalue_pseudo"]
    
    #combine pvalues
    significant = utilities.combine_pvalues( [pvalue_armsflip,pvalue_pseudo], pvalmeth=pvalmeth,alpha=alpha)[1]
    
    crw_score.append( significant )
    crw_linefits.append( np.argmax(modeled_posterior,axis=1) )

utilities.save_results("crw_scoring", crw_score)
utilities.save_results("crw_linefits", crw_linefits)


#%% Or, For each dedoded ripple, save the replay classification according to the crw approach

""" Time consuming! """

save_folder = "data/results/" 

# load posteriors
replay=[]
timebins=[]
for N in range(Ndecodedripples):
    replay_segments = utilities.load_decoded_ripple(N)
    replay.append( replay_segments['posteriors'] )
    timebins.append( replay_segments['time_segments'] )
        
#% load maze constructed during decoding
mazeloc = "configs/maze.yaml"
with open(mazeloc, "r") as file: 
    graph_maze = yaml.unsafe_load(file)

maze_data, maze_converter = fklab.decode_tools.prepare_maze_for_encoding(graph_maze,dx=settings['grid_resolution'],oversampling=settings['grid_resolution'] / settings['fine_grid_resolution'])
pos_space, pos_grid = fklab.decode_tools.space_and_grid_from_maze(maze_data, bandwidth=settings['pos_bw'], direction=False)

trajectory_fit, extra = pfc_tt.replay.setup_trajectory_fit(
    graph_maze, likelihood_grid = pos_grid.points().ravel(),
    return_full=True, **traject_options)

fit_result, options = pfc_tt.replay.compute_trajectory_fit(
    data=replay, fitter=trajectory_fit.fit,
    bandwidth=traject_options['posterior_bandwidth'],
    metrics = traject_options['metrics'],
    folder=Path(save_folder), #label="step{}".format(traject_options['stepsize']),
    recompute=True, parallel=True, save=True)

# concatenate all posteriors
population = np.concatenate(replay, axis=0)
# determine the unique number of time bins across all candidate events
unique_nbins = np.unique([k.shape[0] for k in replay])

#do two different shuffles
fcn_pseudo = functools.partial(fklab.replay.rand_pseudo, population) #pseudo shuffle function
fcn_armsflip = functools.partial(pfc_tt.utilities.shuffle_arms, arm_shuffle='all arms', flip=True) #arms and flip function

pseudo_result, options = pfc_tt.replay.compute_trajectory_fit(
    data=unique_nbins, fitter=trajectory_fit.fit,
    bandwidth=traject_options['posterior_bandwidth'],
    metrics = traject_options['metrics'],
    folder=Path(save_folder), label='pseudo_shuffle',
    shuffle_fcn=fcn_pseudo, keys=unique_nbins,
    nshuffles=traject_options['nshuffles'],
    recompute=True, parallel=True, save=True)

#initialize a dictionary for the shuffle results
shuffle_result = {}         

#for the pseudo shuffle, get the shuffled results corresponding to the size of each replay event   
shuffle_result['pseudo'] = [pseudo_result[k.shape[0]] for k in replay]
    
#for the arms and flip shuffle,use the convenience function to shuffle each replay event
shuffle_result['arms and flip'], options = pfc_tt.replay.compute_trajectory_fit(
    data=replay, fitter=trajectory_fit.fit,
    bandwidth=traject_options['posterior_bandwidth'],
    metrics = traject_options['metrics'],
    folder=Path(save_folder), label='arms and flip',
    shuffle_fcn=fcn_armsflip,
    nshuffles=traject_options['nshuffles'],
    recompute=True, parallel=True, save=True)

#combine the results of the shuffles using pearson's method of combined probabilities and an alpha of 0.05
shuffle_stats = pfc_tt.replay.compute_shuffle_statistics(
    fit_result, shuffle_result, metrics=traject_options['metrics'],
    pval_combine_method=pvalmeth, alpha=alpha)

#save the PF classifications
m = 'hellinger'
s = 'pseudo x arms and flip'

crw_score = shuffle_stats['significant'][s][m]
crw_linefits = [ fit_result[R].peaks for R in range(len(replay)) ]

utilities.save_results("crw_scoring", crw_score)
utilities.save_results("crw_linefits", crw_linefits)
