#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Jan  9 20:41:47 2023

@author: hanna
"""
#import libraries

#general imports
import numpy as np
import functools
import pickle
#import scipy.stats as scistats
import matplotlib.pyplot as plt

#from fklab resources
import fklab.geometry.shapes # to recognize YAML representations of shapes
import fklab.segments # import utilities to wpork with time segments
import fklab.replay

import pfc_tt
import utilities


#%% settings
save_folder = 'data/replay_classification/' #folder containing the decoded events

pvalmeth = 'both' #'pearson' #method to combine p-values
alpha = 0.05 #alpha for determining statistical significance
Ndecodedripples = 500 #the amount of decoded ripples to analyze

settings = utilities.get_decodingsettings('HC') #load the settings used for decoding
traject_options = settings['traject_options'] #parameters for the correlated random walk

#%% Save the replay classification according to the isotonic or linear fit approaches

""" Time consuming! """

method ='isotonic'# 'linear' or 'isotonic'

vars()[method+'_score']=[]
vars()[method+'_linefits']=[]

grid_vector = np.arange(0,settings['armlength']*settings['narms'],settings['grid_resolution'])
#differentiate the four different arm positions
posterior_segmentation = [ [np.flatnonzero(np.hstack(grid_vector)<60)], #arm 1
                           [np.intersect1d(np.flatnonzero(np.hstack(grid_vector)>=60),np.flatnonzero(np.hstack(grid_vector)<120) ) ], #arm 2 
                           [np.intersect1d(np.flatnonzero(np.hstack(grid_vector)>=120),np.flatnonzero(np.hstack(grid_vector)<180) ) ], #arm3
                           [np.flatnonzero(np.hstack(grid_vector)>=180)] ]  #arm 4   
#we differentiate 4 different possible trajectories (going straight or back excluded)
grid_vector_lims = [ np.hstack(( posterior_segmentation[0],posterior_segmentation[1]))[0,:], #arm1-arm2
                     np.hstack(( posterior_segmentation[0],posterior_segmentation[3]))[0,:], #arm1-arm4
                     np.hstack(( posterior_segmentation[2],posterior_segmentation[1]))[0,:], #arm3-arm2
                     np.hstack(( posterior_segmentation[2],posterior_segmentation[3]))[0,:] ] #arm3-arm4

posbins = np.arange(0,240,settings['grid_resolution'])
Nshuffle = traject_options['nshuffles']

# load all posteriors
replay=[]
timebins=[]
for N in range(Ndecodedripples):
    with open(save_folder+"decodedripple"+str(N)+".pkl", "rb") as file:
        replay_segments= pickle.load(file)
        replay.append( replay_segments['posteriors'] )
        timebins.append( replay_segments['time_segments'] )

#define shuffle functions
population = np.concatenate(replay, axis=0) # concatenate all posteriors
fcn_pseudo = functools.partial(fklab.replay.rand_pseudo, population) #pseudo shuffle function
fcn_armsflip = functools.partial(pfc_tt.utilities.shuffle_arms, arm_shuffle='all arms', flip=True) #arms and flip function

for N in range(Ndecodedripples):
    
    posterior = replay[N]
    time_vector = timebins[N].center
    #get the isotonic fit score
    if method == 'isotonic':
        TRAJEC,score,weight,plottedline = utilities.isotonic_line_fitting(posterior,time_vector,grid_vector_lims)
    elif method == 'linear':
        TRAJEC,score,weight,plottedline = utilities.radon_line_fitting(posterior,time_vector,grid_vector_lims)
    score = score*weight     
    
    plottedline = utilities.convert_plottedline( plottedline,TRAJEC )
    #compare this score with shuffled data
    shuffletypes=['time','space'] 
    for shuff in shuffletypes:
        random_scores = np.zeros(Nshuffle) 
        
        for k in range(Nshuffle):
            if shuff=='space':
                random_data = fcn_armsflip(posterior)
            elif shuff=='time':
                random_data = fcn_pseudo(posterior.shape[0])
                
            if method == 'isotonic':
                _,r2,wght,_ = utilities.isotonic_line_fitting(random_data,time_vector,grid_vector_lims)
            elif method == 'linear':
                _,r2,wght,_ = utilities.radon_line_fitting(random_data,time_vector,grid_vector_lims)
                
            random_scores[k] = r2*wght
            
        # compute Monte-Carlo p-value
        vars()['pval_'+shuff] = ( np.sum(random_scores>=score) + 1. ) / (Nshuffle+1)

    pvalues = [vars()['pval_time'],vars()['pval_space']]
    significant = utilities.combine_pvalues( pvalues, pvalmeth=pvalmeth,alpha=alpha)[1]
    
    vars()[method+'_score'].append( significant )
    vars()[method+'_linefits'].append( plottedline )  
    
    #save these pvalues in the decoded ripples files
    with open(save_folder+"decodedripple"+str(N)+".pkl", "rb") as file:
        replay_segments= pickle.load(file)
    #add the p-values    
    replay_segments[method+'_pvalue_pseudo']=vars()['pval_time']
    replay_segments[method+'_pvalue_armsflip']=vars()['pval_space']
    #save
    with open(save_folder+"decodedripple"+str(N)+".pkl", "wb") as file:
        pickle.dump(replay_segments, file)
        
    print('Ripple '+str(N)+' done')
    
#save the scoring and the linefits
with open(save_folder+method+"_scoring.pkl", "wb") as file:
    pickle.dump(vars()[method+'_score'], file)
    
with open(save_folder+method+"_linefits.pkl", "wb") as file:
    pickle.dump(vars()[method+'_linefits'], file)
    
#%% plot some shuffle histogram examples

fig,ax = plt.subplots(1,2,figsize=(5,5),dpi=400,sharex=True,sharey=True)

for N,shuff in enumerate(shuffletypes):
    
    random_scores = np.zeros(Nshuffle) 
    
    for k in range(Nshuffle):
        if shuff=='space':
            random_data = fcn_armsflip(posterior)
        elif shuff=='time':
            random_data = fcn_pseudo(posterior.shape[0])
            
        if method == 'isotonic':
            _,r2,wght,_ = utilities.isotonic_line_fitting(random_data,time_vector,grid_vector_lims)
        elif method == 'linear':
            _,r2,wght,_ = utilities.radon_line_fitting(random_data,time_vector,grid_vector_lims)
            
        random_scores[k] = r2*wght
        
    score = 0.013 #pick an example score to show
    pval = ( np.sum(random_scores<=score) + 1. ) / (Nshuffle+1)
    
    ax[N].set_title(shuff+' shuffle, p='+str(np.round(pval,3)))
    ax[N].hist(random_scores,bins=20, range=[0,0.2], color='grey',edgecolor='k',orientation='horizontal')
    ax[N].axhline(score,color='red')
    ax[N].set_yticks(np.arange(0,0.25,0.05))
plt.show()