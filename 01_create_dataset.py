

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Jan 27 13:32:04 2022

@author: hanna
"""

# import libraries:
import numpy as np
import pickle
import random
import pandas as pd
from glob import glob

import utilities
import fklab.segments # import utilities to wpork with time segments
import pfc_tt

import warnings
warnings.filterwarnings("ignore")

#%% set parameters

animals = ['Marnix','Bart','Roberto','Pete']
# # example sessions for each animal with good decoding:
exampleses = [['4jul','10jul','11jul','15jul','17jul','18jul','19jul','22jul','23jul'], #Marnix
              ['25jul2'], #Bart
              ['2019-11-25_14-49-55','2019-12-03_14-26-11'], #Roberto
              ['11apr2'] ] #Pete

indextype='awake' #can also be ITI or sleep
Maxripples = 50 #Max number of ripples to extract for each session
Ndecodedripples = 500

save_folder = 'data/'

region='HC'
settings = utilities.get_decodingsettings(region)
#parameters for correlated random walk trajectories
traject_options = settings['traject_options']
decode_bin_replay = settings['decode_bin_replay']
Nshuffle = settings['traject_options']['nshuffles']

#%% Loop through all sessions and save 500 decoded ripples

N=0

for A,animal in enumerate(animals):
    
    params = utilities.get_parameters(animal)
    
    for date in exampleses[A]: #awake, ITI and post-task sleep    
            
        #load the ripples
        ripple_folder = params['topfolder'] +"analysis/"+animal+"/"+date+"/"+indextype
        all_ripple_segments, options = pfc_tt.ripples.load_ripples_from_hdf5(ripple_folder+"/ripples_contrast.hdf5")
        
        #load the pfc ripple modulation
        with open(ripple_folder+"ripplemodulation.pkl", "rb") as file:
            all_pfc_amp = pickle.load(file)["pfc_amp"]
            
        #load the decoded posteriors
        with open(ripple_folder+"posteriors.pkl", "rb") as file:
            all_posteriors = pickle.load(file)["full_posteriors"]
            
        #load the trials
        trialtimes = pd.read_csv( glob(params['topfolder'] +"analysis/"+animal+"/"+date+"/trialtimes*.csv")[0] )
        learningcurve = np.hstack([ LC[0:-1] for LC in trialtimes['Learningcurve'].values ])
        trialindex = np.hstack(( np.flatnonzero(learningcurve=='Early'), np.flatnonzero(learningcurve=='Middle') ))
        
        #select only ripples of >100ms
        ripple_segments=[]
        pfc_amp=[]
        posteriors=[]
        countlongripples=0
        rippleindex=[]
        for T in range(len(all_ripple_segments)): #for each trial
            longrippleindex = np.flatnonzero(all_ripple_segments[T].duration>=0.100)

            if T in trialindex: #select only trials where the animals were in the process of learning a new rule
                for R,ri in enumerate(longrippleindex):
                    ripple_segments.append( all_ripple_segments[T][ri] )
                    pfc_amp.append( all_pfc_amp[T][ri] )
                    posteriors.append( all_posteriors[T][ri] )
                    rippleindex.append( countlongripples+R )
            countlongripples+=len(longrippleindex)
            
        #% load particle filter results
        fit_result,options = pfc_tt.data.load_trajectory_fit_from_hdf5(ripple_folder, label="")
        shuffle_result={}
        shuffle_result['pseudo'],options = pfc_tt.data.load_trajectory_fit_from_hdf5(ripple_folder, label='pseudo_shuffle')
        shuffle_result['arms and flip'],options = pfc_tt.data.load_trajectory_fit_from_hdf5(ripple_folder, label='arms and flip')

        #select 50 SWRs randomly
        if len(ripple_segments)>Maxripples:
            rippleselection = random.sample(range(0, len(ripple_segments)), Maxripples)
        else:
            rippleselection = np.arange(len(ripple_segments))
            
        for RIPPLE in rippleselection: #for each ripple in this random selection
            
            #get the timebins of the decoding
            Ntimebins = posteriors[RIPPLE].shape[0]
            startbin = ripple_segments[RIPPLE].start[0]
            endbin = startbin+Ntimebins*decode_bin_replay
            time_bins = np.linspace(startbin,endbin,Ntimebins+1)
            decode_segments = fklab.segments.Segment(np.vstack((time_bins[0:-1],time_bins[1:])).T)
            
            if len(decode_segments)!=posteriors[RIPPLE].shape[0]:
                print('Not retrieving the right time bins!')
            
            #add the particle filter results
            R = rippleindex[RIPPLE]
            metric = 'hellinger'
            score = fit_result[R].metrics[metric]
            shuffled_scores_armsflip = shuffle_result['arms and flip'][R].metrics[metric]
            shuffled_scores_pseudo = shuffle_result['pseudo'][Ntimebins].metrics[metric]
            #left tailed test, because we are measuring distance not similarity
            pvalue_armsflip = ( np.sum(shuffled_scores_armsflip<=score) + 1. ) / (Nshuffle+1)
            pvalue_pseudo = ( np.sum(shuffled_scores_pseudo<=score) + 1. ) / (Nshuffle+1)
            
            #Save the posteriors
            dictionary_data = {"posteriors": posteriors[RIPPLE],
                                "time_segments": decode_segments,
                                "pfc_amp": pfc_amp[RIPPLE],
                                
                                "modeled_posterior": fit_result[R].posteriors,
                                "hellinger_score": score,
                                "pvalue_armsflip": pvalue_armsflip,
                                "pvalue_pseudo": pvalue_pseudo,
                                "metadata":{} }
            
            dictionary_data["metadata"] = { 
                                "animal": animal,
                                "date": date,
                                "ripplenr": RIPPLE,
                                "indextype": indextype,
                                "total_ripples": len(ripple_segments)}
            
            utilities.save_decoded_ripple(N, dictionary_data)
                
            N+=1
            
            if N==Ndecodedripples:
                break
            
#%% Take the 500 saved .pkl files, and save them in one .h5 file instead
import h5py

filename = save_folder+"decoded_ripples.h5"

def save_decoded_ripple(N, data, filename):
    with h5py.File(filename, "a") as f:
        if str(N) in f.require_group("decodedripples"):
            del f["decodedripples"][str(N)]
        group = f["decodedripples"].create_group(str(N))
        for key, value in data.items():
            if isinstance(value, dict):
                group.create_group(key).attrs.update(value)
            elif key == "time_segments" or np.ndim(value) > 0:
                group.create_dataset(key, data=np.asarray(value))
            else:
                group.attrs[key] = value
                
for N in range(Ndecodedripples):
    with open(save_folder+"decodedripple"+str(N)+".pkl", "rb") as file:
        utilities.save_decoded_ripple(N, pickle.load(file))
        
""" after this you can remove the 500 .pkl files to save space """

