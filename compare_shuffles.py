#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Jan  9 21:09:06 2023

@author: hanna
"""

#import libraries

#general imports
import matplotlib.pyplot as plt
from matplotlib_venn import venn2
import pickle
import numpy as np
import functools

#from fklab resources
import fklab.geometry.shapes # to recognize YAML representations of shapes
import fklab.segments # import utilities to wpork with time segments
import fklab.replay

import pfc_tt
import utilities

#%% settings
save_folder = 'data/replay_classification/' #folder containing the decoded events

pvalmeth = 'both' #method to combine p-values
alpha = 0.05 #alpha for determining statistical significance
Ndecodedripples = 500 #the amount of decoded ripples to analyze

settings = utilities.get_decodingsettings('HC') #load the settings used for decoding
traject_options = settings['traject_options'] #parameters for the correlated random walk

#parameters for mPFC LFP modulation
pfc_settings= { 
    'timewindow': [-0.5,0.5], #timewindow that was extracted (in seconds from ripple onset)
    'peakw': [0,0.2], #timewindow on which to select the mpfc modulation (in seconds from ripple onset)
    'fs': 32000, #recorded sampling rate
    'new_fs': 2000} #sampling rate after downsampling 
xtemp = np.linspace(pfc_settings['timewindow'][0],pfc_settings['timewindow'][1],num=int((pfc_settings['timewindow'][1]-pfc_settings['timewindow'][0])*pfc_settings['new_fs']))
zerobins = np.intersect1d(np.flatnonzero(xtemp>=pfc_settings['peakw'][0]),np.flatnonzero(xtemp<pfc_settings['peakw'][1]))
pfc_settings['time'] = xtemp
pfc_settings['zerobins'] = zerobins

#%% Compare different shuffling procedures (arms & flip and pseudo)

plotexamples= False
getaverages = True
plotpfc = True

# load posteriors
scoring1=np.empty(Ndecodedripples) #pseudo shuffle
scoring2=np.empty(Ndecodedripples) #arms and flip shuffle
for N in range(Ndecodedripples):
    with open(save_folder+"decodedripple"+str(N)+".pkl", "rb") as file:
        decodedripple = pickle.load(file)
        scoring1[N] = True if decodedripple["pvalue_pseudo"]<alpha else False
        scoring2[N] = True if decodedripple["pvalue_armsflip"]<alpha else False

colors = ['steelblue','darkkhaki'] #,'paleturquoise','white']
methods = ['time','spatial'] #,'overlap','none']
replaytypes= ['scoring1','scoring2'] #,'overlap','none']
plotalpha = [1,1] #,1,1]

plt.figure(dpi=400)
plt.title('Overlap pseudo and arms and flip shuffles')
venn2([set(np.flatnonzero(scoring1)), set(np.flatnonzero(scoring2))],set_colors=(colors[0],colors[1]), 
  set_labels = ("",""),alpha=0.75)
plt.show()

if plotexamples:

    exampletitles = ['Both shuffles agree',
                      'time: no, spatial: yes',
                      'time: yes, spatial: no']
    agreements = [[True,True],
                  [False,True],
                  [True,False]]
    
    for PLOT in range(len(exampletitles)):
        
        findexamples = np.intersect1d( np.flatnonzero(scoring1==agreements[PLOT][0]),
                                      np.flatnonzero(scoring2==agreements[PLOT][1]))
        Nexamples = 10 if len(findexamples)>10 else len(findexamples)
        
        for N in range(Nexamples):
            
            with open(save_folder+"decodedripple"+str(findexamples[N])+".pkl", "rb") as file:
                replay_segments= pickle.load(file)
                replay = replay_segments['posteriors']
                timebins = replay_segments['time_segments']

            time_vector = timebins.center - timebins.start[0] #np.arange(0,replay.shape[0]+1) * settings['decode_bin_replay']
            timeextent = replay.shape[0] * settings['decode_bin_replay']
            
            plt.figure(dpi=400)
            plt.title(exampletitles[PLOT])
            plt.imshow(replay.T,cmap='Greys',aspect='auto',origin='lower',
                       extent = [0,timeextent,0,replay.shape[1]],
                       vmin=0,vmax=0.8)
            # plt.xticks(timebins.start - timebins.start[0])
            # plt.yticks([0,12,24,36,48],[0,60,120,180,240])
            
            plt.xticks(timebins.start - timebins.start[0],[" "]*len(timebins))
            plt.yticks([0,12,24,36,48],[" "]*5)
            # plt.colorbar()
            plt.show()

if getaverages:
    #print the MAP averages for each of the events + the overlapping ones
    
    exampletitles = ['Both shuffles agree',
                     'time: no, spatial: yes',
                     'time: yes, spatial: no']
    agreements = [[True,True],
                  [False,True],
                  [True,False]]
    for PLOT in range(len(exampletitles)):
        MAPs=[]
        
        findexamples = np.intersect1d( np.flatnonzero(scoring1==agreements[PLOT][0]),
                                      np.flatnonzero(scoring2==agreements[PLOT][1]))
        
        for N in range(len(findexamples)):
            
            with open(save_folder+"decodedripple"+str(findexamples[N])+".pkl", "rb") as file:
                replay_segments= pickle.load(file)
                replay = replay_segments['posteriors']
            
            MAPs.append( np.mean(np.max(replay,axis=1)) )
        
        tempmean = str(round( np.mean(MAPs),3) )
        tempsem = str(round( np.std( MAPs )/np.sqrt(len(MAPs) ),3) )
        print(exampletitles[PLOT]+'; M='+tempmean+', SEM='+tempsem)
print('')
       
""" plotting the mpfc modulation """
if plotpfc: 
    
    allpfc = []
    for N in range(Ndecodedripples):
        with open(save_folder+"decodedripple"+str(N)+".pkl", "rb") as file:
             allpfc.append( pickle.load(file)["pfc_amp"] )
    
    #plot the pfc modulation
    fig,ax = utilities.plot_pfc(allpfc,scoring1,scoring2,replaytypes,methods,colors,plotalpha,pfc_settings)
    plt.show()
    
    #plot the comparison with the shuffled population
    fig,ax = utilities.plot_pfc_stats(allpfc,scoring1,scoring2,replaytypes,methods,colors,plotalpha,pfc_settings)
    plt.ylim(-0.2,0.4)

#%% compare pvalue combinations using the pfc peak

pvalmeths = ['both','either','fisher','pearson']

for pvalmeth in pvalmeths:
    
    colors = ['paleturquoise','white']
    methods = [pvalmeth,'none']
    replaytypes= ['scoring1','none']
    plotalpha = [1,1]
    
    scoring1 = []
    
    for N in range(Ndecodedripples):
        with open(save_folder+"decodedripple"+str(N)+".pkl", "rb") as file:
            replay_segments= pickle.load(file)
            pvalue_armsflip = replay_segments["pvalue_armsflip"]
            pvalue_pseudo = replay_segments["pvalue_pseudo"]
        
        #combine pvalues
        significant = utilities.combine_pvalues( [pvalue_armsflip,pvalue_pseudo], pvalmeth=pvalmeth,alpha=alpha)
        
        scoring1.append( significant )
    
    scoring2 = [False]*Ndecodedripples
    #plot the comparison with the shuffled population
    fig,ax = utilities.plot_pfc_stats(allpfc,scoring1,scoring2,replaytypes,methods,colors,plotalpha,pfc_settings)
    plt.ylim(-0.2,0.4)
    plt.show()

#%% plot a graphic representation of the two shuffles

plottypes = ['original','arms and flip','pseudo']
Nbins = 8

fcn_armsflip = functools.partial(pfc_tt.utilities.shuffle_arms, arm_shuffle='all arms', flip=True) #arms and flip function

replay=[]
empty_posterior=np.empty((48,Nbins))
fillwith = [0,24,48]
for N in fillwith:
    empty_posterior[:] = N
    replay.append( empty_posterior.copy() )
population = np.concatenate(replay, axis=0) # concatenate all posteriors
fcn_pseudo = functools.partial(fklab.replay.rand_pseudo, population) 

for plottype in plottypes:
    
    colorfig = np.vstack( [np.arange(0,48)] * Nbins  )
    if plottype=='arms and flip':
        colorfig = fcn_armsflip(colorfig)
    elif plottype=='pseudo':
        colorfig = fcn_pseudo(colorfig.shape[0])
        
        #plot the pseudo shuffle
        replay.append( colorfig )
        fix,ax = plt.subplots(1,len(replay),dpi=400,figsize=(10,5))
        for N in range(len(replay)):
            ax[N].set_title('example population '+str(N))
            ax[N].imshow(replay[N].T, extent=[0,Nbins*settings['decode_bin_replay'],0,240],
                       aspect='auto',origin='lower',cmap='winter',vmin=0,vmax=48)
            
            vlines = np.arange(0,Nbins) *settings['decode_bin_replay']
            for v in vlines:
                ax[N].axvline(v,color='white')
            hlines = [0,60,120,180,240]
            for h in hlines:
                ax[N].axhline(h,color='white')            
            ax[N].axis('off')
        plt.show()
    
    #plot the arms and flip and original 
    plt.figure(dpi=400,figsize=(2.5,5))
    plt.title(plottype)
    plt.imshow(colorfig.T, extent=[0,Nbins*settings['decode_bin_replay'],0,240],
               aspect='auto',origin='lower',cmap='winter')
    
    vlines = np.arange(0,Nbins) *settings['decode_bin_replay']
    for v in vlines:
        plt.axvline(v,color='white')
    hlines = [0,60,120,180,240]
    for h in hlines:
        plt.axhline(h,color='white')            
    plt.axis('off')
    plt.show()
    
    if plottype=='arms and flip' or plottype=='original':
        utilities.plot_ratemap(colorfig[0],cmap='winter',alpha=1)

#%% plot p-value combinations

methods = ['both','either','pearson','fisher']
for method in methods:

    test1 = np.linspace(0,1,num=100)
    test2 = np.linspace(0,1,num=100)
    colorfig = np.zeros(( len(test1),len(test2) ))
    for R,row in enumerate(test1):
        for C,col in enumerate(test2):
            
            pval =  utilities.combine_pvalues([row,col], pvalmeth=method)[0]
            colorfig[R,C]= pval
    
    plt.figure(dpi=400,figsize=(5,4))
    plt.title(method)
    plt.imshow(colorfig, extent=[test1[0],test1[-1],test2[0],test2[-1]],
               aspect='auto',origin='lower',cmap='viridis',vmin=0,vmax=0.1,alpha=0.7)
    plt.colorbar(label='combined p-value',ticks=[0.01,0.05,0.1,0.5])
    plt.axvline(0.05,color='white')
    plt.axhline(0.05,color='white')
    plt.show()

