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
import numpy as np
#import functools

#from fklab resources
#import fklab.geometry.shapes # to recognize YAML representations of shapes
#import fklab.segments # import utilities to wpork with time segments
#import fklab.replay

#import pfc_tt
import utilities

#%% settings

pvalmeth = 'both' #method to combine p-values
alpha = 0.05 #alpha for determining statistical significance
Ndecodedripples = 500 #the amount of decoded ripples to analyze

savefigs = True
figurefolder = "figures/"

#plot all figures with larger axis labels
import matplotlib as mpl
mpl.rcParams['axes.labelsize'] = 15
mpl.rcParams['xtick.labelsize'] = 15
mpl.rcParams['ytick.labelsize'] = 15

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
    decodedripple = utilities.load_decoded_ripple(N)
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
if savefigs:
    plt.savefig(figurefolder+'Fig_4b.svg')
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
            
            replay_segments = utilities.load_decoded_ripple(findexamples[N])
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
            
            replay_segments = utilities.load_decoded_ripple(findexamples[N])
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
        allpfc.append( utilities.load_decoded_ripple(N)["pfc_amp"] )
    
    #plot the pfc modulation
    fig,ax = utilities.plot_pfc(allpfc,scoring1,scoring2,replaytypes,methods,colors,plotalpha,pfc_settings)
    plt.ylim(-0.5,0.8)
    if savefigs:
        plt.savefig(figurefolder+'Fig_5a_left.svg')
    plt.show()
    
    #plot the comparison with the shuffled population
    fig,ax = utilities.plot_pfc_stats(allpfc,scoring1,scoring2,replaytypes,methods,colors,plotalpha,pfc_settings)
    if savefigs:
        plt.savefig(figurefolder+'Fig_5a_right.svg')
    plt.ylim(-0.2,0.4)

#%% compare pvalue combinations using the pfc peak

pvalmeths = ['either','fisher','pearson','both']

for pvalmeth in pvalmeths:
    
    colors = ['paleturquoise','white']
    methods = [pvalmeth,'none']
    replaytypes= ['scoring1','none']
    plotalpha = [1,1]
    
    scoring1 = []
    
    for N in range(Ndecodedripples):
        replay_segments = utilities.load_decoded_ripple(N)
        pvalue_armsflip = replay_segments["pvalue_armsflip"]
        pvalue_pseudo = replay_segments["pvalue_pseudo"]
        
        #combine pvalues
        _,significant = utilities.combine_pvalues( [pvalue_armsflip,pvalue_pseudo], pvalmeth=pvalmeth,alpha=alpha)
        
        scoring1.append( significant )
    
    scoring2 = [False]*Ndecodedripples
    #plot the comparison with the shuffled population
    fig,ax = utilities.plot_pfc_stats(allpfc,scoring1,scoring2,replaytypes,methods,colors,plotalpha,pfc_settings)
    plt.ylim(-0.2,0.4)
    if savefigs:
        plt.savefig(figurefolder+'Fig_5b_'+pvalmeth+'.svg')
    plt.show()