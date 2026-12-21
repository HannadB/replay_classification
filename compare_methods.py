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
import yaml

#from fklab resources
import fklab.replay
import fklab.geometry.shapes # to recognize YAML representations of shapes
import fklab.segments # import utilities to wpork with time segments
import fklab.decode_tools

import utilities

#%% settings

pvalmeth = 'both' #method to combine p-values
alpha = 0.05 #alpha for determining statistical significance
Ndecodedripples = 500 #the number of decoded ripples to analyze (max 500)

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

# load maze constructed during decoding
mazeloc = "configs/maze.yaml"
with open(mazeloc, "r") as file: 
    graph_maze = yaml.unsafe_load(file)

maze_data, maze_converter = fklab.decode_tools.prepare_maze_for_encoding(graph_maze,dx=settings['grid_resolution'],oversampling=settings['grid_resolution'] / settings['fine_grid_resolution'])
armsegments = fklab.segments.Segment([[0,60],[60,120],[120,180],[180,240]])
            
#%% Compare different methods of classification

allmethods = ['crw','linear','isotonic','manual']
allcolors = ['grey','orange','pink','turquoise']

method1 = 'crw' #PF #pick one method to compare with
methods2 = ['linear','isotonic','manual'] #a list of other methods (can also be only one)

plotexamples=False
plotratemaps=False
plotpfc=True

scoring1 = np.hstack( utilities.load_results(method1+"_scoring") )

for M in range(len(methods2)):
    
    """ plotting overlap between the methods """
    method2=methods2[M]
    color1 = allcolors[ int(np.flatnonzero(np.hstack(allmethods)==method1)) ]
    color2 = allcolors[ int(np.flatnonzero(np.hstack(allmethods)==method2)) ]
    
    scoring2 = np.hstack( utilities.load_results(method2+"_scoring") )
    
    plt.figure(dpi=400)
    plt.title('Overlap '+method1+' vs '+method2+' scoring')
    venn2([set(np.flatnonzero(scoring1)), set(np.flatnonzero(scoring2))],set_colors=(color1,color2), 
      set_labels = ("",""), #(method1,method2),
      alpha=0.75)
    if savefigs:
        plt.savefig(figurefolder+"Fig_6_overlap_"+method2+".svg")
    plt.show()
    
    """ plotting the mpfc modulation """
    if plotpfc: 
        
        allpfc = []
        for N in range(Ndecodedripples):
            allpfc.append( utilities.load_decoded_ripple(N)["pfc_amp"] )
                         
        replaytypes= ['scoring1','scoring2','overlap','none']
        methods = [method1,method2,'overlap','none']
        colors = [color1,color2,color2,'white']
        plotalpha = [1,1,0.5,1]
        
        #plot the pfc modulation
        fig,ax = utilities.plot_pfc(allpfc,scoring1,scoring2,replaytypes,methods,colors,plotalpha,pfc_settings)
        if savefigs:
            plt.savefig(figurefolder+"Fig_8_"+method2+".svg")
        plt.show()
        
        #plot the comparison with the shuffled population
        #fig,ax = utilities.plot_pfc_stats(allpfc,scoring1,scoring2,replaytypes,methods,colors,plotalpha,pfc_settings)
        
        #plot replay vs no replay for each method and the overlap
        preplaytypes= ['scoring1','scoring2','overlap']
        pmethods = [method1,method2,'overlap']
        pcolors = [color1,color2,color2]
        pplotalpha = [1,1,0.5]
        for p in range(len(preplaytypes)):
            
            replaytypes= [preplaytypes[p],'none']
            methods = [pmethods[p],'none']
            colors = [pcolors[p],'white']
            plotalpha = [pplotalpha[p],1]
            
            fig,ax = utilities.plot_pfc_stats(allpfc,scoring1,scoring2,replaytypes,methods,colors,plotalpha,pfc_settings)
            if savefigs:
                plt.savefig(figurefolder+"Fig_8_"+method2+"stats.svg")
                
    """ plotting examples of decoded events """        
    if plotexamples:
        #open the fitted lines
        if method1!='manual':
            linefits1 = utilities.load_results(method1+"_linefits")
                
        if method2!='manual':
            linefits2 = utilities.load_results(method2+"_linefits")
                
        exampletitles = ['Both methods agree',
                          method1+': no, '+method2+': yes',
                          method1+': yes, '+method2+': no']
                         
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

                plt.xticks(timebins.start - timebins.start[0],[" "]*len(timebins))
                plt.yticks([0,12,24,36,48],[" "]*5)
                #plt.colorbar()
                #plot the line fits 
                if agreements[PLOT][0] and method1!='manual':
                    plt.plot(time_vector,linefits1[findexamples[N]],marker='o',color=color1,alpha=0.8)
                if agreements[PLOT][1] and method2!='manual':            
                    plt.plot(time_vector,linefits2[findexamples[N]],marker='o',color=color2,alpha=0.8)

                plt.show()
                
                if plotratemaps:
                    utilities.plot_ratemap(rate=np.mean(replay,axis=0),plottype='size')
                
#%% get some stats for the text:

# N of classifications that do not overlap with any other method

#number of fits with variable directions
#number of fits with variable speeds
#trajectories outside the boundaries of the 4 paths (e.g. straight trajectories or back and forth around the center)
#number of trajectories with big jumps (>=40 cm)
                    
groupvars = ['all','unique'] #'all' or 'unique' look at all classifications or look at the ones that were not classified by any other method

replay=[]
timebins=[]
for N in range(Ndecodedripples):
    replay_segments = utilities.load_decoded_ripple(N)
    replay.append( replay_segments['posteriors'] )
    timebins.append( replay_segments['time_segments'] )
        
allmethods = ['crw','linear','isotonic','manual']
characteristics = ['multiple directions','multiple speeds',
                   'trajectories outside the 4 common ones','large jumps']
largejumps=[]
        
for m in allmethods:
    
    print('========= '+m+' method =========')
    print(' ')
    for groupvar in groupvars:
        print('looking at '+groupvar+' classifications')
        
        #load the classifications
        scoring = np.hstack( utilities.load_results(m+"_scoring") )
        #load the line fits
        if m=='manual': #for the manual classifications, take the MAP estimates as the fitted line
            linefits = [ np.argmax(replay[N],axis=1) for N in range(Ndecodedripples) ]
        else:
            linefits = utilities.load_results(m+"_linefits")
                
                
        #first get the characteristics for all classifications        
        if groupvar=='all':
            findexamples = np.flatnonzero(scoring)

        #then find the classifications that did not overlap with any other method    
        if groupvar=='unique': 

            allothermethods = [allmethods[index] for index in np.flatnonzero(np.hstack(allmethods)!=m)]
            otherscoring=[]
            for om in allothermethods:
                otherscoring.append( np.hstack( utilities.load_results(om+"_scoring") ) )
            
            notfound = np.flatnonzero( np.sum(np.vstack(otherscoring),axis=0) == 0 )
            
            findexamples = np.intersect1d( np.flatnonzero(scoring), notfound )

        #initialize count variables
        counts = np.zeros(len(characteristics))
        
        for N in findexamples:

            temptrajec = linefits[N] * settings['grid_resolution'] #convert to cm
            
            closestpos = [ np.argmin(abs(maze_data['discrete_positions'] - TB)) for TB in temptrajec ]
            distances = np.hstack( [ abs(maze_data['distances'])[closestpos[I],closestpos[I+1]] for I in range(len(closestpos)-1) ] )
            findarms = np.flatnonzero( [ any(armsegments[A].contains(temptrajec, issorted=False)[0]) for A in range(len(armsegments)) ] )
            #if the differences were sometimes positive and sometimes negative, there were multiple directions
            if any( np.hstack([ np.diff(np.flatnonzero( closestpos == c )) for c in closestpos ])>1 ):
                counts[0]+=1 #variable directions
                
            if any( np.diff(np.unique(np.diff(distances)))>1 ):
                counts[1]+=1 #variable speeds
                
            if (0 in findarms and 2 in findarms) or (1 in findarms and 3 in findarms):
                counts[2]+=1 #trajectories outside of the segmentations
                
            if np.max(abs(distances))>=40:
                counts[3]+=1 #jumps of distances>=40 cm
                largejumps.append(np.max(distances))
        
        print('N='+str(len(findexamples)))
        for C in range(len(characteristics)):
            print(characteristics[C]+': N='+str(counts[C])+', perc='+str(round(counts[C]/len(findexamples)*100,2))+'%')
        print(' ')

#%% Plot examples of multi-arm maze trajectories

allmethods = ['crw','linear','isotonic','manual']
allcolors = ['grey','orange','pink','turquoise']

method1 = 'crw' #pick one method to compare with
method2 = 'linear' #,'linear' or 'isotonic'

plotexamples=True
plotratemaps=True

saveexamples = True
figurepanel = 'a' if method2=='linear' else 'b'
if method2=='linear': #pick some examples to save for the figure
    save_ts = [4,9]
elif method2=='isotonic':
    save_ts = [0,2]

scoring1 = np.hstack( utilities.load_results(method1+"_scoring") )

scoring2 = np.hstack( utilities.load_results(method2+"_scoring") )
        
color1 = allcolors[ int(np.flatnonzero(np.hstack(allmethods)==method1)) ]
color2 = allcolors[ int(np.flatnonzero(np.hstack(allmethods)==method2)) ]

#load the fitted lines
linefits1 = utilities.load_results(method1+"_linefits")
    
linefits2 = utilities.load_results(method2+"_linefits")
            
exampletitle = 'compare '+method1+' vs '+method2+', trajectory '
agreements = [True,True]
count_t = 0
    
findexamples = np.intersect1d( np.flatnonzero(scoring1==agreements[0]),
                              np.flatnonzero(scoring2==agreements[1]) )

findexamples = np.flatnonzero(scoring1)

for N in findexamples:
    
    temptrajec = linefits1[N] * settings['grid_resolution'] + 1
    findarms = np.flatnonzero( [ any(armsegments[A].contains(temptrajec, issorted=False)[0]) for A in range(len(armsegments)) ] )
    #only continue for trajectories that were outside of the regular segmentations
    if (0 in findarms and 2 in findarms) or (1 in findarms and 3 in findarms): 
        
        if np.max(linefits2[N])>48:
            print("line data outside of vector")
            continue
        
        replay_segments = utilities.load_decoded_ripple(N)
        replay = replay_segments['posteriors']
        timebins = replay_segments['time_segments']
        
        time_vector = timebins.center - timebins.start[0] #np.arange(0,replay.shape[0]+1) * settings['decode_bin_replay']
        timeextent = replay.shape[0] * settings['decode_bin_replay']
        
        plt.figure(dpi=400)
        plt.title(exampletitle+str(count_t))
        plt.imshow(replay.T,cmap='Greys',aspect='auto',origin='lower',
                   extent = [0,timeextent,0,replay.shape[1]],
                   vmin=0,vmax=0.8)
        plt.xticks(timebins.start - timebins.start[0],['']*len(timebins.start))
        plt.yticks([0,12,24,36,48],['','','','',''])
        #plt.colorbar()
        #plot the line fits 
        if agreements[0]:
            plt.plot(time_vector,linefits1[N],marker='o',color=color1,alpha=0.8)
        if agreements[1]:            
            plt.plot(time_vector,linefits2[N],marker='o',color=color2,alpha=0.8)
        if saveexamples and count_t in save_ts:
            plt.savefig(figurefolder+'Fig_7'+figurepanel+'_trajectory_'+str(count_t)+'.svg')
        plt.show()

        rate1 = np.zeros(48)
        for POS in linefits1[N]:
            rate1[POS]+=1
        utilities.plot_ratemap(rate=rate1,plottype='size',scale_factor=100,color=color1)
        plt.xticks([])
        plt.yticks([])
        plt.title(exampletitle+str(count_t))
        if saveexamples and count_t in save_ts:
            plt.savefig(figurefolder+'Fig_7'+figurepanel+'_ratemap_'+method1+'_'+str(count_t)+'.svg')
        plt.show()
            
        rate2 = np.zeros(48)
        for POS in linefits2[N]:
            rate2[round(POS)]+=1
        utilities.plot_ratemap(rate=rate2,plottype='size',scale_factor=100,color=color2)
        plt.xticks([])
        plt.yticks([])
        plt.title(exampletitle+str(count_t))
        if saveexamples and count_t in save_ts:
            plt.savefig(figurefolder+'Fig_7'+figurepanel+'_ratemap_'+method2+'_'+str(count_t)+'.svg')
        plt.show()
        
        count_t+=1
