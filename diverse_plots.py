# -*- coding: utf-8 -*-
"""
Created on Fri Dec 18 14:06:13 2026

@author: hanna
"""
import matplotlib.pyplot as plt
import utilities
import fklab.utilities.yaml as yaml #import tools to parse YAML
import fklab.decode_tools
import numpy as np

import functools
import fklab.replay
import pfc_tt

#%% figure settings

savefigs = True
figurefolder = "figures/"

#plot all figures with larger axis labels
import matplotlib as mpl
mpl.rcParams['axes.labelsize'] = 15
mpl.rcParams['xtick.labelsize'] = 15
mpl.rcParams['ytick.labelsize'] = 15


#%% plot the maze representation

#decoding settings
settings = utilities.get_decodingsettings('HC') #load the settings used for decoding

#% load maze constructed during decoding
mazeloc = "configs/maze.yaml"
with open(mazeloc, "r") as file: 
    graph_maze = yaml.unsafe_load(file)

maze_data, maze_converter = fklab.decode_tools.prepare_maze_for_encoding(graph_maze,dx=settings['grid_resolution'],oversampling=settings['grid_resolution'] / settings['fine_grid_resolution'])

plt.imshow(abs(maze_data['distances']))
plt.colorbar(label='distance (cm)')

nodes = [0,60,120,180,240]

plt.xlim(0,240)
plt.ylim(0,240)
plt.xticks(nodes)
plt.yticks(nodes)
for node in nodes:
    plt.axhline(node,color='white')
    plt.axvline(node,color='white')
    
startpos = 210 #pick one position to show

plt.axhline(startpos,color='r')
plt.axvline(startpos,color='r')

plt.xlabel('position (cm)')
plt.ylabel('position (cm)')

if savefigs:
    plt.savefig(figurefolder+"Fig_1a.svg")
    
# plot the distances in the shape of the maze
P1= [0,60]
C= [60,60] 
P2= [60,0] 
P3= [120,60] 
P4=  [60,120] 

nodes = np.vstack(( P1,C,P2,P3,P4 ))

armlength=60

maze = fklab.geometry.shapes.graph(
    [fklab.geometry.shapes.polyline( [P1,C], forced_length=armlength),
     fklab.geometry.shapes.polyline( [C,P2], forced_length=armlength),
     fklab.geometry.shapes.polyline( [P3,C], forced_length=armlength),
     fklab.geometry.shapes.polyline( [C,P4], forced_length=armlength)],
    nodes = nodes)

maze_data, maze_converter = fklab.decode_tools.prepare_maze_for_encoding(maze,dx=settings['grid_resolution'],oversampling=settings['grid_resolution'] / settings['fine_grid_resolution'])

allpos = np.arange(0,240,5)
closestpos = [ np.argmin(abs(maze_data['discrete_positions'] - TB)) for TB in allpos ]
distances = np.hstack( [ maze_data['distances'][startpos, POS] for POS in closestpos ] )

utilities.plot_ratemap(rate=abs(distances),plottype='color_dots',scale_factor=100,binsize=5,label='distance (cm)',
                       plotdot = [startpos])

plt.yticks([])
plt.xticks([])
if savefigs:
    plt.savefig(figurefolder+"Fig_1b.svg")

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
        
        if savefigs:
            plt.savefig(figurefolder+'Fig_3a.svg')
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
    if savefigs:
        plt.savefig(figurefolder+'Fig_3b_'+plottype+'.svg')
    plt.show()
    
    if plottype=='arms and flip' or plottype=='original':
        utilities.plot_ratemap(colorfig[0],cmap='winter',alpha=1)
        if savefigs:
            plt.savefig(figurefolder+'Fig_3b_right_'+plottype+'.svg')
        plt.show()

#%% plot some shuffle histogram examples

Ndecodedripples = 500
method = "isotonic" #"isotonic" or "linear" 
shuffletypes=['time','space'] 

settings = utilities.get_decodingsettings('HC') #load the settings used for decoding
traject_options = settings['traject_options'] #parameters for the correlated random walk
Nshuffle = traject_options['nshuffles']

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


# load all posteriors
replay=[]
timebins=[]
for N in range(Ndecodedripples):
    replay_segments = utilities.load_decoded_ripple(N)
    replay.append( replay_segments['posteriors'] )
    timebins.append( replay_segments['time_segments'] )

N = 499 #pick an example replay to show the effect of the shuffling
posterior = replay[N]
time_vector = timebins[N].center

#define shuffle functions
population = np.concatenate(replay, axis=0) # concatenate all posteriors
fcn_pseudo = functools.partial(fklab.replay.rand_pseudo, population) #pseudo shuffle function
fcn_armsflip = functools.partial(pfc_tt.utilities.shuffle_arms, arm_shuffle='all arms', flip=True) #arms and flip function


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
    
if savefigs:
    plt.savefig(figurefolder+"Fig_3c.svg")
    
plt.show()

#%% plot p-value combinations

methods = ['either','fisher','pearson','both']

fig,ax = plt.subplots(1,4, dpi=400,figsize=(20,4),sharex=True,sharey=True)

for P,method in enumerate(methods):

    test1 = np.linspace(0,1,num=100)
    test2 = np.linspace(0,1,num=100)
    colorfig = np.zeros(( len(test1),len(test2) ))
    for R,row in enumerate(test1):
        for C,col in enumerate(test2):
            
            pval =  utilities.combine_pvalues([row,col], pvalmeth=method)[0]
            colorfig[R,C]= pval
    
    
    ax[P].set_title(method,size=15)
    im=ax[P].imshow(colorfig, extent=[test1[0],test1[-1],test2[0],test2[-1]],
               aspect='auto',origin='lower',cmap='viridis',vmin=0,vmax=0.1,alpha=0.7)
    
    ax[P].axvline(0.05,color='white')
    ax[P].axhline(0.05,color='white')

    ax[P].set_xlabel('p-value test 1')

ax[0].set_ylabel('p-value test 2')
    
#plt.colorbar(tempax,cax=ax[P],label='combined p-value',ticks=[0.01,0.05,0.1,0.5])

if savefigs:
    plt.savefig(figurefolder+"Fig_3d.svg")    
plt.show()

