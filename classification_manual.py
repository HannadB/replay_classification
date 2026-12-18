#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Jan  9 17:20:36 2023

@author: hanna
"""

import matplotlib.pyplot as plt
import utilities

#%% Do the manual scoring

""" Careful! this overwrites the previous manual scoring """

save_folder = 'data/replay_classification/'
Ndecodedripples = 500 
    
Manual_score = []

for N in range(Ndecodedripples):
    replay_segments = utilities.load_decoded_ripple(N)
    replay = replay_segments['posteriors']
    timebins = replay_segments['time_segments']
    
    plt.figure(dpi=400)
    plt.title('ripple '+str(N))
    plt.imshow(replay.T,cmap='magma_r',aspect='auto',origin='lower',vmin=0)
    plt.show()
    
    userinput = input("Replay?(0 or 1)")
    if int(userinput)==1:
        Manual_score.append(True)
    else:
        Manual_score.append(False)  
        
    #save after each ripple in case it crashes    
    utilities.save_results("manual_scoring", Manual_score)
            
    