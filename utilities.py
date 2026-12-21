#import libaries

import numpy as np
from glob import glob
from sklearn.isotonic import IsotonicRegression
from pathlib import Path
import h5py
import matplotlib
from collections import defaultdict
import matplotlib.pyplot as plt
import scipy.interpolate
import yaml
import scipy.stats as scistats
import random

import fklab.signals.filter.filter as fklabfilter
import fklab.geometry

# All decoded ripples and classification results are stored in one HDF5 file:
#   /decodedripples/<N>/   one group per decoded ripple (arrays as datasets, numbers as attributes,
#                          the metadata dict as attributes of the subgroup 'metadata')
#   /results/<name>        classification results, e.g. 'PF_scoring' or 'linear_linefits'
filename_decodedripples = "data/decoded_ripples.h5"
results_folder = "data/results/"

def save_decoded_ripple(N, data, filename=filename_decodedripples):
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

def load_decoded_ripple(N, filename=filename_decodedripples):
    import fklab.segments
    with h5py.File(filename, "r") as f:
        group = f["decodedripples"][str(N)]
        data = {key: group[key][()] if isinstance(group[key], h5py.Dataset)
                else {k: (v.decode() if isinstance(v, bytes) else v) for k, v in group[key].attrs.items()}
                for key in group}
        data.update(group.attrs)
    data["time_segments"] = fklab.segments.Segment(data["time_segments"])
    return data

def save_results(name, data, results_folder=results_folder): 
    filename = results_folder+name[0:name.find('_')]+".h5"
    with h5py.File(filename, "a") as f:
        results = f.require_group("results")
        if name in results:
            del results[name]
        if name.endswith("_linefits"): #one line fit per decoded ripple, of different lengths
            group = results.create_group(name)
            for N, linefit in enumerate(data):
                group.create_dataset(str(N), data=np.asarray(linefit))
        else:
            results.create_dataset(name, data=np.hstack(data))

def load_results(name, results_folder=results_folder): 
    filename = results_folder+name[0:name.find('_')]+".h5"
    with h5py.File(filename, "r") as f:
        result = f["results"][name]
        if isinstance(result, h5py.Group):
            return [result[str(N)][()] for N in range(len(result))]
        return result[()]

def get_folder(date, params, animal):
    folder = params['topfolder']+'Alldata'+animal+'/' 
    
    allfolders=glob(folder+"/*/") #list all the folders in the main folder of this animal
    try:
        folder= [s for s in allfolders if '_'+date in s][0]
    except:
        folder= [s for s in allfolders if date in s][0]
    
    return folder     
    
def get_parameters(animal):

    with open("configs/config.yaml", "r") as file:
        config = yaml.unsafe_load(file)

    return config[animal]

def get_decodingsettings(region): #HC or PFC

    with open("configs/decodingsettings.yaml", "r") as file:
        settings = yaml.unsafe_load(file)

    return settings[region]

def combine_pvalues(pvalues,pvalmeth='pearson',alpha=0.05):
    """ function to combine p-values
    pvalues - list or np.array of pvalues to combine
    pvalmeth (str) - 'pearson','fisher','both'(all pvalues must be>alpha),'either' (any of the pvalues musct be<alpha)
    alpha (float) - alpha to determine the statistical significance    
    """
    
    """ depending on the version of scipy, the pearson's p-value should be inverted! double check whether this is the case"""
    if type(pvalues)==list:
        pvalues = np.hstack(pvalues)
        
    if pvalmeth=='both':
        pval = np.max(pvalues)
    elif pvalmeth=='either':
        pval = np.min(pvalues)
    elif pvalmeth=='pearson': #for scipy 1.7.3, pearsons p-value should be inverted
        pval =  scistats.combine_pvalues(pvalues, method=pvalmeth)[1]
    elif pvalmeth=='fisher':
        pval =  scistats.combine_pvalues(pvalues, method=pvalmeth)[1]
        
    significant = True if pval<alpha else False
        
    return pval,significant
    
def isotonic_line_fitting (posterior,time_vector,grid_vector_lims):
    """ inputs:
            - posterior -- full posterior probabilities matrix (Ntimebins * Npositions)
            - time_vector -- the times associated with the posterior probabilities matrix
            - grid_vector_lims -- the limits of the posible trajectories (to segment the posterior probabilities matrix with)
            
        returns:
            TRAJEC (int) the trajectory number that had the highest score (0,1,2,3)
            score (float) - the R2 score of the winning trajectory
            weight (float) - the average posterior probabilities under the curve
            plottedline - the fitted trajectory
            """
        
    scores = []
    plottedlines=[]
    weights=[]
    increasingparams=[True,False] #make the model once increasing and once decreasing

    for TRAJEC in range(len(grid_vector_lims)):
        newposterior = posterior[:,grid_vector_lims[TRAJEC]] #select only the posterior probabilities within this trajectory
        weighttraject = np.max(newposterior,axis=1)
        for IN in increasingparams: #make the model once increasing and once decreasing
            model = IsotonicRegression(increasing=IN).fit(time_vector,np.argmax(newposterior,axis=1),weighttraject) #, out_of_bounds='clip')
            scores.append( model.score(time_vector,np.argmax(newposterior,axis=1)) )
            weights.append( np.mean( weighttraject) )
            plottedlines.append( model.predict(time_vector) )
                       
    TRAJEC = np.argmax(np.vstack(scores) ) #*np.vstack(weights))
    score = scores[TRAJEC]
    weight = weights[TRAJEC]
    plottedline = plottedlines[TRAJEC]
    true_trajectories = [0,0,1,1,2,2,3,3] #the true trajectory numbers, when taking out the forward and reverse options
    TRAJEC = true_trajectories[TRAJEC]
    
    return TRAJEC,score,weight,plottedline
    
def radon_line_fitting(posterior,time_vector,grid_vector_lims):
    """ inputs:
            - posterior -- full posterior probabilities matrix (Ntimebins * Npositions)
            - time_vector -- the times associated with the posterior probabilities matrix
            - grid_vector_lims -- the limits of the posible trajectories (to segment the posterior probabilities matrix with)
            
        returns:
            TRAJEC (int) the trajectory number that had the highest score (0,1,2,3)
            score (float) - the R2 score of the winning trajectory
            weight (float) - the average posterior probabilities under the curve
            plottedline - the fitted trajectory
            """
    import fklab.radon.radon as radon #needs the compiled radon extension
            
    scores = []
    plottedlines=[]
    weights=[]

    for TRAJEC in range(len(grid_vector_lims)):
        newposterior = posterior[:,grid_vector_lims[TRAJEC]] #select only the posterior probabilities within this trajectory
        newposterior =  radon.local_integrate( newposterior, n=3, axis=1)
        
        weighttraject = np.max(newposterior,axis=1)

        pos_bins = np.arange(len(grid_vector_lims[TRAJEC])+1) #change the positions so that they are just 1-N (a jump from 60 to 180 for example, should just be +1)
        pos_vector = (pos_bins[0:-1] + pos_bins[1:])/2.
        r = radon.RadonTransform( interpolation='Linear', constraint='X', pad='Median'  ) #oversampling=8, 
        (slope, intercept), score, (_, _, _, _, _), _ = r.fit_line( newposterior, x=time_vector, y = pos_vector)
        plottedline = time_vector * slope + intercept
        #plottedline = np.delete(plottedline, np.vstack((np.argwhere(plottedline>pos_vector[-1]),np.argwhere(plottedline<0) )) ) #delete the outer limits
        
        scores.append( score )
        plottedlines.append( plottedline )
        weights.append( np.mean( weighttraject) )
            
    TRAJEC = np.argmax(np.vstack(scores)*np.vstack(weights))
    score = scores[TRAJEC]
    weight = weights[TRAJEC]
    plottedline = plottedlines[TRAJEC]
    
    return TRAJEC,score,weight,plottedline

def convert_plottedline( plottedline,TRAJEC ):
    """
    The plottedline output from the radon_line_fitting and isotonic_line_fitting 
    functions, are based on the segmented posteriors, and therefore have a min=0, and max=23
    For plotting the fitted line on the full posterior probabilities matrix, it needs to be converted
    
    For trajectory 0 (0-60, 60-120): bottom half of the posteriors matrix) nothing needs to be changed
    For trajectory 1 (0-60, 180-240): everything above 12 needs be +24
    For trjaectory 2 (120-180, 60-120): 0-12 +=24, 12-24 is the same
    For trjaectory 3 (120-180; 180-240): everything needs to be +24
    
    """
    addindex = np.zeros(len(plottedline))

    if TRAJEC==1:
        addindex[np.flatnonzero(plottedline>=12)]=24
    if TRAJEC==2:
        addindex[np.flatnonzero(plottedline<12)]=24
    if TRAJEC==3:
        addindex[:]=24

    newplottedline = plottedline+addindex
    return newplottedline

def shuffle_arms(posteriors):
    
    nt, n = posteriors.shape
    
    # shuffle the arms using a reshaping trick
    
    # first, the array is reshaped to (ntime, 2, 2, nx)
    # where nx is the number of sample points per arm
    # the third dimension represents the arm type (start vs target arm)
    # the second dimension represents the different arms of a given type
    
    # a shuffle randomization is perform along the second dimension
    # keeping all sample points on the arms together
    # and independently for the time and arm type dimensions
    
    # finally, the original shape is restored
    
    return fklab.utilities.general.randomize(
        np.reshape(posteriors, (nt,2,2,n//4)),
        axis=1, group=3
    )[0].reshape(nt,n)

def analyze_replay_trajectory(candidate, fitter, nshuffles=100):
    
    result = {'fit': fitter.fit(candidate)}
    
    for shuffle_method in ['time shuffle', 'arm shuffle']:
            
        result[shuffle_method] = []
            
        shuffle_candidate = candidate.copy()
            
        for shuffle in range(nshuffles):

            # shuffle posterior
            if shuffle_method == 'time shuffle':
                np.random.shuffle(shuffle_candidate)
            elif shuffle_method == 'arm shuffle':
                shuffle_candidate = shuffle_arms(shuffle_candidate)
            else:
                raise ValueError("Unknown shuffling method")

            result[shuffle_method].append(
                fitter.fit(shuffle_candidate)
            )
    
    return result

def plot_multiple_replay(
    data, binsize=0.02, axes=None, 
    vmin=0, vmax=None, spacing=2, 
    x=0, ymin=0, ymax=1,
    cmap='viridis',
    highlight=False, highlight_color='r'
):
    
    if axes is None:
        fig, axes = plt.subplots(1, 1)
    
    if vmin is None:
        vmin = min([np.min(k) for k in data])
    
    if vmax is None:
        vmax = max([np.max(k) for k in data])
    
    if isinstance(highlight, bool):
        highlight = [highlight,]*len(data)
    
    spans = []
    
    for k, (val, frame) in enumerate(zip(data, highlight)):
        
        n = val.shape[0]
        
        span = x, x+n*binsize
        
        axes.imshow(
            val.T, 
            vmin=vmin,
            vmax=vmax,
            origin='lower',
            interpolation='none',
            aspect='auto',
            extent=[*span, ymin, ymax],
            cmap=cmap
        )
        
        if frame:
            rect = matplotlib.patches.Rectangle(
                (x,ymin), n*binsize, ymax-ymin, clip_on=False,
                linewidth=1, edgecolor=highlight_color, facecolor='none', lw=1
            )
            axes.add_patch(rect)
            
        x += (n+spacing)*binsize
        spans.append(span)
    
    return axes, spans

def _trajectory_fit_result_to_hdf5(group, result):
    group.create_dataset('posteriors', data=result.posteriors)
    group.create_dataset('variance', data=result.variance)
    group.create_dataset('mean_variance', data=result.mean_variance)
    group.create_dataset('peaks', data=result.peaks)
    group.create_dataset('similarity', data=result.similarity)

def _trajectory_fit_result_from_hdf5(group):
    return TrajectoryFitResult(
        posteriors = group['posteriors'][:],
        variance = group['variance'][:],
        mean_variance = group['mean_variance'][()],
        peaks = group['peaks'][:],
        similarity = group['similarity'][()]
    )

def save_trajectory_fit_particlefilter_to_hdf5(
    fit_result, folder='', options={}
):
    
    folder = Path(folder)
    
    with h5py.File(folder.joinpath('replay_trajectory_particlefilter.hdf5'), 'w') as fid:

        # save options
        for k, v in options.items():
            fid.attrs[k] = v
        
        fid.attrs['trials'] = list(fit_result.keys())
        
        for trial, data in fit_result.items():
            group = fid.require_group("trial{}".format(trial))
            group.attrs['n'] = len(data)
            
            for k, datum in enumerate(data):
                subgroup = group.require_group(str(k))
                
                _trajectory_fit_result_to_hdf5(
                    subgroup.require_group('fit'),
                    datum['fit']
                )
                
                for shuffle_method in ['time shuffle', 'arm shuffle']:
                    shuffle_group = subgroup.require_group(shuffle_method)
                    shuffle_group.attrs['nshuffles'] = len(datum[shuffle_method])
                
                    for s, shuffle in enumerate(datum[shuffle_method]):
                        _trajectory_fit_result_to_hdf5(
                            shuffle_group.require_group('shuffle{}'.format(s)),
                            shuffle
                        )

def load_trajectory_fit_particlefilter_from_hdf5(filename):
    
    data = defaultdict(list)
    
    with h5py.File(filename, 'r') as fid:
        
        # load options
        options = {k:v for k,v in fid.attrs.items()}
        
        trials = fid.attrs['trials'][:]
        
        for trial in trials:
            group = fid['trial{}'.format(trial)]
            n = group.attrs['n']
            
            for k in range(n):
                subgroup = group[str(k)]
                
                result = {'fit': _trajectory_fit_result_from_hdf5(subgroup['fit'])}
                
                for shuffle_method in ['time shuffle', 'arm shuffle']:
                    shuffle_group = subgroup[shuffle_method]
                    nshuffles = shuffle_group.attrs['nshuffles']
                    
                    result[shuffle_method] = [
                        _trajectory_fit_result_from_hdf5(
                            shuffle_group['shuffle{}'.format(s)],
                        ) for s in range(nshuffles)
                    ]
                
                data[trial].append(result)
        
    return data, options

def save_trajectory_fit_particlefilter_pseudo_shuffle_to_hdf5(
    pseudo_result, folder='', options={}
):
    
    folder = Path(folder)
    
    with h5py.File(folder.joinpath('replay_trajectory_particlefilter_pseudo.hdf5'), 'w') as fid:

        # save options
        for k, v in options.items():
            fid.attrs[k] = v
        
        fid.attrs['ntimebins'] = list(pseudo_result.keys())
        
        for n, data in pseudo_result.items():
            shuffle_group = fid.require_group(str(n))
            shuffle_group.attrs['nshuffles'] = len(data)
            
            for s, shuffle in enumerate(data):
                _trajectory_fit_result_to_hdf5(
                    shuffle_group.require_group('shuffle{}'.format(s)),
                    shuffle
                )
                
def load_trajectory_fit_particlefilter_pseudo_shuffle_from_hdf5(filename):
    
    data = defaultdict(list)
    
    with h5py.File(filename, 'r') as fid:
        
        # load options
        options = {k:v for k,v in fid.attrs.items()}
        
        ntimebins = fid.attrs['ntimebins'][:]
        
        for n in ntimebins:
            shuffle_group = fid[str(n)]
            nshuffles = shuffle_group.attrs['nshuffles']
            
            result[n] = [
                _trajectory_fit_result_from_hdf5(
                    shuffle_group['shuffle{}'.format(s)],
                ) for s in range(nshuffles)
            ]
        
    return data, options

def plot_pfc(allpfc,scoring1,scoring2,replaytypes,methods,colors,plotalpha,pfc_settings):
    
    """function to plot the pfc modulation
    
    inputs:
        allpfc (list) : the pfc modulation for each decoded ripple (2000 datapoints)
        scoring1: boolean vector of length allpfc; the scoring of the first method (True or False for each decoded event)
        scoring2: boolean vector of length allpfc; 
        replaytypes: which replay types to plot; e.g. ['scoring1','scoring2','overlap','none']
        methods: which methods correspond to the replay types; e.g. ['PF','liner','overlap','none']
        colors: list of colors for each replay type
        plotalpha: list of alphas for plotting
        pfc_settings: dictionary of pfc settings containing the time, sampling rate, peak window, window,..
        
    returns:
        fig,ax handles of the plot
        
        """
    if type(scoring1)==list:
        scoring1=np.hstack(scoring1)
    if type(scoring2)==list:
        scoring2=np.hstack(scoring2)
            
    fig, ax = plt.subplots(1,1, figsize=(7,5),dpi=400) #(5.8,7.2)
    
    for R in range(len(replaytypes)):
        
        if replaytypes[R]=='scoring1':
            scoringindex = np.flatnonzero( scoring1 )
        elif replaytypes[R]=='scoring2':
            scoringindex = np.flatnonzero( scoring2 ) 
        elif replaytypes[R]=='overlap':
            scoringindex = np.intersect1d( np.flatnonzero(scoring1),np.flatnonzero(scoring2) )
        elif replaytypes[R]=='none':
            scoringindex = np.intersect1d( np.flatnonzero(scoring1==False),np.flatnonzero(scoring2==False) )
   
        tempvars = np.vstack(allpfc)[scoringindex,:]
        tempmean = np.mean(tempvars,axis=0)
        tempsem= np.std(tempvars,axis=0)/np.sqrt(tempvars.shape[0])
    
        smoothed = fklabfilter.apply_filter(tempmean,[0,250],fs=pfc_settings['fs'])
        smoothedsem = fklabfilter.apply_filter(tempsem,[0,250],fs=pfc_settings['fs'])
        
        linestyle = '--' if replaytypes[R]=='none' else '-'
        color = 'k' if  replaytypes[R]=='none' else colors[R]
        plt.plot(pfc_settings['time'],smoothed,color=color,linestyle=linestyle,label=methods[R],alpha=plotalpha[R] )
        if replaytypes[R]!='none':
            plt.fill_between(pfc_settings['time'],smoothed-smoothedsem,smoothed+smoothedsem,color=colors[R],alpha=plotalpha[R]/2 )
        
    plt.ylim(-0.5,1.0)
    #disable the labels
    #plt.xticks([-0.4,-0.2,0.0,0.2,0.4],["","","","",""])
    #plt.yticks([-0.4,-0.2,0.0,0.2,0.4,0.6],["","","","","",""])
    plt.xlabel("time sharp-wave ripple onset (s)")
    plt.axvspan(pfc_settings['peakw'][0],pfc_settings['peakw'][1],color='grey',alpha=0.1)
    #plt.legend()
    
    return fig,ax

def plot_pfc_stats(allpfc,scoring1,scoring2,replaytypes,methods,colors,plotalpha,pfc_settings):
    
    """function to plot the pfc modulation compared to a shuffled pupulation
    
    inputs:
        allpfc (list) : the pfc modulation for each decoded ripple (2000 datapoints)
        scoring1: boolean vector of length allpfc; the scoring of the first method (True or False for each decoded event)
        scoring2: boolean vector of length allpfc; 
        replaytypes: which replay types to plot; e.g. ['scoring1','scoring2','overlap','none']
        methods: which methods correspond to the replay types; e.g. ['PF','liner','overlap','none']
        colors: list of colors for each replay type
        plotalpha: list of alphas for plotting
        pfc_settings: dictionary of pfc settings containing the time, sampling rate, peak window, window,..
        
    returns:
        fig,ax handles of the plot
        
        """
    if type(scoring1)==list:
        scoring1=np.hstack(scoring1)
    if type(scoring2)==list:
        scoring2=np.hstack(scoring2)
        
    #compare amplitude to a reference population
    fig,ax = plt.subplots(1,len(replaytypes),figsize=(1.5*len(replaytypes),5),dpi=400,sharex=True,sharey=True) #(4,5)
    
    for R in range(len(replaytypes)):
        if replaytypes[R]=='scoring1':
            scoringindex = np.flatnonzero( scoring1 )
        elif replaytypes[R]=='scoring2':
            scoringindex = np.flatnonzero( scoring2 ) 
        elif replaytypes[R]=='overlap':
            scoringindex = np.intersect1d( np.flatnonzero(scoring1),np.flatnonzero(scoring2) )
        elif replaytypes[R]=='none':
            scoringindex = np.intersect1d( np.flatnonzero(scoring1==False),np.flatnonzero(scoring2==False) )
   
        tempvars = np.vstack(allpfc)[scoringindex,:]
        tempmean = np.mean( tempvars[:,pfc_settings['zerobins']],axis=1)
        score = np.mean(tempmean)
        
        #take a random population of the same size to compare it with
        Nshuffle = 1000
        rng = np.random.default_rng(0) # do the randomization with a fixed seed, so the shuffled values are reproducible
        shuffledindex = [rng.choice(len(allpfc), size=len(scoringindex), replace=False) for n in range(Nshuffle)]
        
        shuffled_scores=np.empty(Nshuffle)
        for S in range(Nshuffle):

            shuffledamps = np.vstack(allpfc)[shuffledindex[S],:]
            tempmean = np.mean( shuffledamps[:,pfc_settings['zerobins']],axis=1)
            shuffled_scores[S] = np.mean(tempmean)

        ax[R].hist(shuffled_scores, bins=np.arange(np.min(shuffled_scores),np.max(shuffled_scores),0.02),edgecolor='k', color='grey',alpha=0.5,orientation='horizontal')
        ax[R].plot( 100,score,marker='d',markersize=10,markeredgecolor='k',markerfacecolor=colors[R],alpha=plotalpha[R])
        
        ax[R].set_xlabel(methods[R])
        #print stats
        if replaytypes[R]=='none': #do a right-tailed test
            pval = ( np.sum(shuffled_scores<=score) + 1. ) / (Nshuffle+1)
        else: #do a left tailed test
            pval = ( np.sum(shuffled_scores>=score) + 1. ) / (Nshuffle+1)
        meanshuffle = np.mean(shuffled_scores)
        
        pstring = 'p<.001' if pval<.001 else 'p='+'{0:.3f}'.format(pval)[1:]
        ax[R].set_title(pstring)
        print(methods[R]+': M='+str(round(score,3))+', shuffled population: M='+str(round(meanshuffle,3))+', '+pstring)
        
    print(' ')
    plt.xlim(0,200)
    plt.xticks([])
    plt.ylim(-0.2,0.5)
    
    return fig,ax
    
def plot_ratemap(rate,plottype='color',
    cmap = "viridis" , #only for 'color' and 'color_size'
    scale_factor = 1000,  #only for 'size' and 'color_size'
    marker = "o", #only for 'size' and 'color_size'
    resolution = 1, #only for 'color'
    width = 10, #only for 'color'
    alpha = 0.5, #for all plot types
    color='k', #only for 'size'
    binsize=5,
    label='probability',
    plotdot=[]): #whether to plot an additional dot in black 
    
    """function to plot a rate map of the plus maze
    input: rate vector (N=48) corresponding to the probability of each maze bin
    plottype: 'color','color_size' or 'size' - which type of plot to make
    
    """
    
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

    # let's bin the track
    bins, nbins, binsize = maze.bin(binsize=binsize, separate=True)

    # compute bin centers
    bincenters = (bins[:-1] + bins[1:]) / 2.0

    data = dict(
        bins=bins,
        nbins=nbins,
        binsize=binsize,
        bincenters=bincenters,
        track=maze,
        label="plusmaze",
        rate=rate )

    if plottype=='color_size':
        fig, ax = plt.subplots(1, 1, figsize=(5,4),dpi=400)

        # plot the track in the background
        data["track"].plot_path(axes=ax, color="lightgray")
        
        # convert linearized position to 2D
        bin_xy = data["track"].path2point(data["bincenters"])
        
        h = ax.scatter(
            bin_xy[:, 0],
            bin_xy[:, 1],
            s=scale_factor * data["rate"],
            c=data["rate"],
            marker=marker,
            zorder=3,
            alpha=alpha,
            cmap=cmap)
        # create colorbar
        plt.colorbar(h, ax=ax, label=label)
        
    elif plottype=='color_dots':
        fig, ax = plt.subplots(1, 1, figsize=(5,4),dpi=400)

        # plot the track in the background
        data["track"].plot_path(axes=ax, color="lightgray")
        
        # convert linearized position to 2D
        bin_xy = data["track"].path2point(data["bincenters"])
        
        h = ax.scatter(
            bin_xy[:, 0],
            bin_xy[:, 1],
            s=scale_factor,
            c=data["rate"],
            marker=marker,
            zorder=3,
            alpha=alpha,
            cmap=cmap,vmin=0,vmax=120)
        # create colorbar
        plt.colorbar(h, ax=ax, label=label)

    elif plottype =='color':
        
        fig, ax = plt.subplots(1, 1, figsize=(5,4),dpi=400)

        # compute distance along track and distance to track for a grid of points
        L, D, (x, y) = data["track"].path2map(resolution=resolution)

        # convert distance along track to rate
        # but only for points close to the track
        valid = np.logical_and(-width / 2 <= D, D <= width / 2)
        M = np.full(L.shape, np.nan)
        M[valid] = scipy.interpolate.interp1d(
            data["bincenters"],
            data["rate"],
            kind="nearest",
            bounds_error=False,
            fill_value="extrapolate",
        )(L[valid])

        # compute the extent of the map
        # the x and y vectors represent the pixel centers
        # so we have to shift these values by half a pixel size to get the extent
        extent = (
            np.array([x[0], x[-1], y[0], y[-1]])
            + np.array([-1, 1, -1, 1]) * 0.5 * resolution
        )

        # finally, show the image
        # we force the lowest rate shown to zero
        h = ax.imshow(M, extent=extent, origin="lower",vmin=0, cmap=cmap,alpha=alpha) #

        # create colorbar
        plt.colorbar(h, ax=ax, label=label)
        
    elif plottype=='size':
        
        fig, ax = plt.subplots(1, 1, figsize=(5,4),dpi=400)

        # plot the track in the background
        data["track"].plot_path(axes=ax, color="lightgray")

        # convert linearized position to 2D
        bin_xy = data["track"].path2point(data["bincenters"])

        h = ax.scatter(
            bin_xy[:, 0],
            bin_xy[:, 1],
            s=scale_factor * data["rate"],
            c=color,
            marker=marker,
            zorder=3,
            alpha=alpha)
    
    if len(plotdot)>0:
        
        findclosestbin = np.argmin( abs(data["bincenters"] - plotdot[0]))
        ax.scatter(
            bin_xy[findclosestbin, 0],
            bin_xy[findclosestbin, 1],
            s=scale_factor,
            c='r',
            marker=marker,
            zorder=3,
            alpha=1)