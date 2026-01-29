import numpy as np

def sliding_window_samples(x, y, window_size_samples, step_size_samples):
    '''
    Returns a list of arrays X and Y. Each array contains the values of x and y
    defined by a sliding window of amplitude window_size_time and step step_size_time

    Parameters
    ----------
    x : np.array
        time of acquisition of the signal y
    y : np.array
        signal that should be divided in windows
    window_size_samples : float
        amplitude of the sliding window specified with the number of samples
    step_size_samples : float
        step of the sliding window specified with the number of samples

    Returns
    -------
    X : list
        list of array, each array contains the values of x of the corresponding sliding window
    Y : list
        list of array, each array contains the values of y of the corresponding sliding window
    xc : list
        list of floats, each value is the center of the corresponding sliding window
    '''
    X = []
    Y = []
    for i in range(0, len(y) - window_size_samples + 1, step_size_samples):
        X.append(x[i:i+window_size_samples])
        Y.append(y[i:i+window_size_samples])
    
    xc = []
    for i in np.arange(len(X)):
        xc.append(np.nanmean(X[i]))
    
    return X, Y, xc

def sliding_window_time(x, y, window_size_time, step_size_time, f):
    '''
    Returns a list of arrays X and Y. Each array contains the values of x and y
    defined by a sliding window of amplitude window_size_time and step step_size_time

    Parameters
    ----------
    x : np.array
        time of acquisition of the signal y
    y : np.array
        signal that should be divided in windows
    window_size_time : float
        amplitude of the sliding window, same unit of x
    step_size_time : float
        step of the sliding window, same unit of x
    f : float
        sampling frequency

    Returns
    -------
    X : list
        list of array, each array contains the values of x of the corresponding sliding window
    Y : list
        list of array, each array contains the values of y of the corresponding sliding window
    xc : list
        list of floats, each value is the center of the corresponding sliding window
    '''
    return sliding_window_samples(x, y, int(window_size_time*f), int(step_size_time*f))

def sliding_window_time_variable_freq(x, y, window_size_time, step_size_time = -1):
    '''
    Returns a list of arrays X and Y. Each array contains the values of x and y
    defined by a sliding window of amplitude window_size_time and step step_size_time

    Parameters
    ----------
    x : np.array
        time of acquisition of the signal y
    y : np.array
        signal that should be divided in windows
    window_size_time : float
        amplitude of the sliding window, same unit of x
    step_size_time : float
        step of the sliding window, same unit of x

    Returns
    -------
    X : list
        list of array, each array contains the values of x of the corresponding sliding window
    Y : list
        list of array, each array contains the values of y of the corresponding sliding window
    xc : list
        list of floats, each value is the center of the corresponding sliding window
    '''

    X = []
    Y = []

    # window_size_time specified in input is the total width of the window, 
    # so it should be divided by two to 
    half_window_size_time = window_size_time/2

    if step_size_time == -1:
        for t in x:
            indices = np.where((x >= t - half_window_size_time) & (x <= t + half_window_size_time))[0]
            if indices.size == 0:
                X.append([np.nan])
                Y.append([np.nan])
            else:
                X.append(x[indices])
                Y.append(y[indices])
    else:
        for t in np.arange(np.min(x), np.max(x), step_size_time):
            indices = np.where((x >= t - half_window_size_time) & (x <= t + half_window_size_time))[0]
            if indices.size == 0:
                X.append([np.nan])
                Y.append([np.nan])
            else:
                X.append(x[indices])
                Y.append(y[indices])

    xc = []
    for i in np.arange(len(X)):
        xc.append(np.nanmean(X[i]))
    
    return X, Y, np.array(xc)