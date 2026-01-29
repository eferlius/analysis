import numpy as np

def compute_reliability_weighted(time, x, window_size, weight='uniform'):
    '''
    For every time instant t, counts the number of nan in the array x inside 
    the range t-window_size and t+window_size and weights them according to weight param.
    Returns an array of the same length of time and x with values from 0 (all nans) to 1 (no nans)
    

    Parameters
    ----------
    time : np.array
        time array.
    x : np.array
        array with nans.
    window_size : float
        half-amplitude of the window size.
    weight : string, optional
        shape of the weighting window. 
        Can be:
            - "uniform"
            - "triangular" 0 in t-window_size and t+window_size, 1 in t
            - "gaussian" is a gaussian shaped center in t with 3*sigma = window_size
        The default is 'uniform'.

    Raises
    ------
    ValueError
        DESCRIPTION.

    Returns
    -------
    reliability_score : TYPE
        DESCRIPTION.

    '''
    reliability_score = np.zeros_like(x)  # Array to store NaN counts
    
    for i, t in enumerate(time):
        # Find indices within the sliding window around the current time instant
        indices = np.where((time >= t - window_size) & (time <= t + window_size))[0]
        
        # Calculate the weights based on the specified weight type
        if weight == 'uniform':
            weights = np.ones_like(indices)
        elif weight == 'triangular':
            weights = 1 - np.abs((time[indices] - t) / window_size)
        elif weight == 'gaussian':
            sigma = window_size/3
            # theorical gaussian function is 
            # weights = 1/(sigma*np.sqrt(2*np.pi))*np.exp(-0.5 * ((time[indices] - t) / sigma) ** 2)
            # to make it have values between 0 and 1
            weights = np.exp(-0.5 * ((time[indices] - t) / sigma) ** 2)
        else:
            raise ValueError("Invalid weight type. Use 'uniform', 'triangular', or 'gaussian'.")
        
        # Count NaN values within the sliding window and apply weights
        nan_count = np.sum(np.isnan(x[indices]) * weights)
    
        # Compute reliability score (normalized)
        reliability_score[i] = 1 - (nan_count / len(x[indices]))

    return reliability_score