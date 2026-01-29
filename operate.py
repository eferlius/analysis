import numpy as np
import scipy
from . import utils
from . import sliding_window

def fill_nan_with_interp(y, x=0, mode='linear'):
    '''
    Given an  array containing nans, fills it with the method specified in mode.
    If x is given, the y values returned are the one corresponding to the x specified
    If x is not given, y is assumed to be sampled at a fixed frequency

    Parameters
    ----------
    y : np.array
        original array of values containing nans to be corrected
    x : np.array, optional
        time array of acquisition of signal y. 
        The default is 0, which assumes that y is sampled at a fixed frequency
    mode : string, optional
        kind of interpolation to be performed, passed to scipy.interpolate.interp1d(kind = )
        Please refer to documentation 
        https://docs.scipy.org/doc/scipy/reference/generated/scipy.interpolate.interp1d.html 
        The default is 'linear'.

    Returns
    -------
    yinterp : np.array
        contains the data with nan replaced from interpolated value

    '''
    # keeping sure that the variables are numpy.arrays
    x, _ = utils.toFloatNumpyArray(x)
    y, _ = utils.toFloatNumpyArray(y)

    # if x is not given, it's assumed that the y array is equally spaced
    if np.array_equal(0, x):
        x = np.arange(0, len(y), 1)

    # find the indexes where y is not nan
    notNanIndexes = ~np.isnan(y)

    # if the first or the last value of y are nan, copy the closest value
    if notNanIndexes[0] == False:
        y[0] = y[notNanIndexes][0]
    if notNanIndexes[-1] == False:
        y[-1] = y[notNanIndexes][-1]

    # find again the indexes where y is not nan
    # now the first and the last value are not nan, and they're the extremes of 
    # the interpolation
    notNanIndexes = ~np.isnan(y)

    # considering only the not nan value
    yClean = y[notNanIndexes]
    xClean = x[notNanIndexes]

    # feeding the interpolator with only the not nan values and obtaining a function
    finterp = scipy.interpolate.interp1d(xClean, yClean, mode)

    # computing the values of function on the original x
    yinterp = finterp(x)

    return yinterp



def resample_with_interp(y_input, x_input=1, param_input = 'time step', x_interp=0.01, param_interp='time step', mode='linear'):
    '''
    Given a signal y and the acquisition time, resamples it using interpolation.
    The x_input can be specified using:
    - param_input = 'time step' -> x_input is a float an it is the acquisition time step
    - param_input = 'frequency' -> x_input is a float an it is the acquisition frequency
    - param_input = 'time array' -> x_input is a an array and contains all the acquisition samples 
    The x interpolated array can be obtained using:
    - param = 'time step': 
        the output is resampled using the time step given in x_interp
    - param = 'frequency':
        the output is resampled using the frequency given in x_interp
    - param = 'time array':
        the output is resampled on the time array given in x_interp
    If signal y contains nan, they are filled with the function fill_nan_with_interp()
    
    Parameters
    ----------
    y : np.array
        original array of input values
    x_input : float, integer or array, optional
        It specifies the time of acquisition of the input signal
        if np.array or list, it is considered as the time values in which each sample of y was acquired. 
        if float, it is considered as the acquisition frequency at which the signal y was acquired.
        The default is 1, which assumes that y is sampled at a fixed frequency of 1 Hz.
    x_interp : float, integer or array, optional
        It specifies if the time of the output signal should be computed according 
        to what is specified in 'param'
        if param == 'time step'
            specifies the time step
        if param == 'frequency'
            specifies the frequency
        if param == 'time array'
            is equal to the time array where the resampling should be done. 
        The default is 0.01 and goes with 'time step' specified in param
    param_interp : string, optional
        To specify if the resampling should be done on a signal computed on the 
        given time step, frequency or on the given time array. 
        The default is 'time step' and goes with 0.01 specified in xinterp
    mode : string, optional
        kind of interpolation to be performed, passed to scipy.interpolate.interp1d(kind = )
        Please refer to documentation 
        https://docs.scipy.org/doc/scipy/reference/generated/scipy.interpolate.interp1d.html 
        The default is 'linear'.

    Returns
    -------
    yinterp : np.array
        Values of the resampled signal
    xinterp : np.array
        Time array of the resampled signal
    finterp : function
        Interpolator function, only works between the extremities of x 

    '''
    # keeping sure that the lists are transformed numpy.arrays
    x_input, _ = utils.toFloatNumpyArray(x_input)
    y, _ = utils.toFloatNumpyArray(y_input)
    x_interp, _ = utils.toFloatNumpyArray(x_interp)

    if param_input == 'time step':
        x_input = np.arange(0, len(y)*x_input, x_input)
        x_input = np.linspace(0, len(y)*x_input, len(y))
    elif param_input == 'frequency':
        x_input = np.arange(0, len(y)/x_input, 1/x_input)
        x_input = np.linspace(0, len(y)/x_input, len(y))
    elif param_input == 'time array':
        pass
    else:
        raise Exception('\'param_input\' not valid. Options are: [\'time step\', \'frequency\', \'time array\']')
    
    if param_interp == 'time step':
        x_interp = np.arange(min(x_input), max(x_input), x_interp)
    elif param_interp == 'frequency':
        x_interp = np.arange(min(x_input), max(x_input), 1/x_interp)
    elif param_interp == 'time array':
        if type(x_interp) is np.array or type(x_interp) is np.ndarray:
            pass
        else:
            raise Exception('\'param_interp\' was set to \'time array\' but \'x_interp\' is not a time array')
    else:
        raise Exception('\'param_interp\' not valid. Options are: [\'time step\', \'frequency\', \'time array\']')

     # if y contains at least one nan, fill the space
    if np.isnan(y).any():
        # print('nan values detected, filling them with ' + mode + ' method')
        y = fill_nan_with_interp(y, x_input, mode)

    # feeding the interpolator with the input values and obtaining a function
    f_interp = scipy.interpolate.interp1d(x_input, y, kind=mode, fill_value='extrapolate')

    # computing the values of the function on the xinterp
    y_interp = f_interp(x_interp)

    return y_interp, x_interp, f_interp



def resample_with_interp_backup(y, x=1, xinterp=0.01, param='time step', mode='linear'):
    '''
    DON'T USE THIS FUNCTION, IT'S A BACKUP OF resample_with_interp()
    Given a signal y and his time array x, resamples it using interpolation.
    The x interpolated array can be obtained:
    - specifying the *time step*: 
        the output is resampled with the given step
    - specifying the *frequency*:
        the output is resampled with the given frequency
    - specifying the *time array*:
        the output is resampled on the given time array
    If signal y has contains nan, they are filled with the function fill_nan_with_interp()
    
    Parameters
    ----------
    y : np.array
        original array of values
    x : np.array or list or float, optional
        if np.array or list, it is considered as the time array of acquisition of signal y. 
        if float, it is considered as the acquisition frequency of signal y.
        The default is 1, which assumes that y is sampled at a fixed frequency of 1 Hz
    xinterp : float, integer or array, optional
        if param == 'time step'
            specifies the time step
        if param == 'frequency'
            specifies the frequency
        if param == 'time array'
            is equal to the time array where the resampling should be done. 
        The default is 0.01 and goes with 'time step' specified in param
    param : string, optional
        To specify if the resampling should be done on a signal computed on the 
        given time step, frequency or on the given time array. 
        The default is 'time step' and goes with '0.001' specified in xinterp
    mode : string, optional
        kind of interpolation to be performed, passed to scipy.interpolate.interp1d(kind = )
        Please refer to documentation 
        https://docs.scipy.org/doc/scipy/reference/generated/scipy.interpolate.interp1d.html 
        The default is 'linear'.

    Returns
    -------
    yinterp : np.array
        Values of the resampled signal
    xinterp : np.array
        Time array of the resampled signal
    finterp : function
        Interpolator function, only works between the extremities of x 

    '''
    # keeping sure that the variables are numpy.arrays
    x, _ = utils.toFloatNumpyArray(x)
    y, _ = utils.toFloatNumpyArray(y)
    xinterp, _ = utils.toFloatNumpyArray(xinterp)

#TODO
    # if x is not given, it's assumed that the y array is equally spaced
    if np.array_equal(0, x):
        if mode != 'time array':
            x = np.arange(0, len(y), 1)
        else:
            raise Exception('asking to resample on a given time array but not \
                  specifiying the input time array')
            return None

            # if y contains at least one nan, fill the space
    if np.isnan(y).any():
        # print('nan values detected, filling them with ' + mode + ' method')
        y = fill_nan_with_interp(y, x, mode)

    # the three modes to use this function are:
    # - specifying the time *step*
    # - specifying the *frequency*
    # - specifying the *time array*
    validParams = ['time step', 'frequency', 'time array']

    if param == validParams[0]:  # given step
        step = xinterp
        xinterp = np.arange(np.min(x), np.max(x), step)
    elif param == validParams[1]:  # given freq
        freq = xinterp
        step = 1 / freq
        xinterp = np.arange(np.min(x), np.max(x), step)
    elif param == validParams[2]:  # given time array
        xinterp = xinterp
        # # eventually cutting the time array 
        # xinterp = xinterp[xinterp<=np.max(x)]
        # xinterp = xinterp[xinterp>=np.min(x)]
        # warning the user if the time array specified exceeds the limits
        if (xinterp[0] < np.min(x) or xinterp[-1] > np.max(x)):
            print('Using extrapolation: ' + \
                            '\nInterpolator has values between {:.2f} and {:.2f}' \
                            .format(np.min(x), np.max(x)) + \
                            ' and computation between {:.2f} and {:.2f} is asked.' \
                            .format(xinterp[0], xinterp[-1]))
    else:
        raise Exception('not valid param. Valid params are: ' + str(validParams))
        return None

    # feeding the interpolator with the input values and obtaining a function
    finterp = scipy.interpolate.interp1d(x, y, kind=mode, fill_value='extrapolate')

    # computing the values of the function on the xinterp
    yinterp = finterp(xinterp)

    return yinterp, xinterp, finterp

def rescale_perc(arr, low_perc = 15, high_perc = 85, low_val = -1, high_val = 1):
    # Find the percentiles
    p_low, p_high = np.percentile(arr, [low_perc, high_perc])

    # Rescale the array between -1 and 1
    rescaled_arr = low_val + (high_val-low_val) * (arr - p_low) / (p_high - p_low)

    return rescaled_arr

def rescale_std(arr, std_mult=1, low_val=-1, high_val=1):
    # Calculate the mean and standard deviation
    mean_val, std_val = np.mean(arr), np.std(arr)

    # Calculate the low and high values based on standard deviation multipliers
    low_limit = mean_val - std_mult * std_val
    high_limit = mean_val + std_mult * std_val

    # Rescale the array between low_val and high_val
    rescaled_arr = low_val + (high_val - low_val) * (arr - low_limit) / (high_limit - low_limit)

    return rescaled_arr

def rescale_z_score(arr):
    return (arr-np.nanmean(arr))/np.nanstd(arr)

def add_in_head(arr, n = 1):
    '''
    Repeats the first element in arr n times
    '''
    arr = np.array(arr)
    return np.insert(arr, 0, np.ones(n)*arr[0])


def add_in_tail(arr, n = 1):
    '''
    Repeats the last element in arr n times
    '''
    arr = np.array(arr)
    return np.insert(arr, len(arr), np.ones(n)*arr[0])

def unwrap(theta, wrapping = 360, max_delta = 350, min_delta = -350):
    # Calculate the difference in consecutive angles
    delta_theta = np.diff(theta)
    delta_theta = add_in_head(delta_theta, 1)
    
    # Handle the case where the angle wraps around from 0 to 360
    cumulative_wrap_up = np.cumsum(delta_theta > max_delta) * -wrapping
    cumulative_wrap_down = np.cumsum(delta_theta < -min_delta) * wrapping        
    
    angle = theta+cumulative_wrap_up+cumulative_wrap_down
    return angle

def saturate_values(y, ymin=None, ymax=None):
    if ymin is not None and not np.isnan(ymin):
        y = np.maximum(y, ymin)
    if ymax is not None and not np.isnan(ymax):
        y = np.minimum(y, ymax)
    return y

def add_noise(y, amplitude, offset=0):
    noise = amplitude * np.random.normal(size=len(y))
    y_with_noise = y + noise + offset
    return y_with_noise

def shift(y, shift = 1, fill_with = np.nan):
    '''
    orig---->['a', 'b', 'c', 'd', 'e', 'f', 'g', 'h', 'i']
    shift+1->[nan, 'a', 'b', 'c', 'd', 'e', 'f', 'g', 'h']
    shift-1->['b', 'c', 'd', 'e', 'f', 'g', 'h', 'i', nan]

    Parameters
    ----------
    y : TYPE
        DESCRIPTION.
    shift : TYPE, optional
        DESCRIPTION. The default is 1.
    fill_with : TYPE, optional
        DESCRIPTION. The default is np.nan.

    Returns
    -------
    y_copy : TYPE
        DESCRIPTION.

    '''
    y_copy = y.copy()
    if shift > 0:
        y_copy[shift:] = y_copy[:-shift]
        y_copy[:shift] = np.array([fill_with]*abs(shift))
    if shift < 0:
        y_copy[:shift] = y_copy[-shift:]
        y_copy[shift:] = np.array([fill_with]*abs(shift))
    return y_copy


def remove_outliers_sliding_window(x, y, window_size_time, step_size_time, mult=3, outlier_value=np.nan):
    """
    Removes outliers from y based on a sliding window approach.
    Values outside mean ± mult * std are replaced with outlier_value.

    Parameters
    ----------
    x : np.array
        Time of acquisition of the signal y.
    y : np.array
        Signal values.
    window_size_time : float
        Amplitude of the sliding window, same unit as x.
    step_size_time : float
        Step of the sliding window, same unit as x.
    mult : float
        Multiplier for standard deviation to define outlier thresholds.
    outlier_value : float, optional
        Value to assign to outliers, default is np.nan.

    Returns
    -------
    y_filtered : np.array
        Array with outliers replaced.
    """
    # Get the sliding windows
    X, Y, xc = sliding_window.sliding_window_time_variable_freq(x, y, window_size_time, step_size_time)
    
    y_filtered = np.array(y, copy=True)  # Copy original data
    
    for i in range(len(Y)):
        window_y = np.array(Y[i])
        
        if np.isnan(window_y).all():
            continue  # Skip empty windows
        
        mean = np.nanmean(window_y)
        std = np.nanstd(window_y)
        lower_bound = mean - mult * std
        upper_bound = mean + mult * std
        
        # Find indices in the original y array that correspond to this window
        indices = np.where((x >= np.min(X[i])) & (x <= np.max(X[i])))[0]
        
        for idx in indices:
            if y[idx] < lower_bound or y[idx] > upper_bound:
                y_filtered[idx] = outlier_value  # Replace outlier
    
    return y_filtered