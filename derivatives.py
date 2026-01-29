from . import sliding_window
from . import regressions
from . import operate
import numpy as np

def compute_der_linear_reg(x, y, window_size_time, step_size_time = -1):
    '''
    Compute the derivative of y using the slope of the linear regression line 
    for each interval, defined by a sliding window of amplitude window_size_time 
    and step step_size_time

    Parameters
    ----------
    x : np.array
        time of acquisition of the signal y
    y : np.array
        signal whose derivative wants to be computed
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
    M : list
        list of floats, each value is m (slope) of the x y values of the corresponding sliding window
    Q : list
        list of floats, each value is q (offset) of the x y values of the corresponding sliding window
    R : list
        list of array, each array contains the values of the residuals of the 
        x y values of the corresponding sliding window
    '''
    X, Y, xc = sliding_window.sliding_window_time_variable_freq(x, y, window_size_time, step_size_time)

    M = []
    Q = []
    R = []
    for this_x, this_y in zip(X,Y):
        m, q, r = regressions.linear_regression(this_x, this_y)
        M.append(m)
        Q.append(q)
        R.append(r)
    M = np.array(M)
    Q = np.array(Q)
    return X, Y, xc, M, Q, R

def compute_der_diff(x, y, add_in = 'tail'):
    '''
    Compute the derivative of y computing the differences, which means:
    (y[i+1]-y[i])/(x[i+1]-x[i])

    Parameters
    ----------
    x : np.array
        time of acquisition of the signal y
    y : np.array
        signal whose derivative wants to be computed
    add_in : str, optional
        since computing the differences implies a value is removed, it is possible to:
        - add a value in tail or in head of dy, keeping x the same
        - compute new x as the mean point between each couple of consecutive samples
        by default 'tail'

    Returns
    -------
     x : np.array
        time in which the derivative dy is computed
        is same of input x if add_in == 'tail' or add_in == 'head'
        is equal to the mean of each paired value if add_in == 'center'
    dy : np.array
        derivative of y over x
    '''    

    dy = np.diff(y) / np.diff(x)
    if add_in == 'tail':
        dy = operate.add_in_tail(dy)
    if add_in == 'head':
        dy = operate.add_in_head(dy)
    if add_in == 'center':
        x = np.mean((x[0:-1], x[1:]), axis = 0)

    return x, dy