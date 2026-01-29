import scipy
import numpy as np
from . import _plots_

def compute_delay(y_ref, y_shifted, show = False, mainTitle = ''):
    """
    Computes the time delay between two signals using cross-correlation.
    The delay returned is the value that should be ADDED to the time array of
    y_shifted to make them superimpose.
    
    If delay > 0:
    y_shifted started to be recorded AFTER y_ref.
    y_shifted happens earlier in its time array.
    To align y_shifted to y_ref, shift it right (->) by adding |delay| to its time array.

    If delay < 0:
    y_shifted started to be recorded BEFORE y_ref.
    y_shifted happens later in its time array.
    To align y_shifted to y_ref, shift it left (<-) by subtracting |delay| from its time array.
    
    If delay = 0:
    y_shifted and y_ref are already aligned.

    If delay_ini < delay_fin:
    y_shifted is shrinking in time with respect to y_ref.
    To align y_shifted to y_ref, expand the time array by multiplying it by k < 1.

    If delay_ini > delay_fin:
    y_shifted is expanding in time with respect to y_ref.
    To align y_shifted to y_ref, shrink the time array by multiplying it by k > 1.

    If delay_ini = delay_fin:
    y_shifted is not changing in time with respect to y_ref.
    
    Parameters:
    -----------
    y_ref : array-like
        The reference signal.
    y_shifted : array-like
        The signal that may be delayed with respect to `y_ref`.
    show : bool, optional
        If True, plots the original signals, the cross-correlation, and the aligned signals.
    mainTitle : str, optional
        Title for the plots if `show` is True.
    
    Returns:
    --------
    delay : int
        The estimated delay (in samples) of `y_shifted` with respect to `y_ref`.
        If delay > 0, 
            - y_shifted started to be recorded AFTER than y_ref
            - y_shifted happens earlier in its time array
            - to align y_shifted, you should shift right (->) adding delay to its time array 
        If delay < 0, 
            - y_shifted started to be recorded BEFORE than y_ref
            - y_shifted happens later in its time array
            - to align y_shifted, you should shift left (<-) subtracting delay to its time array
    corr : numpy.ndarray
        The computed cross-correlation values.
    lags : numpy.ndarray
        The corresponding lag values for the cross-correlation.
    
    Notes:
    ------
    If delay > 0, 
    - y_shifted started to be recorded AFTER than y_ref
    - y_shifted happens earlier in its time array
    - to align y_shifted, you should shift right (->) adding delay to its time array 
    If delay < 0, 
    - y_shifted started to be recorded BEFORE than y_ref
    - y_shifted happens later in its time array
    - to align y_shifted, you should shift left (<-) subtracting delay to its time array
    
    Example Usage:
    --------------
    >>> import numpy as np
    >>> import scipy.signal
    >>> y_ref = np.sin(np.linspace(0, 10, 100))
    >>> y_shifted = np.roll(y_ref, 5)  # Shift the signal by 5 samples
    >>> delay, corr, lags = compute_delay(y_ref, y_shifted)
    >>> print(f"Estimated Delay: {delay} samples")

    Example Shrinking/Expanding:
    ----------------------------
    delay_avg_s_corrected = (delay_ini_s_corrected + delay_fin_s_corrected)/2
    # compute k shkrinking factor
    k = 1 - ((delay_fin_s_corrected - delay_ini_s_corrected) / ((start_fin_obs_ref + stop_fin_obs_ref)/2 - (start_ini_obs_ref + stop_ini_obs_ref)/2))

    # compute center
    center_ini_ref = (start_ini_obs_ref + stop_ini_obs_ref) / 2
    center_fin_ref = (start_fin_obs_ref + stop_fin_obs_ref) / 2
    center_ref = (center_ini_ref + center_fin_ref) / 2
    center = center_ref

    # correct time array of x_shift with delay
    x_shift_delay = x_shift + delay_avg_s_corrected
    # correct time array of x_shift with k
    x_shift_corr_k = (x_shift - center) / k + center
    # first correct time array of x_shift with delay and then with k
    x_shift_delay_corr_k = (x_shift_delay - center) / k + center
    """
    x_ref = np.arange(0,len(y_ref), 1)
    x_shifted = np.arange(0,len(y_shifted), 1)

    # compute correlation
    corr = scipy.signal.correlate(y_ref, y_shifted)
    lags = scipy.signal.correlation_lags(len(y_ref), len(y_shifted))
    # where there is max correlation
    index = np.argmax(corr)
    
    delay = lags[index]
    
    if show:
        _plots_.plts([[x_ref, x_shifted], [lags], [x_ref, x_shifted+delay]],
                              [[y_ref-0.1, y_shifted+0.1], [corr], [y_ref-0.1, y_shifted+0.1]], 
                              ncols = 1, mainTitle = mainTitle,
                              listTitles=['not synced signals', 
                                          'x-correlation, max if delay = {} samples'.format(delay), 
                                          'synced signals'])
    return delay, corr, lags