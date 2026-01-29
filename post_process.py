import numpy as np
import pandas as pd
from . import operate

def remove_status_shorter_than_min_win_01(status, time, min_win):
    """
    Removes transitions in a binary status signal that are shorter than a minimum window duration.
    
    This function identifies start and stop times of status transitions (0 to 1 and 1 to 0) and removes
    transitions that are shorter than the specified minimum window. Isolated or short-duration status changes
    are eliminated by merging or removing them entirely.
    
    Parameters
    ----------
    status : array-like
        Binary status signal containing 0s and 1s representing different states.
    time : array-like
        Time array corresponding to the status signal, must have same length as status.
    min_win : float
        Minimum window duration threshold. Transitions shorter than this value are removed.
    
    Returns
    -------
    tuple of ndarray
        - starts : ndarray
            Time values where status transitions from 0 to 1.
        - stops : ndarray
            Time values where status transitions from 1 to 0.
        - new_status : ndarray
            Cleaned binary status signal with short transitions removed.
    """
    #if the signal is made of only 0
    if sum(status) < 1:
        new_status = status
        starts = []
        stops = []
        new_status = [0] * len(status)
        for i in range(len(starts)):
            new_status[np.where(time == starts[i])[0][0]:np.where(time == stops[i])[0][0]] = [1] * (np.where(time == stops[i])[0][0]-np.where(time == starts[i])[0][0])
    else:
        starts = [time[i] for i in range(1, len(status)) if status[i]==1 and status[i-1]==0]
        stops = [time[i] for i in range(1, len(status)) if status[i]==0 and status[i-1]==1]
        # if the signal starts with 1 and goes down just once
        if starts == []:
            new_status = [1] * len(status)
            new_status[np.where(time == stops)[0][0]:] = [0] * (len(new_status) - np.where(time == stops)[0][0])
        # if the signal starts with 0 and goes up just once
        if stops == []:
            new_status = [0] * len(status)
            new_status[np.where(time == starts)[0][0]:] = [1] * (len(new_status) - np.where(time == starts)[0][0])
        if starts != [] and stops != []:
            if starts[0] > stops[0]:
                starts = [time[0]] + starts
            if len(starts) > len(stops):
                stops = stops + [time[-1]]
            stops = stops[:len(starts)]
            # check if the signal has only one transition
            if len(stops) != 1:
                minUp, minDown, idxUp, idxDown, maxUp, maxDown = get_duration_time(starts, stops)
                # check if all the transition up or down are less than min_win
                if min(maxUp,maxDown) < min_win:
                    if maxUp < maxDown:
                        new_status = [0] * len(status)
                    else:
                        new_status = [1] * len(status)
                else:
                    while min(minUp, minDown) < min_win:
                        if minUp < minDown:
                            # print('removing start {} stop {}'.format(starts[idxUp], stops[idxUp]))
                            starts = np.delete(starts, idxUp)
                            stops = np.delete(stops, idxUp)
                        else:
                            # print('sub {} with {} and remove start {} stop {}'.format( stops[idxDown],  stops[idxDown+1], starts[idxDown+1], stops[idxDown+1]))
                            stops[idxDown] = stops[idxDown+1]
                            starts = np.delete(starts, idxDown+1)
                            stops = np.delete(stops, idxDown+1)
                        if len(stops) != 1:
                            minUp, minDown, idxUp, idxDown, _, _= get_duration_time(starts, stops)
                        else:
                            break
                    new_status = [0] * len(status)
                    for i in range(len(starts)):
                        new_status[np.where(time == starts[i])[0][0]:np.where(time == stops[i])[0][0]] = [1] * (np.where(time == stops[i])[0][0]-np.where(time == starts[i])[0][0])
            else:
                # check if the singular transition is wider than min_win
                if stops[0] - starts[0] < min_win:
                   new_status = [0] * len(status)
                else:
                    new_status = [0] * len(status)
                    for i in range(len(starts)):
                        new_status[np.where(time == starts[i])[0][0]:np.where(time == stops[i])[0][0]] = [1] * (np.where(time == stops[i])[0][0]-np.where(time == starts[i])[0][0])
                
    return np.array(starts), np.array(stops), np.array(new_status)

def get_duration_time(starts, stops):
    """
    Calculates duration statistics for transitions between start and stop times.
    
    Computes the duration of 'up' periods (from start to stop) and 'down' periods (from stop to next start),
    then identifies the minimum and maximum durations along with their indices.
    
    Parameters
    ----------
    starts : array-like
        Array of start times for transitions.
    stops : array-like
        Array of stop times for transitions.
    
    Returns
    -------
    tuple
        - minUp : float
            Minimum duration of an 'up' period (stop - start).
        - minDown : float
            Minimum duration of a 'down' period (next_start - stop).
        - idxUp : int
            Index of the minimum 'up' duration.
        - idxDown : int
            Index of the minimum 'down' duration.
        - maxUp : float
            Maximum duration of an 'up' period.
        - maxDown : float
            Maximum duration of a 'down' period.
    """
    lenUp = [(stops[i] - starts[i]) for i in range(len(starts))]
    lenDown = [(starts[i+1] - stops[i]) for i in range(len(starts)-1)]
    minUp = min(lenUp)
    minDown = min(lenDown)
    maxDown = max(lenDown)
    maxUp = max(lenUp)
    idxUp = lenUp.index(minUp)
    idxDown = lenDown.index(minDown)
    return minUp, minDown, idxUp, idxDown, maxUp, maxDown

def remove_status_shorter_than_min_win_01_with_nan(signal01, time, min_win = 0.05, threshold = 0.5):
    """
    Removes short transitions in a noisy signal containing NaN values and continuous values.
    
    This function handles continuous signals with missing values by interpolating NaNs, thresholding
    the signal to binary (0s and 1s), and then removing transitions shorter than the minimum window.
    Useful for processing noisy sensor data with missing measurements.
    
    Parameters
    ----------
    signal01 : array-like
        Input signal with continuous values and possible NaN entries.
    time : array-like
        Time array corresponding to the signal, must have same length as signal01.
    min_win : float, optional
        Minimum window duration threshold for transitions. Default is 0.05.
    threshold : float, optional
        Threshold value for binarizing the signal. Values >= threshold become 1, others become 0. Default is 0.5.
    
    Returns
    -------
    tuple of ndarray
        - starts : ndarray
            Time values where signal transitions from 0 to 1.
        - stops : ndarray
            Time values where signal transitions from 1 to 0.
        - signal01_without_nans_without_oscillations : ndarray
            Cleaned binary signal with NaNs interpolated, thresholded, and short transitions removed.
    """
    signal01_without_nans = operate.fill_nan_with_interp(signal01, time)

    signal01_without_nans[signal01_without_nans>=threshold] = 1
    signal01_without_nans[signal01_without_nans<threshold] = 0
    starts, stops, signal01_without_nans_without_oscillations = remove_status_shorter_than_min_win_01(signal01_without_nans, time, min_win)
    
    return np.array(starts), np.array(stops), np.array(signal01_without_nans_without_oscillations)

# todo
# # fix last element
# # fix single transition
# import sys
# import numpy as np
# sys.path.insert(1, r'G:\My Drive\python projects\basic v0')
# import basic_plot
# sys.path.insert(2, r'G:\My Drive\python projects')
# import analysis

# signal = np.array([1,1,1,1,1,1,1,0,0,0,0,1,0,1,1,0,0,0,0,0,0,0,0,0,0,0,0,1,1,1,1,0,1,1])
# signal = np.array([0,0,0,0,0,0,0,0,0,0,0,0,0,1,1,1,1,1,1,1,1])
# signal = np.array([0,0,0,0,0,0,0,0,0,0,0,1,0,1,1,1,1,1,1,1,1])
# signal = np.array([0,0,0,0,0,0,0,0,0,0,0,0,0,1,1,1,1,1,1,1,0])
# signal = np.array([0,0,0,0,1,1,1,1,1,0,0,1,1,1,1,1,1,1,0,1,1])
# signal = np.array([0,0,0,0,1,1,1,1,1,2,2,2,2,3,3,3,3,3,3,3,3,3,3])
# # signal = np.array([1,1,1,1,1,1,0,0,1,0,1,0,0,0,0,0,0,1,0,0,0,0])
# time = np.arange(0,len(signal))

# starts, stops, out = analysis.post_process.filter_events_time(signal, time, 2)

# basic_plot.plots.plts([[time]*2], [[signal, np.array(out) + 0.1]])


def get_df_transition_time(array, time, timeFlag='middle'):
    '''
    Given an array of states and the relative time, returns a dataframe 
    containing three columns:
        - initial state
        - final state
        - time of transition, that can be computed
            - as the time of the last element of initial state
            - as the time of the first element of final state
            - as the avergage between the two

    Parameters
    ----------
    array : array or list
        contains the state.
    time : array or list
        time array.
    timeFlag : list, optional
        how to compute the transition time. The default is 'middle'.

    Returns
    -------
    df : pandas dataframe
    three columns:
        - initial state
        - final state
        - time of transition, that can be computed
            - as the time of the last element of initial state
            - as the time of the first element of final state
            - as the avergage between the two

    '''
    assert len(array) == len(time), f"array and time have different length: len(array) = {len(array)}, len(time) = {len(time)}"
    assert timeFlag in ['last', 'first', 'middle']
    startState = []
    endState = []
    transitionTime = []
    difference = np.diff(array)
    for i in range(len(difference)):
        if difference[i] != 0:
            startState.append(array[i])
            endState.append(array[i + 1])
            if timeFlag == 'last':
                transitionTime.append((time[i]))
            if timeFlag == 'first':
                transitionTime.append((time[i + 1]))
            if timeFlag == 'middle':
                transitionTime.append((time[i] + time[i + 1]) / 2)
    df = pd.DataFrame(list(zip(startState, endState, transitionTime)), columns=['startState', 'endState', 'time'])
    return df

def find_closest_index(lst_or_array, target):
    """
    Finds the index of the element closest to a target value in an array.
    
    Parameters
    ----------
    lst_or_array : array-like
        Input array or list to search in.
    target : float
        Target value to find the closest match for.
    
    Returns
    -------
    int
        Index of the element in lst_or_array that is closest to target.
    """
    arr = np.array(lst_or_array)  
    return np.argmin(np.abs(arr - target))

def get_min_difference(lst_or_array, target):
    """
    Computes the difference between a target value and the closest element in an array.
    
    Parameters
    ----------
    lst_or_array : array-like
        Input array or list to search in.
    target : float
        Target value to compute difference from.
    
    Returns
    -------
    float
        Difference between the closest element and target (closest_element - target).
    """
    return lst_or_array[find_closest_index(lst_or_array, target)] - target

def closest_difference_between_arrays(lst_or_arr0, lst_or_arr1):
    '''
    For every element of arr0, returns the difference with the closest value contained in arr1

    Difference is computed arr0 - arr1

    Parameters
    ----------
    arr0 : np.array or list
        array containing values 
    arr1 : np.array or list
        array containing values that should be subtracted from arr0

    Returns
    -------
    min_diffs
        array of the same length of arr0
    ''' 
    arr0 = np.array(lst_or_arr0)   
    arr1 = np.array(lst_or_arr1)  

    arr1_sorted = np.sort(arr1)
    closest_indices = np.searchsorted(arr1_sorted, arr0)
    closest_indices = np.clip(closest_indices, 1, len(arr1_sorted) - 1)
    left_diffs = arr0 - arr1_sorted[closest_indices - 1]
    right_diffs = arr1_sorted[closest_indices] - arr0
    min_diffs = np.where(left_diffs < right_diffs, left_diffs, -right_diffs)
    return min_diffs

def remove_n_largest_abs(arr, n):
    """
    Removes the N elements with the largest absolute values from an array.
    
    Parameters
    ----------
    arr : array-like
        Input array to process.
    n : int
        Number of elements with largest absolute values to remove. If n <= 0, returns original array.
    
    Returns
    -------
    tuple
        - remaining_values : list
            Array with N largest absolute values removed.
        - largest_indexes : list
            Indices of the removed elements in the original array.
    """
    if n <= 0:
        return arr, []
    # Create a list of tuples (abs_value, original_index)
    abs_value_index_pairs = [(abs(val), idx) for idx, val in enumerate(arr)]
    # Sort the list in descending order of absolute values
    abs_value_index_pairs.sort(reverse=True, key=lambda x: x[0])
    # Get the N largest absolute value elements along with their original indexes
    largest_abs_value_index_pairs = abs_value_index_pairs[:n]
    # Extract the indexes of the largest values
    largest_indexes = [pair[1] for pair in largest_abs_value_index_pairs]
    # Create a new array without the N largest absolute values
    remaining_values = [val for idx, val in enumerate(arr) if idx not in largest_indexes]
    
    return remaining_values, largest_indexes

def remove_elements_at_indexes(input_list, indexes_to_remove):
    """
    Removes elements at specified indices from a list.
    
    Parameters
    ----------
    input_list : list
        Input list to remove elements from.
    indexes_to_remove : list or set
        Indices of elements to remove.
    
    Returns
    -------
    list
        New list with elements at specified indices removed.
    """
    # Use a list comprehension to filter out elements at specified indexes
    result = [element for index, element in enumerate(input_list) if index not in indexes_to_remove]
    return result

def align_starts_stops(starts, stops):
    """
    Aligns start and stop time arrays by removing mismatched boundary elements.
    
    Ensures that start times are always before corresponding stop times by removing:
    - The first stop if it occurs before the first start
    - The last start if it occurs after the last stop
    
    Parameters
    ----------
    starts : array-like
        Array of start times.
    stops : array-like
        Array of stop times.
    
    Returns
    -------
    tuple of list
        - starts : list
            Adjusted start times.
        - stops : list
            Adjusted stop times.
    
    Raises
    ------
    AssertionError
        If the resulting starts and stops arrays have different lengths.
    """
    starts = starts[:]
    stops = stops[:]
    if stops[0] < starts[0]:
        stops = remove_elements_at_indexes(stops, [0])
    if starts[-1] > stops[-1]:
        starts = remove_elements_at_indexes(starts, [len(starts)-1])
    assert len(starts) == len(stops), "starts and stop have different lengths"
    return starts, stops
        
def compare_durations_using_centres(startContact_gt, stopContact_gt, startContact_pr, stopContact_pr):
    """
    Compares predicted contact durations with ground truth using interval centers for matching.
    
    Matches predicted (PR) contacts with ground truth (GT) contacts by finding the GT interval
    that contains each PR interval's center point. Computes duration differences and returns
    matched pairs along with unmatched PR contacts filtered out.
    
    Parameters
    ----------
    startContact_gt : array-like
        Start times of ground truth contact intervals.
    stopContact_gt : array-like
        Stop times of ground truth contact intervals.
    startContact_pr : array-like
        Start times of predicted contact intervals.
    stopContact_pr : array-like
        Stop times of predicted contact intervals.
    
    Returns
    -------
    tuple of list
        - durations_diff : list
            Duration differences (PR duration - GT duration) for matched contacts.
        - corresponding_starts_gt : list
            Ground truth start times for matched contacts.
        - corresponding_stops_gt : list
            Ground truth stop times for matched contacts.
        - startContact_pr_used : ndarray
            Filtered PR start times (only matched contacts).
        - stopContact_pr_used : ndarray
            Filtered PR stop times (only matched contacts).
    """
    startContact_pr, stopContact_pr = align_starts_stops(startContact_pr, stopContact_pr)
    startContact_pr = np.array(startContact_pr)
    stopContact_pr = np.array(stopContact_pr)
    durations_pr = stopContact_pr - startContact_pr
    centers_of_durations_pr = (stopContact_pr + startContact_pr)/2
    
    corresponding_starts_gt = []
    corresponding_stops_gt = []
    corresponding_durations_gt = []
    durations_diff = []
    indexes_to_remove = [] # if duplicate pr contact inside same gt contact
    for i in range(len(durations_pr)):
        try:
            start_gt = startContact_gt[np.where(startContact_gt<centers_of_durations_pr[i])[0][-1]]
            stop_gt = stopContact_gt[np.where(stopContact_gt>centers_of_durations_pr[i])[0][0]]
            if corresponding_starts_gt != []:
                if start_gt == corresponding_starts_gt[-1]:
                    raise Exception("found duplicate corresponding start")
                elif stop_gt == corresponding_stops_gt[-1]:
                    raise Exception("found duplicate corresponding stop")
            
            corresponding_starts_gt.append(start_gt)
            corresponding_stops_gt.append(stop_gt)
            corresponding_duration_gt = stop_gt - start_gt
            corresponding_durations_gt.append(corresponding_duration_gt)
            durations_diff.append(durations_pr[i] - corresponding_duration_gt)
        except Exception:
            indexes_to_remove.append(i)
        except: 
            pass

    startContact_pr_used = remove_elements_at_indexes(startContact_pr, indexes_to_remove) 
    stopContact_pr_used = remove_elements_at_indexes(stopContact_pr, indexes_to_remove) 
    return durations_diff, corresponding_starts_gt, corresponding_stops_gt, startContact_pr_used, stopContact_pr_used

def bisection(array, value):
    """
    Performs binary search (bisection) to find the position where a value fits in a sorted array.
    
    Returns the index of the largest element that is less than or equal to the target value.
    Edge cases return -1 if value is smaller than all array elements, or n if larger than all.
    
    Parameters
    ----------
    array : array-like
        Sorted array to search in.
    value : float
        Value to search for.
    
    Returns
    -------
    int
        Index of the element <= value. Returns -1 if value < array[0], or len(array) if value > array[-1].
    """
    n = len(array)
    if (value < array[0]):
        return -1
    elif (value > array[n - 1]):
        return n
    jl = 0  # Initialize lower
    ju = n - 1  # and upper limits.
    while (ju - jl > 1):  # If we are not yet done,
        jm = (ju + jl) >> 1  # compute a integer midpoint with a bitshift
        if (value >= array[jm]):
            jl = jm  # replace lower limit
        else:
            ju = jm  # replace upper limit
        # Repeat until the test condition is satisfied.
    if (value == array[0]):  # edge cases at bottom
        return 0
    elif (value == array[n - 1]):  # and top
        return n - 1
    else:
        return jl
    
def closest_value_array(array, value):
    """
    Finds the value in a sorted array that is closest to a target value.
    
    Uses binary search to efficiently locate the closest match in a sorted array.
    
    Parameters
    ----------
    array : array-like
        Sorted array to search in.
    value : float
        Target value to find the closest match for.
    
    Returns
    -------
    tuple
        - closest : float
            The value in array that is closest to the target value.
        - arr_index : int
            Index of the closest value in array.
        - bis_index : int
            Index from the bisection search (may differ from arr_index at boundaries).
    """
    bis_index = bisection(array, value)
    
    if bis_index == -1:
        arr_index = 0        
    elif bis_index == len(array):
        arr_index = len(array)-1
    elif bis_index == len(array)-1:
        arr_index = len(array)-1
    else:
        if np.abs(array[bis_index] - value) < np.abs(array[bis_index+1] - value):
            arr_index = bis_index
        else:
            arr_index = bis_index+1
        
    return array[arr_index], arr_index, bis_index
            

def closest_value_arrays(array1, array2):
    '''
    For every element of array1, find the closest element of array2
    
    Parameters
    ----------
    array1 : array-like
        Array containing values to match
    array2 : array-like
        Array containing values to search in

    Returns
    -------
    array2_closest_to_arr1 : list
        List of closest values from array2 for each element in array1
    indexes : list
        List of indices in array2 of the closest values
    ''' 
    array2_closest_to_arr1 = []
    indexes = []
    for value in array1:
        closest, arr_index, bis_index = closest_value_array(array2, value)
        array2_closest_to_arr1.append(closest)
        indexes.append(arr_index)
        # if arr_index == 70:
        #     debug = True
    return array2_closest_to_arr1, indexes

def compare_durations_using_min_distance(startContact_gt, stopContact_gt, startContact_pr, stopContact_pr):
    """
    Compares predicted contact durations with ground truth using minimum distance matching.
    
    Matches predicted (PR) contacts with ground truth (GT) contacts by finding the closest
    GT start and stop times to each PR contact's start and stop times. Computes duration
    differences and returns matched pairs with unmatched PR contacts filtered out.
    
    Parameters
    ----------
    startContact_gt : array-like
        Start times of ground truth contact intervals.
    stopContact_gt : array-like
        Stop times of ground truth contact intervals.
    startContact_pr : array-like
        Start times of predicted contact intervals.
    stopContact_pr : array-like
        Stop times of predicted contact intervals.
    
    Returns
    -------
    tuple of list
        - durations_diff : list
            Duration differences (PR duration - GT duration) for matched contacts.
        - corresponding_starts_gt : list
            Ground truth start times for matched contacts.
        - corresponding_stops_gt : list
            Ground truth stop times for matched contacts.
        - startContact_pr_used : ndarray
            Filtered PR start times (only matched contacts).
        - stopContact_pr_used : ndarray
            Filtered PR stop times (only matched contacts).
    """
    startContact_pr, stopContact_pr = align_starts_stops(startContact_pr, stopContact_pr)
    startContact_pr = np.array(startContact_pr)
    stopContact_pr = np.array(stopContact_pr)
    durations_pr = stopContact_pr - startContact_pr
    
    corresponding_starts_gt = []
    corresponding_stops_gt = []
    corresponding_durations_gt = []
    durations_diff = []
    indexes_to_remove = [] # if duplicate or contact inside same gt contact
    
    for i in range(len(durations_pr)):
        try:
            start_gt = closest_value_array(startContact_gt, startContact_pr[i])
            stop_gt = closest_value_array(stopContact_gt, stopContact_pr[i])
            if corresponding_starts_gt != []:
                if start_gt == corresponding_starts_gt[-1]:
                    raise Exception("found duplicate corresponding start")
                elif stop_gt == corresponding_stops_gt[-1]:
                    raise Exception("found duplicate corresponding stop")
            
            corresponding_starts_gt.append(start_gt)
            corresponding_stops_gt.append(stop_gt)
            corresponding_duration_gt = stop_gt - start_gt
            corresponding_durations_gt.append(corresponding_duration_gt)
            durations_diff.append(durations_pr[i] - corresponding_duration_gt)
        except Exception:
            indexes_to_remove.append(i)
        except: 
            pass

    startContact_pr_used = remove_elements_at_indexes(startContact_pr, indexes_to_remove) 
    stopContact_pr_used = remove_elements_at_indexes(stopContact_pr, indexes_to_remove) 
    return durations_diff, corresponding_starts_gt, corresponding_stops_gt, startContact_pr_used, stopContact_pr_used

def pair_starts_stops(starts_pr, stops_pr, starts_gt, stops_gt, 
                      parameter = 'centre'):
    """
    Pairs and aligns start-stop intervals between predicted and ground truth data.
    This function matches predicted (PR) start-stop intervals with ground truth (GT) 
    intervals by finding the closest corresponding GT intervals based on a specified 
    parameter. It removes mismatched PR intervals to ensure one-to-one correspondence.
    Parameters
    ----------
    starts_pr : list or array-like
        Start positions of predicted intervals.
    stops_pr : list or array-like
        Stop positions of predicted intervals.
    starts_gt : list or array-like
        Start positions of ground truth intervals.
    stops_gt : list or array-like
        Stop positions of ground truth intervals.
    parameter : str, optional
        Criterion for matching intervals. Options are:
        - 'centre' (default): Match based on interval centers
        - 'start': Match based on interval start positions
        - 'stop': Match based on interval stop positions
    Returns
    -------
    tuple of ndarray
        A tuple containing four arrays:
        - starts_pr : ndarray
            Filtered start positions of predicted intervals (after removing unmatched ones)
        - stops_pr : ndarray
            Filtered stop positions of predicted intervals (after removing unmatched ones)
        - starts_gt_closest_to_pr : ndarray
            Start positions of ground truth intervals closest to filtered predicted intervals
        - stops_gt_closest_to_pr : ndarray
            Stop positions of ground truth intervals closest to filtered predicted intervals
    Notes
    -----
    The function removes predicted intervals that have no good match in the ground truth
    data, ensuring the number of predicted intervals matches the number of ground truth
    intervals before returning the final pairing.
    """

    
    # print('PR: {}-{}, {}-{}'.format(starts_pr[0],stops_pr[0],starts_pr[-1],stops_pr[-1]))
    # print('GT: {}-{}, {}-{}'.format(starts_gt[0],stops_gt[0],starts_gt[-1],stops_gt[-1]))
    starts_pr = np.array(starts_pr[:])
    stops_pr = np.array(stops_pr[:])
    starts_gt = np.array(starts_gt[:])
    stops_gt = np.array(stops_gt[:])
    
    starts_pr, stops_pr = align_starts_stops(starts_pr, stops_pr)
    starts_gt, stops_gt = align_starts_stops(starts_gt, stops_gt)
    
    # print('PR: {}-{}, {}-{}'.format(starts_pr[0],stops_pr[0],starts_pr[-1],stops_pr[-1]))
    # print('GT: {}-{}, {}-{}'.format(starts_gt[0],stops_gt[0],starts_gt[-1],stops_gt[-1]))
    
    num_pr = len(starts_pr)
    num_gt = len(starts_gt)
    if parameter == 'centre':
        centres_pr = (np.array(starts_pr) + np.array(stops_pr))/2
        centres_gt = (np.array(starts_gt) + np.array(stops_gt))/2
        
        centres_gt_closest_to_pr, _ = closest_value_arrays(centres_pr, centres_gt)
        centres_diff = centres_pr - centres_gt_closest_to_pr
        _, indexes = remove_n_largest_abs(centres_diff, num_pr - num_gt)
        
    elif parameter == 'start':
        starts_gt_closest_to_pr, _ = closest_value_arrays(starts_pr, starts_gt)
        starts_diff = np.array(starts_pr) - np.array(starts_gt_closest_to_pr)
        _, indexes = remove_n_largest_abs(starts_diff, num_pr - num_gt)
        
    elif parameter == 'stop':
        stops_gt_closest_to_pr, _ = closest_value_arrays(stops_pr, stops_gt)
        stops_diff = np.array(stops_pr) - np.array(stops_gt_closest_to_pr)
        _, indexes = remove_n_largest_abs(stops_diff, num_pr - num_gt)
        
    starts_pr = remove_elements_at_indexes(starts_pr, indexes)
    stops_pr = remove_elements_at_indexes(stops_pr, indexes)
    starts_gt_closest_to_pr, _ = closest_value_arrays(starts_pr, starts_gt)
    stops_gt_closest_to_pr, _ = closest_value_arrays(stops_pr, stops_gt)
    
    # print('PR: {}-{}, {}-{}'.format(starts_pr[0],stops_pr[0],starts_pr[-1],stops_pr[-1]))
    # print('GT: {}-{}, {}-{}'.format(starts_gt_closest_to_pr[0],stops_gt_closest_to_pr[0],starts_gt_closest_to_pr[-1],stops_gt_closest_to_pr[-1]))
    
    return starts_pr, stops_pr, starts_gt_closest_to_pr, stops_gt_closest_to_pr

def match_starts_stops_unique(starts_pr, stops_pr, starts_gt, stops_gt, parameter='centre'):
    """
    Matches predicted and ground truth events ensuring one-to-one correspondence.
    
    This function pairs predicted (PR) start-stop intervals with ground truth (GT) intervals,
    ensuring that each GT event is matched to at most one PR event. PR events without a unique
    corresponding GT event are removed. Returns only the successfully matched event pairs.
    
    Parameters
    ----------
    starts_pr : array-like
        Start positions of predicted intervals.
    stops_pr : array-like
        Stop positions of predicted intervals.
    starts_gt : array-like
        Start positions of ground truth intervals.
    stops_gt : array-like
        Stop positions of ground truth intervals.
    parameter : str, optional
        Criterion for matching intervals. Options are:
        - 'centre' (default): Match based on interval centers
        - 'start': Match based on interval start positions
        - 'stop': Match based on interval stop positions
    
    Returns
    -------
    tuple of ndarray
        - starts_pr_matched : ndarray
            Start positions of matched predicted intervals.
        - stops_pr_matched : ndarray
            Stop positions of matched predicted intervals.
        - starts_gt_matched : ndarray
            Start positions of matched ground truth intervals.
        - stops_gt_matched : ndarray
            Stop positions of matched ground truth intervals.
    
    Notes
    -----
    This function enforces strict one-to-one matching. If multiple PR events match to the same
    GT event, only the closest match is retained and the others are discarded. This ensures
    no GT event is reused for multiple PR events.
    """
    starts_pr = np.array(starts_pr[:])
    stops_pr = np.array(stops_pr[:])
    starts_gt = np.array(starts_gt[:])
    stops_gt = np.array(stops_gt[:])
    
    # Align starts and stops
    starts_pr, stops_pr = align_starts_stops(starts_pr, stops_pr)
    starts_gt, stops_gt = align_starts_stops(starts_gt, stops_gt)
    
    # Calculate matching criterion for PR events
    if parameter == 'centre':
        centres_pr = (starts_pr + stops_pr) / 2
        centres_gt = (starts_gt + stops_gt) / 2
        reference_pr = centres_pr
        reference_gt = centres_gt
    elif parameter == 'start':
        reference_pr = starts_pr
        reference_gt = starts_gt
    elif parameter == 'stop':
        reference_pr = stops_pr
        reference_gt = stops_gt
    else:
        raise ValueError(f"parameter must be 'centre', 'start', or 'stop', got '{parameter}'")
    
    # Find closest GT for each PR
    matched_pr_indices = []
    matched_gt_indices = []
    used_gt_indices = set()
    
    # Create list of (pr_index, gt_index, distance) for all possible matches
    matches = []
    for i, ref_pr in enumerate(reference_pr):
        closest_gt_ref, gt_idx = closest_value_arrays([ref_pr], reference_gt)
        distance = abs(ref_pr - closest_gt_ref[0])
        matches.append((i, gt_idx[0], distance))
    
    # Sort by distance (closest matches first)
    matches.sort(key=lambda x: x[2])
    
    # Assign matches ensuring one-to-one correspondence
    for pr_idx, gt_idx, distance in matches:
        if gt_idx not in used_gt_indices:
            matched_pr_indices.append(pr_idx)
            matched_gt_indices.append(gt_idx)
            used_gt_indices.add(gt_idx)
    
    # Sort by PR index to maintain original order
    sorted_pairs = sorted(zip(matched_pr_indices, matched_gt_indices), key=lambda x: x[0])
    matched_pr_indices, matched_gt_indices = zip(*sorted_pairs) if sorted_pairs else ([], [])
    
    # Extract matched events
    starts_pr_matched = starts_pr[list(matched_pr_indices)] if matched_pr_indices else np.array([])
    stops_pr_matched = stops_pr[list(matched_pr_indices)] if matched_pr_indices else np.array([])
    starts_gt_matched = starts_gt[list(matched_gt_indices)] if matched_gt_indices else np.array([])
    stops_gt_matched = stops_gt[list(matched_gt_indices)] if matched_gt_indices else np.array([])
    
    return starts_pr_matched, stops_pr_matched, starts_gt_matched, stops_gt_matched