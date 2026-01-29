import numpy as np

def find_zero_crossings(y, x = None, mode = 'all', time_mode = 'middle'):
    """
    Finds the indexes of zero crossings in the input array.

    Parameters:
        y (list or np.ndarray): Input array.

    Returns:
        list: A list of indexes where zero crossings occur.
    """
    # Ensure the input is a numpy array
    y = np.asarray(y)

    # Find where the sign of the array changes
    if mode == 'all':
        zero_crossings_i = np.where(np.diff(np.sign(y)) != 0)[0]
    if mode == 'pos_to_neg':
        zero_crossings_i = np.where(np.diff(np.sign(y)) < 0)[0]
    if mode == 'neg_to_pos':
        zero_crossings_i = np.where(np.diff(np.sign(y)) > 0)[0]

    if not np.array_equal(0, x):
        if time_mode == 'middle':
            zero_crossings_x = (x[zero_crossings_i]+x[zero_crossings_i+1])/2
        if time_mode == 'before':
            zero_crossings_x = x[zero_crossings_i]
        if time_mode == 'after':
            zero_crossings_x = x[zero_crossings_i+1]
            
    else:
        zero_crossings_x = None

    if time_mode == 'middle':
        zero_crossings_y = (y[zero_crossings_i]+y[zero_crossings_i+1])/2
        zero_crossings_i = zero_crossings_i + 0.5
    if time_mode == 'before':
        zero_crossings_y = y[zero_crossings_i]
        # keep zero_crossings_i as it is
    if time_mode == 'after':
        zero_crossings_y = y[zero_crossings_i+1]
        zero_crossings_i = zero_crossings_i + 1
    return zero_crossings_y, zero_crossings_x, zero_crossings_i


def find_max_below_value(array, value):
    """
    Finds the maximum value in the array that is less than the given value.

    Parameters:
        array (list or np.ndarray): Input array.
        value (float): The threshold value.

    Returns:
        float or None: The maximum value below the given value, or None if no such value exists.
    """
    # Ensure the input is a numpy array
    array = np.asarray(array)

    # Filter values below the given value
    filtered_values = array[array < value]

    # Return the maximum value or None if the filtered array is empty
    return np.max(filtered_values) if filtered_values.size > 0 else None

def find_min_above_value(array, value):
    """
    Finds the minimum value in the array that is greater than the given value.

    Parameters:
        array (list or np.ndarray): Input array.
        value (float): The threshold value.

    Returns:
        float or None: The minimum value above the given value, or None if no such value exists.
    """
    # Ensure the input is a numpy array
    array = np.asarray(array)

    # Filter values above the given value
    filtered_values = array[array > value]

    # Return the minimum value or None if the filtered array is empty
    return np.min(filtered_values) if filtered_values.size > 0 else None