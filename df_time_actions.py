import pandas as pd
import datetime
import numpy as np

def convert_timestring_to_seconds(string, fmt = '%M:%S.%f'):
    pt = datetime.datetime.strptime(string, fmt)
    return pt.microsecond/10**6 + pt.second + pt.minute*60 + pt.hour*3600

def df_convert_timestring_to_seconds(df, time_cols, fmt = '%M:%S.%f'):
    '''
    Converts all the columns of df listed in time_cols from the format 
    declared with fmt to seconds.microseconds

    Parameters
    ----------
    df : pandas df
        pandas dataframe whose columns needs to be converted.
    time_cols : list of strings
        name of the columns whose values needs to be converted from timestring to seconds.
    fmt : string, optional
        format of conversion from timestring to seconds. The default is '%M:%S.%f'.

    Returns
    -------
    df : pandas df
        same as input but with time_cols modified.

    '''
    df_copy = df.copy()
    for col in list(df_copy):
        if col in time_cols:
            for i in df_copy.index:
                df_copy.loc[i,col] = convert_timestring_to_seconds(df_copy.loc[i,col],fmt) 
    return df_copy


def from_TIMES_to_ACTION01_for_each_time(time_df, actions_df, time_col = 'time', 
                                         actions_col = 'action', start_time_col = 'start_time', 
                                         end_time_col = 'end_time'):
    '''
    Given two dataframes:
        time_df, contains a column with all the time values, as declared in time_col
    actions_df, contains 3 columns: 
        action: the name of the action of each row, as declared in actions_col 
        start_time: the start time of each row, as declared in start_time_col
        end_time: the end time of each row, as declared in end_time_col
            
    creates a new dataframe with the time_col from time_df and a column for each action.
    for every row, each action can be 0 or 1.
    0: there is no row in action_df in which the time corresponding to that row 
    is between a start_time and an end_time of that action
    1: there is at least one row in action_df in which the time corresponding to that row 
    is between a start_time and an end_time of that action

    Parameters
    ----------
    time_df : pandas df
        contains the column with all the time instants
    actions_df : pandas df
        three columns "action", "start_time", "end_time"
    timestamp_col : string, optional
        name of the column in time_df where getting the time values. The default is 'time'.
    actions_col : TYPE, optional
        name of the column in actions_df the action names. The default is 'action'.
    start_time_col : TYPE, optional
        name of the column in actions_df the start time values. The default is 'start_time'.
    end_time_col : TYPE, optional
        name of the column in actions_df the end time values. The default is 'end_time'.

    Returns
    -------
    df : pandas df
        DESCRIPTION.

    '''
    # Create the new DataFrame with time values
    df = pd.DataFrame({time_col: time_df[time_col].values})

    # Get unique actions and initialize columns with 0s
    unique_actions = actions_df[actions_col].unique()
    df = df.assign(**{action: 0 for action in unique_actions})

    # Convert time column to a NumPy array for faster operations
    time_values = df[time_col].values

    # Process actions efficiently
    for _, row in actions_df.iterrows():
        action = row[actions_col]
        mask = (time_values >= row[start_time_col]) & (time_values <= row[end_time_col])
        df.loc[mask, action] = 1

    return df

def from__ACTION01_to_TIMES_for_each_time():
    #TODO
    pass

def find_transition_time(array, time, timeFlag='middle'):
    '''
    Given an array of states and the relative time, returns a dataframe 
    containing three columns:
        - initial state
        - final state
        - time of transition, that can be computed
            - "last" as the time of the last element of initial state
            - "first" as the time of the first element of final state
            - "middle" as the average between the two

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

def between_intervals(t, tstart, tstop, falseValue = 0, trueValue = 1):
    t = np.array(t)
    tstart = np.array(tstart)
    tstop = np.array(tstop)
    output = [falseValue] * len(t)  # Initialize output array with zeros
    for start, stop in zip(tstart, tstop):
        for i in range(len(t)):
            if start <= t[i] <= stop:
                output[i] = trueValue   
    output = np.array(output)             
    return output