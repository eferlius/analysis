import numpy as np
import pandas as pd

def containsScalars(iterable):
    '''
    Checks if the iterable contains scalar or other iterables
    eg:
    iterable = [1,2,3] -> contains scalar
    iterable = [[1,2,3], [4,5,6]] -> contains list
    iterable = [[1,2,3]] -> contains list

    Parameters
    ----------
    iterable : list or array or other iterable
        you want to know if it contains scalar or iterables inside.

    Returns
    -------
    bool
        DESCRIPTION.

    '''
    # if the first element is a scalar
    if np.isscalar(iterable[0]):
        return True
    else: # could be a list of lists or list of other iterables
        return False

def iterablesInsideList(iterable):
    '''
    If the iterable has one dimension, puts it into a list
    iterable = [1,2,3] -> 1dim -> [[1,2,3]]
    iterable = [[1,2,3], [4,5,6]] -> contains list -> ok
    iterable = [[1,2,3]] -> contains list -> ok

    Parameters
    ----------
    iterable : list or array or other iterable
        you want to put it into a list if it's not already.

    Returns
    -------
    iterable inside the list
    '''
    if containsScalars(iterable):
        return [iterable]
    else: # it a nested list or other nested iterables
        return iterable

def makeList(maybeAList):
    if isinstance(maybeAList, list):
        return maybeAList
    else:
        forSureAList = [maybeAList]
        return forSureAList

def makeNpArray(maybeANpArray):
    if isinstance(maybeANpArray, np.array):
        return maybeANpArray
    else:
        forSureANpArray = np.array(maybeANpArray)
        return forSureANpArray

def toFloatNumpyArray(variable):
    '''
    given a variable, if possible, creates a numpy array of type float

    Parameters
    ----------
    variable : the possible ones are:
        - pd.core.series.Series (column of a pandas.core.frame.DataFrame)
        - pandas.core.frame.DataFrame
        - list
        variable to be converted in numpy array of float

    Returns
    -------
    variable : numpy.ndarray
        variable converted in numpy array
    flag : int
        gives information regarding the conversion:
            -  0 -> no need of conversion, simply astype("float")
            - +1 -> variable was a pandas.series
            - +2 -> varialbe was a pandas.Dataframe
            - +3 -> variable was a list
            - -1 -> variable was none of above and wasn't converted

    '''
    flag = 0
    if isinstance(variable, np.ndarray):
        variable = variable.astype("float")
    elif isinstance(variable, pd.core.series.Series):
        variable = variable.to_numpy()
        variable = variable.astype("float")
        flag = 1
    elif isinstance(variable, pd.core.frame.DataFrame):
        variable = variable.to_numpy() 
        variable = variable.astype("float")
        flag = 2
    elif isinstance(variable, list):
        variable = np.array(variable)
        variable = variable.astype("float")
        flag = 3
    else:
        flag = -1
        
    return variable, flag