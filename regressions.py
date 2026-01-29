import numpy as np

def linear_regression(x,y):
    assert len(x) == len(y), f"x and y have different length"
    
    # removing nans
    indices = []
    indices = np.where(~np.isnan(y))[0]
    x = x[indices]
    y = y[indices]
    indices = np.where(~np.isnan(x))[0]
    x = x[indices]
    y = y[indices]
    
    if indices.size == 0:
        return np.nan, np.nan, np.nan
    
    num = np.sum((x-np.mean(x))*y)
    den = np.sum(np.multiply((x-np.mean(x)),(x-np.mean(x)))) 
    
    m = num/den
    q = np.mean(y) - m*np.mean(x)
    
    r = y - (m*x + q)
    return m, q, r