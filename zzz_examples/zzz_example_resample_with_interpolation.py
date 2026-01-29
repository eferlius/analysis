import numpy as np


import os
import sys
sys.path.insert(1, os.path.split(os.path.split(os.getcwd())[0])[0])
sys.path.insert(2, os.path.split(os.getcwd())[0])
import analysis

x = np.arange(0,10,0.1)
y = np.sin(x)

# y_, x_, f_interp = analysis.operate.resample_with_interp(y, x = 0.1, x_interp = 0.01, param_interp = 'time step')
y_, x_, f_interp = analysis.operate.resample_with_interp(y, x_input = 0.1, param_input = 'time step', x_interp = 0.01, param_interp = 'time step')
print('before interpolation was {} samples, after is {} samples'.format(len(y), len(y_)))

# y_, x_, f_interp = analysis.operate.resample_with_interp(y, x_input = 0.1, param_input = 'time step', x_interp = 100, param_interp = 'frequency')
# print('before interpolation was {} samples, after is {} samples'.format(len(y), len(y_)))

# y_, x_, f_interp = analysis.operate.resample_with_interp(y, x_input = 0.1, param_input = 'time step', x_interp = [1,2,3,3.5,4], param_interp = 'time array')
# print('before interpolation was {} samples, after is {} samples'.format(len(y), len(y_)))




