import numpy as np
import matplotlib.pyplot as plt

import os
import sys
sys.path.insert(1, os.path.split(os.path.split(os.getcwd())[0])[0])
sys.path.insert(2, os.path.split(os.getcwd())[0])
import analysis

x = np.arange(0,10,0.1)
y = np.sin(x)

for mode in ['pos_to_neg', 'neg_to_pos', 'all']:
    for time_mode in ['before', 'middle', 'after']:
        zc_y, zc_x, zc_i = analysis.find_in_array.find_zero_crossings(y, x, mode = mode, time_mode = time_mode)

        analysis._plots_.plts([[x,zc_x]], [[y, zc_y]], 
                                listOfkwargs = [{}, {'marker': 'o', 'linewidth': 0}],
                                mainTitle = '{} {}, indexes: {}'.format(mode, time_mode, zc_i))
plt.show()