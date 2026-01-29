import numpy as np
import matplotlib.pyplot as plt

import os
import sys
sys.path.insert(1, os.path.split(os.path.split(os.getcwd())[0])[0])
sys.path.insert(2, os.path.split(os.getcwd())[0])
import analysis
NOISE = 0.5

x = np.arange(0,10,0.1)


y_1_0 = 1*analysis.operate.add_noise(x, amplitude = NOISE)+0

y_3_0 = 3*analysis.operate.add_noise(x, amplitude = NOISE)+0
y_3_2 = 3*analysis.operate.add_noise(x, amplitude = NOISE)+2
y_1_2 = 1*analysis.operate.add_noise(x, amplitude = NOISE)+2

for y in [y_1_0, y_3_0, y_3_2, y_1_2]:
    icc_fisher = analysis.statistical_indexes.intraclass_correlation_fisher(x,y)
    icc_pearson = analysis.statistical_indexes.intraclass_correlation_pearson(x,y)
    m, q, r = analysis.regressions.linear_regression(x,y)

    analysis._plots_.plts([[x, [-5,20], x]],[[y, [-5,20], m*x+q]], 
                        listOfkwargs = [{'linewidth': 0},{}, {'markersize':0}],
                        listXlim = [[0,10]], listYlim = [[0,10]],
                        listLegLabels = ['points', 'y = x', 'regression line'],
                        mainTitle = 'Fisher: {:0.2f}\nPearson: {:0.2f}\nRegression: y = {:0.2f} x + {:0.2f}'.format(icc_fisher, icc_pearson, m, q))

    print('Fisher: {}'.format(icc_fisher))
    print('Pearson: {}'.format(icc_pearson))

    print('*'*10)
plt.show()