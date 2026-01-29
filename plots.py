import numpy as np
import matplotlib.pyplot as plt
from . import statistical_indexes
from . import regressions
from . import _plots_

def correlation(x,y):
        
    minimum = np.min(np.array(np.min(x),np.min(y)))
    maximum = np.max(np.array(np.max(x),np.max(y)))

    icc_fisher = statistical_indexes.intraclass_correlation_fisher(x,y)
    icc_pearson = statistical_indexes.intraclass_correlation_pearson(x,y)
    m, q, r = regressions.linear_regression(x,y)
    R = np.sum(r**2)/len(r)

    fig, ax = _plots_.plts([[x, [minimum-1, maximum+1], x]],[[y, [minimum-1, maximum+1], m*x+q]], 
                    listOfkwargs = [{'linewidth': 0}, {'markersize':0}, {'markersize':0}],
                    listXlim = [[minimum-0.5, maximum+0.5]], listYlim = [[minimum-0.5, maximum+0.5]],
                    listLegLabels = ['points', 'y = x', 'regression line'],
                    mainTitle = 'Fisher: {:0.2f}\nPearson: {:0.2f}\nRegression: y = {:0.2f} x + {:0.2f} [R =  {:0.2f}]'.format(icc_fisher, icc_pearson, m, q, R))
    return fig, ax
    
def bland_altman(x,y, ax = None, draw_lines = True, write_means_std = True,  listOfkwargs = [{'linewidth': 0}]):
    # if ax == None:
    #     ax = plt.subplot(1,1, 1)

    x = np.asarray(x)
    y = np.asarray(y)
    mean = np.mean([x, y], axis=0)
    diff = x - y                         # Difference between data1 and data2
    md = np.mean(diff)                   # Mean of the difference
    sd = np.std(diff, axis=0)            # Standard deviation of the difference
    CI_low = md - 1.96*sd
    CI_high = md + 1.96*sd

    fig, ax = _plots_.plts([[mean]],[[diff]],
                 listOfkwargs =listOfkwargs,
                 listYlim = [[md - 3.5*sd, md + 3.5*sd]],)

    this_ax = ax[0][0]
    if draw_lines:
        this_ax.axhline(md,           color='black', linestyle='-')
        this_ax.axhline(md + 1.96*sd, color='gray', linestyle='--')
        this_ax.axhline(md - 1.96*sd, color='gray', linestyle='--')
    
    if write_means_std: 
        # plt.title(r"$\mathbf{Bland-Altman}$" + " " + r"$\mathbf{Plot}$" + ' {} {}'.format(col_gt[:col_gt.find(" ")], short_name))
        this_ax.set_xlabel("Means []")
        this_ax.set_ylabel("Difference []")    
        xOutPlot = np.min(mean) + (np.max(mean)-np.min(mean))*1.14
    
        this_ax.text(xOutPlot, md - 1.96*sd, 
            r'-1.96SD:' + "\n" + "%.4f" % CI_low, ha = "center", va = "center")
        this_ax.text(xOutPlot, md + 1.96*sd, 
            r'+1.96SD:' + "\n" + "%.4f" % CI_high, ha = "center", va = "center") 
        this_ax.text(xOutPlot, md, 
            r'Mean:' + "\n" + "%.4f" % md, ha = "center", va = "center")
    fig.tight_layout()
    return fig, ax