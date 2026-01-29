import numpy as np
import matplotlib.pyplot as plt

import os
import sys
sys.path.insert(1, os.path.split(os.path.split(os.getcwd())[0])[0])
sys.path.insert(2, os.path.split(os.getcwd())[0])
import analysis

SAMPLING_FREQ = 100
SHOW = False

def generate_signal(start = 0, end = 100, sampling_freq = 100, sin_freq = 1, offset = 0, sin_ranges = [[10,13]]):
    x = np.arange(start, end, 1/sampling_freq)
    y = np.zeros_like(x)
    for r in sin_ranges:
        indices = (x >= r[0]) & (x <= r[1])
        y[indices] = np.sin(2 * np.pi * sin_freq * x[indices])
    return x, y+offset

def get_x_y_ini_fin(start_ini_range, start_fin_range, range_width, obs_width, 
             start = 0, end = 200, sampling_freq = 100, sin_freq = 1, offset = 0):
    stop_ini_range = start_ini_range + range_width
    stop_fin_range = start_fin_range + range_width
    x, y = generate_signal(start=start, end=end, sampling_freq=sampling_freq, 
                               sin_ranges=[[start_ini_range, stop_ini_range], 
                                           [start_fin_range, stop_fin_range]], 
                               sin_freq=sin_freq, offset = offset)
    
    start_ini_obs = start_ini_range - obs_width
    stop_ini_obs = stop_ini_range + obs_width
    start_fin_obs = start_fin_range - obs_width
    stop_fin_obs = stop_fin_range + obs_width

    x_ini = x[int(start_ini_obs*sampling_freq):int(stop_ini_obs*sampling_freq)]
    y_ini = y[int(start_ini_obs*sampling_freq):int(stop_ini_obs*sampling_freq)] 
    x_fin = x[int(start_fin_obs*sampling_freq):int(stop_fin_obs*sampling_freq)]
    y_fin = y[int(start_fin_obs*sampling_freq):int(stop_fin_obs*sampling_freq)]
    return x, y, x_ini, y_ini, x_fin, y_fin 

def get_delay(y_ref_part, y_shift_part, start_ini_obs_ref, start_ini_obs_shift, 
              sampling_frequency = 100, show = True, mainTitle = ''):
    delay, corr, lags = analysis.x_correlation.compute_delay(y_ref_part, y_shift_part, show= show, mainTitle=mainTitle)
    delay_s = delay / sampling_frequency
    delay_s_corrected = delay_s - (start_ini_obs_shift - start_ini_obs_ref)
    return delay_s, delay_s_corrected


ini = 20
fin = 77
range_width = 3
obs_width_ref = 2
obs_width_shift = 5
delay_ini = -5
delay_fin = -13

temp = get_x_y_ini_fin(ini, fin, range_width, obs_width_ref, 
                       start = 0, end = 100, sampling_freq = SAMPLING_FREQ, 
                       sin_freq = 1, offset = 0.05)
x_ref, y_ref, x_ref_ini, y_ref_ini, x_ref_fin, y_ref_fin = temp 
start_ini_obs_ref = ini - obs_width_ref
stop_ini_obs_ref = start_ini_obs_ref + 2*obs_width_ref+obs_width_ref
start_ini_obs_shift = ini - obs_width_shift - delay_ini
stop_ini_obs_shift = start_ini_obs_shift + 2*obs_width_shift+obs_width_shift

temp = get_x_y_ini_fin(ini-delay_ini, fin-delay_fin, range_width, obs_width_shift, 
                       start = 0, end = 100, sampling_freq = SAMPLING_FREQ, 
                       sin_freq = 1, offset = -0.05)
x_shift, y_shift, x_shift_ini, y_shift_ini, x_shift_fin, y_shift_fin = temp


start_fin_obs_ref = fin - obs_width_ref
stop_fin_obs_ref = start_fin_obs_ref + 2*obs_width_ref+obs_width_ref
start_fin_obs_shift = fin - obs_width_shift - delay_fin
stop_fin_obs_shift = start_fin_obs_shift + 2*obs_width_shift+obs_width_shift

delay_ini_s, delay_ini_s_corrected = get_delay(y_ref_ini, y_shift_ini, start_ini_obs_ref, start_ini_obs_shift, 
                                               sampling_frequency=SAMPLING_FREQ, show=SHOW, mainTitle='ini')
print('INI')
print('delay [s] from xcorr function: {}'.format(delay_ini_s))
print('delay [s] corrected taking into account times: {}'.format(delay_ini_s_corrected))

delay_fin_s, delay_fin_s_corrected = get_delay(y_ref_fin, y_shift_fin, start_fin_obs_ref, start_fin_obs_shift, 
                                               sampling_frequency=SAMPLING_FREQ, show=SHOW, mainTitle='fin')
print('FIN')
print('delay [s] from xcorr function: {}'.format(delay_fin_s))
print('delay [s] corrected taking into account times: {}'.format(delay_fin_s_corrected))

delay_avg_s_corrected = (delay_ini_s_corrected + delay_fin_s_corrected)/2

# compute k shkrinking factor
center_ini_ref = (start_ini_obs_ref + stop_ini_obs_ref) / 2
center_fin_ref = (start_fin_obs_ref + stop_fin_obs_ref) / 2
center_ref = (center_ini_ref + center_fin_ref) / 2

center = center_ref

k = 1 - ((delay_fin_s_corrected - delay_ini_s_corrected) / (center_fin_ref - center_ini_ref))

# correct time array of x_shift with delay
x_shift_delay = x_shift + delay_avg_s_corrected
# correct time array of x_shift with k
x_shift_corr_k = (x_shift - center) / k + center
# first correct time array of x_shift with delay and then with k
x_shift_delay_corr_k = (x_shift_delay - center) / k + center


fig, axes = analysis._plots_.plts([[x_ref, x_shift], 
                                   [x_ref, x_shift_delay], 
                                   [x_ref, x_shift_delay_corr_k]],
                                  [[y_ref, y_shift],
                                   [y_ref, y_shift],
                                   [y_ref, y_shift]],
                                  listTitles = ['Reference & Shifted', 
                                                'Reference & Shifted+delay\n(delay: ini = {:.2f}, fin = {:.2f}, mean = {:.2f})'
                                                .format(delay_ini_s_corrected, delay_fin_s_corrected, delay_avg_s_corrected), 
                                                'Reference & (Shifted+delay)*k (k = {:.2f})'.format(k)],
                                  listXlabels = ['Time [s]']*4,
                                  listYlabels = ['Amplitude']*4,
                                  sharex = True, sharey = True, ncols = 1)
a = axes[0][0]
a.axvline(start_ini_obs_ref, color='blue', linestyle='--')
a.axvline(stop_ini_obs_ref, color='blue', linestyle='--')
a.axvline(start_ini_obs_shift, color='orange', linestyle='--')
a.axvline(stop_ini_obs_shift, color='orange', linestyle='--')
a.axvline(start_fin_obs_ref, color='blue', linestyle='--')
a.axvline(stop_fin_obs_ref, color='blue', linestyle='--')
a.axvline(start_fin_obs_shift, color='orange', linestyle='--')
a.axvline(stop_fin_obs_shift, color='orange', linestyle='--')


if delay_avg_s_corrected > 0:
    string_delay = 'delay > 0: y_shifted started to be recorded AFTER y_ref\ny_shifted happens earlier in its time array\n'
    string_delay += 'to align y_shifted to y_ref, move y_shift right (->) adding |delay| to its time array'
elif delay_avg_s_corrected < 0:
    string_delay = 'delay < 0: y_shifted started to be recorded BEFORE y_ref\ny_shifted happens later in its time array\n'
    string_delay += 'to align y_shifted to y_ref, move y_shift left (<-) subtracting |delay| to its time array' 
else:
    string_delay = 'delay = 0: y_shifted and y_ref are already aligned' 
print('\n{}'.format(string_delay))

if delay_ini_s_corrected < delay_fin_s_corrected: 
    string_shrink = "delay ini < delay fin: y_shifted is shrinking in time with respect to y_ref\n"
    string_shrink += 'to align y_shift to y_ref, the time array should be expanded by multiplying its time by k < 1'
elif delay_ini_s_corrected > delay_fin_s_corrected:
    string_shrink = "delay ini > delay fin: y_shifted is expanding in time with respect to y_ref\n"
    string_shrink += 'to align y_shift to y_ref, , the time array should be shrinked by multiplying its time by k > 1'
else:
    string_shrink = "delay ini = delay fin: y_shifted is not changing in time with respect to y_ref"
print('\n{}'.format(string_shrink)) 

plt.show()
plt.tight_layout()