import numpy as np
import scipy.fft
import scipy.signal

#TODO read more about documentation
def compute_fft(y, sampling_frequency):
    n_samples = len(y)
    sampling_time = 1/sampling_frequency
    yf = scipy.fft.fft(y)
    yf = np.abs(yf[0:n_samples//2])*2.0/n_samples
    xf = scipy.fft.fftfreq(n_samples, sampling_time)
    xf = xf[0:n_samples//2]
    return xf, yf

# def compute_psd(y, sampling_frequency, window_amplitude = -1):
#     if window_amplitude == -1:
#         window_amplitude = len(y)
#     xf, yf = scipy.signal.welch(y, sampling_frequency, nperseg=window_amplitude)
#     return xf, yf

def compute_psd(y, sampling_frequency):
    xf, yf = scipy.signal.periodogram(y, sampling_frequency)
    return xf, yf