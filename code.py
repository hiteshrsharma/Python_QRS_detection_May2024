# Importing packages
import scipy.io as sio
from scipy.signal import butter, lfilter, freqz, firwin, filtfilt, find_peaks
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
# Loading given data file
mat_contents = sio.loadmat('nsrdb_001.mat')
ecg_data = mat_contents['val'].flatten()
print(ecg_data.shape)
time = np.linspace(0, 600, len(ecg_data))
# Using Pan-Tompkins algorithm with adaptive thresholding
def pan_tompkins(ecg_signal, time, sampling_rate):
    # making filter for ECG signal
    lowpass_cutoff = 15
    highpass_cutoff = 5
    filter_order = 5
    lowpass_b, lowpass_a = butter(filter_order, lowpass_cutoff / (sampling_rate / 2), btype='lowpass')
    highpass_b, highpass_a = butter(filter_order, highpass_cutoff / (sampling_rate / 2), btype='highpass')
    filtered_ecg = filtfilt(lowpass_b, lowpass_a, ecg_signal)
    filtered_ecg = filtfilt(highpass_b, highpass_a, filtered_ecg)    
    # differentiating the filtered signal
    diff_ecg = np.diff(filtered_ecg)    
    # Squaring abobe signal
    squared_ecg = diff_ecg ** 2    
    # integration for moving window
    window_size = int(0.15 * sampling_rate)
    mw_ecg = np.convolve(squared_ecg, np.ones(window_size) / window_size, mode='same')    
    # taking adaptive thresholding
    signal_level = 0
    noise_level = 0
    threshold_i1 = 0.02
    threshold_i2 = 0.01
    peaks = []
    signal_peaks = []
    noise_peaks = []
    # getting peaks in moving window integrated signal
    peak_indices, _ = find_peaks(mw_ecg, distance=int(0.2 * sampling_rate))    
    for peak in peak_indices:
        if mw_ecg[peak] > threshold_i1:
            signal_peaks.append(peak)
            signal_level = 0.125 * mw_ecg[peak] + 0.875 * signal_level
        else:
            noise_peaks.append(peak)
            noise_level = 0.125 * mw_ecg[peak] + 0.875 * noise_level        
        threshold_i1 = noise_level + 0.25 * (signal_level - noise_level)
        threshold_i2 = 0.5 * threshold_i1    
    return signal_peaks, noise_peaks, filtered_ecg, diff_ecg, squared_ecg, mw_ecg, signal_level, noise_level, threshold_i1, threshold_i2
sampling_rate = 200
signal_peaks, noise_peaks, filtered_ecg, diff_ecg, squared_ecg, mw_ecg, signal_level, noise_level, threshold_i1, threshold_i2 = pan_tompkins(ecg_data, time, sampling_rate)
# making plots
fig = make_subplots(rows=6, cols=1, shared_xaxes=True, vertical_spacing=0.02)
fig.add_trace(go.Scatter(x=time, y=ecg_data, mode='lines', name='ECG Data', line=dict(width=0.5)), row=1, col=1)
fig.add_trace(go.Scatter(x=time, y=filtered_ecg, mode='lines', name='Filtered ECG Data', line=dict(width=0.5)), row=2, col=1)  
fig.add_trace(go.Scatter(x=time[:-1], y=diff_ecg, mode='lines', name='Differentiated ECG Data', line=dict(width=0.5)), row=3, col=1)
fig.add_trace(go.Scatter(x=time[:-1], y=squared_ecg, mode='lines', name='Squared ECG Data', line=dict(width=0.5)), row=4, col=1)
fig.add_trace(go.Scatter(x=time, y=mw_ecg, mode='lines', name='Moving Average ECG Data', line=dict(width=0.5)), row=5, col=1)
fig.add_trace(go.Scatter(x=time[signal_peaks], y=mw_ecg[signal_peaks], mode='markers', name='Signal Peaks', marker=dict(size=5, color='green')), row=5, col=1)
fig.add_trace(go.Scatter(x=time[noise_peaks], y=mw_ecg[noise_peaks], mode='markers', name='Noise Peaks', marker=dict(size=5, color='red')), row=5, col=1)
fig.add_trace(go.Scatter(x=time, y=[threshold_i1]*len(time), mode='lines', name='Adaptive Threshold 1', line=dict(width=1, dash='dash', color='blue')), row=5, col=1)
fig.add_trace(go.Scatter(x=time, y=[threshold_i2]*len(time), mode='lines', name='Adaptive Threshold 2', line=dict(width=1, dash='dash', color='purple')), row=5, col=1)
fig.add_trace(go.Scatter(x=time, y=[signal_level]*len(time), mode='lines', name='Signal Level', line=dict(width=1, dash='dot', color='green')), row=6, col=1)
fig.add_trace(go.Scatter(x=time, y=[noise_level]*len(time), mode='lines', name='Noise Level', line=dict(width=1, dash='dot', color='red')), row=6, col=1)
fig.update_xaxes(title_text='Time (s)', row=6, col=1)
fig.update_layout(height=1200, width=1000, title='Pan-Tompkins Algorithm with Adaptive Thresholding', yaxis_title='Voltage (mV)')
fig.show()
# Calculating and writing heart rate and HRV
r_peak_times = time[signal_peaks]
rr_intervals = np.diff(r_peak_times)
ave_rr_interval = np.mean(rr_intervals)
print(f"Average RR interval: {ave_rr_interval:.2f} seconds")
heart_rate = 60 / ave_rr_interval
print(f"Heart rate: {int(heart_rate)} bpm")
heart_rate_variability = np.std(rr_intervals)
print(f"Heart rate variability: {int(heart_rate_variability * 1000)} ms")
