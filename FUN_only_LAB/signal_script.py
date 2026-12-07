import numpy as np

def analyze_signal(data_in):
    arr = np.array(data_in)
 
    peaks = np.where((arr[1:-1] > arr[:-2]) & (arr[1:-1] > arr[2:]))[0]
    return int(len(peaks))