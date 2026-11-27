! pip install -q tsmoothie
    

import numpy as np
import matplotlib.pyplot as plt
from tsmoothie.utils_func import sim_randomwalk
from tsmoothie.smoother import LowessSmoother
    
df["diff"] = df["y"].diff()
df.dropna(inplace= True)
    
# setting exponential smoothing
smoother = LowessSmoother(smooth_fraction=0.1, iterations=1)
smoother.smooth(df["diff"])
    
# generate intervals
low, up = smoother.get_intervals('prediction_interval')
    
# plot the smoothed timeseries with intervals
plt.figure(figsize=(18,5))
    
for i in range(1):
        
    plt.subplot(1,3,i+1)
    plt.plot(smoother.smooth_data[i], linewidth=3, color='blue')
    plt.plot(smoother.data[i], '.k')
    plt.title(f"timeseries {i+1}"); plt.xlabel('time')
    
    plt.fill_between(range(len(smoother.data[i])), low[i], up[i], alpha=0.3)