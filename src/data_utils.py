import numpy as np
from scipy.stats import binned_statistic
import matplotlib.pyplot as plt
import lightkurve as lk

def download_lightcurve(target, mission='TESS'):
    """Helper function for System Check and rapid tests."""
    search = lk.search_lightcurve(target, mission=mission)
    if len(search) > 0:
        return search[0].download()
    return None

def plot_folded_transit(clean_lc, period, t0, target):
    """Helper function to plot a folded light curve for System Check."""
    folded_lc = clean_lc.fold(period=period, epoch_time=t0)
    ax = folded_lc.scatter()
    ax.set_title(f"Folded Transit: {target}")
    return ax

def process_light_curve(folded_lc, tce_duration_hours):
    """
    Processes a folded light curve into Global, Local, and Auxiliary views.
    Uses 'Paper-Style' Normalization: Baseline=0, Transit Depth=-1.
    """
    # 1. Extract Raw Data
    time = folded_lc.time.value
    flux = folded_lc.flux.value
    
    # --- GLOBAL VIEW (2001 bins) ---
    # We use median binning to ignore outliers/flares
    global_bin_means, _, _ = binned_statistic(time, flux, statistic='median', bins=2001)
    
    # Normalization Logic (Paper Style)
    median = np.nanmedian(global_bin_means)
    minimum = np.nanmin(global_bin_means)
    
    # Prevent division by zero if the light curve is entirely flat
    if median == minimum: 
        return None, None, None
    
    # Scale so baseline is 0 and lowest point (transit) is -1
    amplitude = median - minimum
    global_view = (global_bin_means - median) / amplitude
    global_view = np.nan_to_num(global_view) 

    # --- LOCAL VIEW (Zoomed 4x duration) ---
    duration_days = tce_duration_hours / 24.0
    zoom_width = 4 * duration_days
    mask = (time > -0.5 * zoom_width) & (time < 0.5 * zoom_width)
    
    local_lc_flux = flux[mask]
    local_lc_time = time[mask]
    
    if len(local_lc_flux) == 0: 
        return None, None, None
        
    local_bin_means, _, _ = binned_statistic(local_lc_time, local_lc_flux, statistic='median', bins=201)
    
    # Local Normalization
    local_median = np.nanmedian(local_bin_means)
    local_minimum = np.nanmin(local_bin_means)
    
    if local_median == local_minimum: 
        return None, None, None
        
    local_amplitude = local_median - local_minimum
    local_view = (local_bin_means - local_median) / local_amplitude
    local_view = np.nan_to_num(local_view)
    
    # --- AUXILIARY DATA (Stellar Params) ---
    # Radius and Mass help the model distinguish small stars from giant ones
    radius = folded_lc.meta.get('RADIUS', 1.0)
    mass = folded_lc.meta.get('MASS', 1.0)
    
    # Fallback to Sun-like parameters if the metadata is missing
    if radius is None: radius = 1.0
    if mass is None: mass = 1.0
    
    aux_view = np.array([radius, mass])
    
    return global_view, local_view, aux_view