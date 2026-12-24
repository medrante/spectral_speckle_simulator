"""Ideal detector integration and captured-power diagnostics."""
import warnings
import numpy as np
def _weights(intensity,grid):
    if np.shape(intensity)[-2:]!=tuple(grid.shape): raise ValueError('Grid mismatch')
    w=np.asarray(grid.weights)
    return w.item() if w.size==1 else w.reshape(grid.shape)
def intensity_to_pixel_power(intensity,focal_grid): return np.multiply(intensity,_weights(intensity,focal_grid),dtype=np.float64)
def detect(intensity,focal_grid):
    out=np.empty(np.shape(intensity),dtype=np.float32)
    np.multiply(intensity,_weights(intensity,focal_grid),dtype=np.float64,out=out)
    return out
def get_total_detected_power(data): return np.sum(data,axis=(-2,-1),dtype=np.float64)
def calculate_captured_power(data,expected):
    data=np.asarray(data); expected=np.asarray(expected)
    if data.ndim not in (3,4) or not data.size or expected.shape!=(data.shape[-3],) or not np.isfinite(data).all() or np.any(data<0) or not np.isfinite(expected).all() or np.any(expected<=0): raise ValueError('Invalid power data')
    captured=get_total_detected_power(data)
    return captured,captured/expected
def get_captured_power_fraction(data,expected): return calculate_captured_power(data,expected)[1]
def validate_captured_power(fraction,product_type,tolerance=.05):
    if product_type not in ('ground_truth','diffraction_limited','speckle'): raise ValueError('Unknown product')
    if not np.isfinite(fraction).all() or np.any(fraction<0): raise ValueError('Invalid fraction')
    if product_type=='ground_truth' and not np.allclose(fraction,1,rtol=1e-6,atol=0): raise RuntimeError('Ground truth power not conserved')
    if np.any(fraction>1+tolerance) or np.any(fraction==0): warnings.warn(f'{product_type}: unexpected captured power',RuntimeWarning)
def summarize_captured_power(data,expected):
    p,f=calculate_captured_power(data,expected)
    temporal=f.ndim==2
    return dict(captured_power=p,fraction=f,mean_fraction=f.mean(0) if temporal else f.copy(),std_fraction=f.std(0) if temporal else np.zeros_like(f),min_fraction=f.min(0) if temporal else f.copy(),max_fraction=f.max(0) if temporal else f.copy())
