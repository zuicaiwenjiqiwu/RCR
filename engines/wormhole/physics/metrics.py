import numpy as np

def _dneg_r(z, M):
    """R01 (5a–c), z=max(|l|−a,0). R(0)=1; R' odd across the throat."""
    x = (2/(np.pi*M))*z
    return 1 + M * (x*np.arctan(x) - .5*np.log1p(x*x))
