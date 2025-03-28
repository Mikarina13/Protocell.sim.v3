import numpy as np
from scipy.ndimage import convolve

def classify_pattern(f, k):
    """
    Classify reaction-diffusion pattern type based on parameters.
    
    Args:
        f (float): Activator rate parameter (feed rate)
        k (float): Inhibitor rate parameter (kill rate)
        
    Returns:
        str: Pattern classification (spots, stripes, mazes, or unknown)
    """
    # Classification based on Gray-Scott model parameters
    if f < 0.05 and k > 0.05:
        return "spots"
    elif 0.05 <= f <= 0.1 and 0.02 <= k <= 0.05:
        return "stripes"
    elif f > 0.1 and k < 0.02:
        return "mazes"
    else:
        return "unknown"

def simulate_reaction_diffusion(f, k, da, db, grid_size=50, steps=100):
    """
    Simulate Gray-Scott reaction-diffusion system.
    
    Args:
        f (float): Feed rate
        k (float): Kill rate
        da (float): Diffusion rate of activator
        db (float): Diffusion rate of inhibitor
        grid_size (int): Size of grid (grid_size x grid_size)
        steps (int): Number of simulation steps
        
    Returns:
        tuple: (Final activator grid, final inhibitor grid)
    """
    # Initialize grids for activator (u) and inhibitor (v)
    u = np.ones((grid_size, grid_size))
    v = np.zeros((grid_size, grid_size))
    
    # Create a small square of v in the center
    square_size = grid_size // 10
    center = grid_size // 2
    r = square_size // 2
    u[center-r:center+r, center-r:center+r] = 0.5
    v[center-r:center+r, center-r:center+r] = 0.25
    
    # Add some random perturbation
    u += np.random.random((grid_size, grid_size)) * 0.01
    v += np.random.random((grid_size, grid_size)) * 0.01
    
    # Laplacian kernel for diffusion
    laplacian = np.array([[0.05, 0.2, 0.05], 
                          [0.2, -1.0, 0.2], 
                          [0.05, 0.2, 0.05]])
    
    # Time step
    dt = 1.0
    
    # Run simulation
    for _ in range(steps):
        # Calculate Laplacians
        laplacian_u = convolve(u, laplacian, mode='reflect')
        laplacian_v = convolve(v, laplacian, mode='reflect')
        
        # Calculate reaction terms
        uvv = u * v * v
        
        # Update u and v
        u_new = u + dt * (da * laplacian_u - uvv + f * (1 - u))
        v_new = v + dt * (db * laplacian_v + uvv - (f + k) * v)
        
        # Ensure values stay within bounds
        u = np.clip(u_new, 0, 1)
        v = np.clip(v_new, 0, 1)
    
    return u, v

def calculate_pattern_stability(u, v):
    """
    Calculate stability of a reaction-diffusion pattern.
    
    Args:
        u (numpy.ndarray): Activator grid
        v (numpy.ndarray): Inhibitor grid
        
    Returns:
        float: Stability measure (0-1)
    """
    # Calculate temporal variation by comparing with a slightly evolved state
    # (Lower variation = higher stability)
    
    # Make a copy of the grids
    u_copy = u.copy()
    v_copy = v.copy()
    
    # Evolve for a few steps
    laplacian = np.array([[0.05, 0.2, 0.05], 
                          [0.2, -1.0, 0.2], 
                          [0.05, 0.2, 0.05]])
    
    # Extract parameters from the center of the grid
    center = u.shape[0] // 2
    f = u[center, center]
    k = v[center, center]
    
    # Estimate diffusion rates
    da = 0.1 + 0.4 * (1 - f)  # Inverse relationship with f
    db = 0.5 + 0.5 * k  # Direct relationship with k
    
    # Run a few more steps
    dt = 1.0
    for _ in range(5):
        laplacian_u = convolve(u_copy, laplacian, mode='reflect')
        laplacian_v = convolve(v_copy, laplacian, mode='reflect')
        
        uvv = u_copy * v_copy * v_copy
        
        u_new = u_copy + dt * (da * laplacian_u - uvv + f * (1 - u_copy))
        v_new = v_copy + dt * (db * laplacian_v + uvv - (f + k) * v_copy)
        
        u_copy = np.clip(u_new, 0, 1)
        v_copy = np.clip(v_new, 0, 1)
    
    # Calculate difference between original and evolved state
    u_diff = np.abs(u - u_copy).mean()
    v_diff = np.abs(v - v_copy).mean()
    
    # Calculate stability (inverse of difference)
    total_diff = (u_diff + v_diff) / 2
    stability = 1.0 - min(total_diff * 5, 0.9)  # Scale appropriately
    
    return max(0.1, stability)

def analyze_pattern(f, k, da, db):
    """
    Analyze pattern characteristics for given parameters.
    
    Args:
        f (float): Feed rate
        k (float): Kill rate
        da (float): Diffusion rate of activator
        db (float): Diffusion rate of inhibitor
        
    Returns:
        dict: Pattern characteristics including type, stability, etc.
    """
    # Run a simulation with these parameters
    u, v = simulate_reaction_diffusion(f, k, da, db, grid_size=50, steps=100)
    
    # Classify the pattern
    pattern_type = classify_pattern(f, k)
    
    # Calculate pattern stability
    stability = calculate_pattern_stability(u, v)
    
    # Calculate pattern complexity (entropy-like measure)
    u_entropy = -np.sum(u * np.log2(u + 1e-10))
    v_entropy = -np.sum(v * np.log2(v + 1e-10))
    complexity = (u_entropy + v_entropy) / (2 * u.size)
    
    # Calculate pattern scale (using auto-correlation)
    # (simplified version)
    u_mean = np.mean(u)
    u_diff = u - u_mean
    u_var = np.sum(u_diff * u_diff)
    if u_var == 0:
        scale = 1.0
    else:
        # Calculate approximate wavelength using gradient
        grad_x = np.gradient(u, axis=0)
        grad_y = np.gradient(u, axis=1)
        grad_mag = np.sqrt(grad_x**2 + grad_y**2)
        zero_crossings = np.sum(np.abs(np.sign(grad_mag[1:]) - np.sign(grad_mag[:-1])))
        if zero_crossings == 0:
            scale = 1.0
        else:
            scale = u.size / zero_crossings
    
    return {
        'pattern_type': pattern_type,
        'stability': stability,
        'complexity': complexity,
        'scale': scale,
        'u': u,
        'v': v
    }
