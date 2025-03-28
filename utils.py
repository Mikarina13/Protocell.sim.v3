import numpy as np
from collections import Counter
import math

def hamming_distance(s1, s2):
    """
    Calculate the Hamming distance between two strings.
    
    Args:
        s1 (str): First string
        s2 (str): Second string
        
    Returns:
        float: Hamming distance (normalized to [0,1])
    """
    # Ensure strings are of equal length
    if len(s1) != len(s2):
        raise ValueError("Strings must have equal length")
    
    # Calculate Hamming distance
    count = sum(c1 != c2 for c1, c2 in zip(s1, s2))
    
    # Normalize to [0,1]
    return count / len(s1)

def calculate_genetic_diversity(protocells):
    """
    Calculate genetic diversity as average Hamming distance between genomes.
    
    Args:
        protocells (list): List of Protocell objects
        
    Returns:
        float: Genetic diversity (0-1)
    """
    if len(protocells) <= 1:
        return 0.0
    
    # Get all genomes
    genomes = [p.genome for p in protocells]
    
    # Calculate average pairwise Hamming distance
    total_distance = 0.0
    pairs = 0
    
    for i in range(len(genomes)):
        for j in range(i+1, len(genomes)):
            total_distance += hamming_distance(genomes[i], genomes[j])
            pairs += 1
    
    # Avoid division by zero
    if pairs == 0:
        return 0.0
    
    return total_distance / pairs

def calculate_pattern_entropy(pattern_types):
    """
    Calculate entropy (diversity) of pattern types.
    
    Args:
        pattern_types (list): List of pattern type strings
        
    Returns:
        float: Entropy value
    """
    if not pattern_types:
        return 0.0
    
    # Count occurrences of each pattern type
    counts = Counter(pattern_types)
    
    # Calculate total count
    total = sum(counts.values())
    
    # Calculate entropy
    entropy = 0.0
    for count in counts.values():
        p = count / total
        entropy -= p * math.log2(p)
    
    # Normalize to [0,1] by dividing by log2(n) where n is number of possible pattern types
    n = len(counts)
    if n <= 1:
        return 0.0
    
    return entropy / math.log2(n)

def calculate_mean_distance(positions):
    """
    Calculate mean Euclidean distance between positions.
    
    Args:
        positions (list): List of (x,y) position tuples
        
    Returns:
        float: Mean distance
    """
    if len(positions) <= 1:
        return 0.0
    
    # Convert to numpy array for easier calculation
    pos_array = np.array(positions)
    
    # Calculate pairwise distances
    distances = []
    for i in range(len(pos_array)):
        for j in range(i+1, len(pos_array)):
            dist = np.sqrt(np.sum((pos_array[i] - pos_array[j])**2))
            distances.append(dist)
    
    # Return mean distance
    return np.mean(distances)

def calculate_average_parameter(protocells, param_name):
    """
    Calculate average value of a specific parameter across all protocells.
    
    Args:
        protocells (list): List of Protocell objects
        param_name (str): Name of parameter to average
        
    Returns:
        float: Average parameter value
    """
    if not protocells:
        return 0.0
    
    # Try to get parameter directly from protocell
    if hasattr(protocells[0], param_name):
        values = [getattr(p, param_name) for p in protocells]
    # Try to get from parameters dictionary
    elif param_name in protocells[0].parameters:
        values = [p.parameters[param_name] for p in protocells]
    else:
        raise ValueError(f"Parameter {param_name} not found in protocells")
    
    return np.mean(values)

def random_genome(length=48):
    """
    Generate a random genome binary string.
    
    Args:
        length (int): Length of genome
        
    Returns:
        str: Random binary string
    """
    return ''.join(np.random.choice(['0', '1']) for _ in range(length))

def load_simulation_from_csv(history_file, protocell_file):
    """
    Load simulation state from CSV files.
    
    Args:
        history_file (str): Path to simulation history CSV
        protocell_file (str): Path to protocell state CSV
        
    Returns:
        tuple: (environment, protocells, history)
    """
    try:
        import pandas as pd
        from environment import Environment
        from protocell import Protocell
        
        # Load history data
        history_df = pd.read_csv(history_file)
        
        # Create environment with final resource level
        final_resource = history_df['resource_level'].iloc[-1]
        environment = Environment(initial_resource=final_resource)
        
        # Load protocell data
        protocell_df = pd.read_csv(protocell_file)
        
        # Create protocell objects
        protocells = []
        for _, row in protocell_df.iterrows():
            # Create protocell with genome and other attributes
            p = Protocell(genome=row['genome'])
            
            # Set other attributes
            p.energy = row['energy']
            p.age = row['age']
            p.radius = row['radius']
            p.position = (row['position_x'], row['position_y'])
            p.pattern_stability = row['pattern_stability']
            
            protocells.append(p)
        
        # Create history dictionary
        history = {
            'population_size': history_df['population_size'].tolist(),
            'avg_energy': history_df['avg_energy'].tolist(),
            'resource_level': history_df['resource_level'].tolist(),
            'genetic_diversity': history_df['genetic_diversity'].tolist(),
            'pattern_entropy': history_df['pattern_entropy'].tolist(),
            'avg_pattern_stability': history_df['avg_pattern_stability'].tolist() if 'avg_pattern_stability' in history_df.columns else [],
            'avg_age': history_df['avg_age'].tolist() if 'avg_age' in history_df.columns else []
        }
        
        return environment, protocells, history
        
    except Exception as e:
        print(f"Error loading simulation data: {e}")
        return None, None, None
