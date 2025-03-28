import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import io
import base64
from matplotlib.colors import LinearSegmentedColormap

def plot_simulation_history(history):
    """
    Create plots for simulation history metrics.
    
    Args:
        history (dict): Simulation history dictionary
        
    Returns:
        tuple: (fig, ax) matplotlib figure and axes
    """
    fig, axes = plt.subplots(3, 2, figsize=(12, 10))
    fig.suptitle('Simulation History', fontsize=16)
    
    # Plot population size
    axes[0, 0].plot(history['population_size'], label='Population')
    axes[0, 0].set_title('Population Size')
    axes[0, 0].set_xlabel('Step')
    axes[0, 0].set_ylabel('Count')
    axes[0, 0].grid(True)
    
    # Plot average energy and resource level
    ax1 = axes[0, 1]
    ax1.plot(history['avg_energy'], label='Avg Energy')
    ax1.set_xlabel('Step')
    ax1.set_ylabel('Energy')
    ax1.set_title('Energy Levels')
    ax1.grid(True)
    
    ax2 = ax1.twinx()
    ax2.plot(history['resource_level'], 'r-', label='Resources')
    ax2.set_ylabel('Resource Level')
    
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc='best')
    
    # Plot genetic diversity and pattern entropy
    axes[1, 0].plot(history['genetic_diversity'], label='Genetic Diversity')
    axes[1, 0].plot(history['pattern_entropy'], label='Pattern Entropy')
    axes[1, 0].set_title('Diversity Metrics')
    axes[1, 0].set_xlabel('Step')
    axes[1, 0].set_ylabel('Value')
    axes[1, 0].legend()
    axes[1, 0].grid(True)
    
    # Plot average pattern stability
    axes[1, 1].plot(history['avg_pattern_stability'], label='Avg Stability')
    axes[1, 1].set_title('Pattern Stability')
    axes[1, 1].set_xlabel('Step')
    axes[1, 1].set_ylabel('Stability')
    axes[1, 1].grid(True)
    
    # Plot average age
    axes[2, 0].plot(history['avg_age'], label='Avg Age')
    axes[2, 0].set_title('Average Protocell Age')
    axes[2, 0].set_xlabel('Step')
    axes[2, 0].set_ylabel('Age (steps)')
    axes[2, 0].grid(True)
    
    # Plot pattern type distribution (last 5 steps average)
    pattern_counts = {'spots': 0, 'stripes': 0, 'mazes': 0, 'unknown': 0}
    
    # Get the pattern types from the most recent steps (up to 5)
    recent_steps = min(5, len(history['pattern_types']))
    if recent_steps > 0:
        for i in range(1, recent_steps + 1):
            step_patterns = history['pattern_types'][-i]
            for pattern, count in step_patterns.items():
                pattern_counts[pattern] = pattern_counts.get(pattern, 0) + count
        
        # Calculate average
        for pattern in pattern_counts:
            pattern_counts[pattern] /= recent_steps
            
        # Plot pie chart
        labels = [f"{pattern} ({count:.1f})" for pattern, count in pattern_counts.items() if count > 0]
        sizes = [count for pattern, count in pattern_counts.items() if count > 0]
        
        if len(sizes) > 0:
            axes[2, 1].pie(sizes, labels=labels, autopct='%1.1f%%')
            axes[2, 1].set_title('Pattern Type Distribution')
            axes[2, 1].axis('equal')
    
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    return fig, axes

def plot_reaction_diffusion(u, v, title="Reaction-Diffusion Pattern"):
    """
    Create visualization of reaction-diffusion pattern.
    
    Args:
        u (numpy.ndarray): Activator grid
        v (numpy.ndarray): Inhibitor grid
        title (str): Plot title
        
    Returns:
        tuple: (fig, ax) matplotlib figure and axes
    """
    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    
    # Create custom colormaps
    u_cmap = LinearSegmentedColormap.from_list('u_cmap', ['#000033', '#0000FF', '#66CCFF', '#FFFFFF'])
    v_cmap = LinearSegmentedColormap.from_list('v_cmap', ['#330000', '#FF0000', '#FFCC66', '#FFFFFF'])
    
    # Plot activator (u)
    im1 = axes[0].imshow(u, cmap=u_cmap)
    axes[0].set_title('Activator (U)')
    axes[0].set_xticks([])
    axes[0].set_yticks([])
    plt.colorbar(im1, ax=axes[0], fraction=0.046, pad=0.04)
    
    # Plot inhibitor (v)
    im2 = axes[1].imshow(v, cmap=v_cmap)
    axes[1].set_title('Inhibitor (V)')
    axes[1].set_xticks([])
    axes[1].set_yticks([])
    plt.colorbar(im2, ax=axes[1], fraction=0.046, pad=0.04)
    
    fig.suptitle(title, fontsize=16)
    plt.tight_layout()
    
    return fig, axes

def plot_protocell_metrics(protocells):
    """
    Create scatter plots for protocell metrics.
    
    Args:
        protocells (list): List of Protocell objects
        
    Returns:
        tuple: (fig, ax) matplotlib figure and axes
    """
    if not protocells:
        fig, ax = plt.subplots(figsize=(6, 6))
        ax.text(0.5, 0.5, 'No protocells to display', ha='center', va='center', fontsize=14)
        ax.set_xticks([])
        ax.set_yticks([])
        return fig, ax
    
    # Extract data from protocells
    data = {
        'energy': [p.energy for p in protocells],
        'age': [p.age for p in protocells],
        'radius': [p.radius for p in protocells],
        'pattern_stability': [p.pattern_stability for p in protocells],
        'f': [p.parameters['f'] for p in protocells],
        'k': [p.parameters['k'] for p in protocells],
        'pattern_type': [p.pattern_type for p in protocells]
    }
    
    # Create color map for pattern types
    pattern_types = list(set(data['pattern_type']))
    colors = {'spots': 'blue', 'stripes': 'green', 'mazes': 'red', 'unknown': 'gray'}
    pattern_colors = [colors.get(pt, 'gray') for pt in data['pattern_type']]
    
    # Create the figure
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    fig.suptitle('Protocell Population Metrics', fontsize=16)
    
    # Plot Energy vs. Age
    axes[0, 0].scatter(data['age'], data['energy'], c=pattern_colors, alpha=0.7)
    axes[0, 0].set_title('Energy vs. Age')
    axes[0, 0].set_xlabel('Age')
    axes[0, 0].set_ylabel('Energy')
    axes[0, 0].grid(True)
    
    # Plot F vs. K parameters (reaction-diffusion space)
    scatter = axes[0, 1].scatter(data['f'], data['k'], c=pattern_colors, alpha=0.7)
    axes[0, 1].set_title('Reaction-Diffusion Parameter Space')
    axes[0, 1].set_xlabel('F (Feed Rate)')
    axes[0, 1].set_ylabel('K (Kill Rate)')
    axes[0, 1].grid(True)
    
    # Add lines to demarcate different pattern regions
    axes[0, 1].axhline(y=0.05, color='black', linestyle='--', alpha=0.5)
    axes[0, 1].axhline(y=0.02, color='black', linestyle='--', alpha=0.5)
    axes[0, 1].axvline(x=0.05, color='black', linestyle='--', alpha=0.5)
    axes[0, 1].axvline(x=0.1, color='black', linestyle='--', alpha=0.5)
    
    # Plot Radius vs. Stability
    axes[1, 0].scatter(data['pattern_stability'], data['radius'], c=pattern_colors, alpha=0.7)
    axes[1, 0].set_title('Radius vs. Pattern Stability')
    axes[1, 0].set_xlabel('Pattern Stability')
    axes[1, 0].set_ylabel('Radius')
    axes[1, 0].grid(True)
    
    # Bar chart of pattern types
    pattern_counts = {}
    for pt in data['pattern_type']:
        pattern_counts[pt] = pattern_counts.get(pt, 0) + 1
    
    patterns = list(pattern_counts.keys())
    counts = [pattern_counts[p] for p in patterns]
    bar_colors = [colors.get(p, 'gray') for p in patterns]
    
    axes[1, 1].bar(patterns, counts, color=bar_colors)
    axes[1, 1].set_title('Pattern Type Distribution')
    axes[1, 1].set_xlabel('Pattern Type')
    axes[1, 1].set_ylabel('Count')
    
    # Create a legend for pattern types
    handles = [plt.Line2D([0], [0], marker='o', color='w', markerfacecolor=colors[pt], 
                          markersize=10, label=pt) 
              for pt in colors.keys() if pt in pattern_types]
    fig.legend(handles=handles, labels=[pt for pt in colors.keys() if pt in pattern_types], 
              loc='lower center', ncol=len(handles), bbox_to_anchor=(0.5, 0.02))
    
    plt.tight_layout(rect=[0, 0.05, 1, 0.95])
    return fig, axes

def fig_to_base64(fig):
    """
    Convert matplotlib figure to base64 string for embedding in HTML.
    
    Args:
        fig (matplotlib.figure.Figure): Matplotlib figure
        
    Returns:
        str: Base64 encoded string
    """
    buf = io.BytesIO()
    fig.savefig(buf, format='png', bbox_inches='tight')
    plt.close(fig)
    buf.seek(0)
    img_str = base64.b64encode(buf.getvalue()).decode('utf-8')
    return img_str
