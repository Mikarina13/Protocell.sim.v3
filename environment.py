import numpy as np
import math

class Environment:
    """
    Manages the spatial and resource dynamics of the simulation.
    
    Attributes:
        size (tuple): Dimensions of the environment
        resource_level (float): Current resource level
        max_resource_level (float): Maximum resource level
        regeneration_rate (float): Rate at which resources regenerate per step
        resource_history (list): History of resource levels over time
        resource_cycle_enabled (bool): Whether resource cycle is enabled
        resource_cycle_period (int): Resource cycle period in steps
        resource_cycle_amplitude (float): Resource cycle amplitude
        resource_pulse_enabled (bool): Whether resource pulses are enabled
        resource_pulse_period (int): Resource pulse period in steps
        resource_pulse_amount (float): Resource pulse amount
        step_counter (int): Counter for tracking steps for cycles and pulses
        pulse_counter (int): Counter for tracking number of pulses for √2 scaling
        phi (float): Golden ratio constant (φ)
    """
    
    def __init__(self, size=(100, 100), initial_resource=100.0, max_resource=100.0, 
                 regeneration_rate=60.0,  # Further increased to 60.0 as recommended for extremely aggressive resource regeneration
                 resource_cycle_enabled=True,   # Enable resource cycles by default
                 resource_cycle_period=31,      # 31-step cycle period based on π (≈ π * 10)
                 resource_cycle_amplitude=0.3,  # 30% amplitude for resource cycles
                 resource_pulse_enabled=True,   # Enable resource pulses by default
                 resource_pulse_period=31,      # Pulse every 31 steps aligned with Pi
                 resource_pulse_amount=20.0):   # Base amount for pulses, will be scaled by √2
        """
        Initialize the environment with resource parameters.
        
        Args:
            size (tuple): Dimensions of the environment (width, height)
            initial_resource (float): Initial resource level
            max_resource (float): Maximum resource level
            regeneration_rate (float): Rate at which resources regenerate per step
            resource_cycle_enabled (bool): Whether resource cycle is enabled
            resource_cycle_period (int): Resource cycle period in steps
            resource_cycle_amplitude (float): Resource cycle amplitude
            resource_pulse_enabled (bool): Whether resource pulses are enabled
            resource_pulse_period (int): Resource pulse period in steps
            resource_pulse_amount (float): Resource pulse amount
        """
        self.size = size
        self.resource_level = initial_resource
        self.max_resource_level = max_resource
        self.regeneration_rate = regeneration_rate
        self.resource_history = [initial_resource]
        
        # Environmental variability parameters
        self.resource_cycle_enabled = resource_cycle_enabled
        self.resource_cycle_period = resource_cycle_period
        self.resource_cycle_amplitude = resource_cycle_amplitude
        self.resource_pulse_enabled = resource_pulse_enabled
        self.resource_pulse_period = resource_pulse_period
        self.resource_pulse_amount = resource_pulse_amount
        self.step_counter = 0
        self.pulse_counter = 0  # Counter for number of pulses (for √2 scaling)
        self.phi = (1 + math.sqrt(5)) / 2  # Golden ratio (φ) ≈ 1.618
        
    def regenerate_resources(self, population_size=None, resource_ratio=None):
        """
        Regenerate resources at the specified rate, with dynamic scaling based on population.
        Includes environmental variability with resource cycles and pulses.
        
        Args:
            population_size (int, optional): Current population size for dynamic scaling
            resource_ratio (float, optional): Current resource to max resource ratio
            
        Returns:
            float: Amount of resources regenerated
        """
        # Increment step counter for cycles and pulses
        self.step_counter += 1
        
        # Base regeneration increased to 15 units per step as specifically requested by the team
        # This is significantly increased from previous values to prevent population crashes
        base_regeneration = 15.0
        
        # Dynamic scaling factors
        population_factor = 1.0
        scarcity_factor = 1.0
        cycle_factor = 1.0
        
        # Apply resource cycle if enabled
        if self.resource_cycle_enabled and self.resource_cycle_period > 0:
            # Calculate cycle phase (0 to 2π)
            cycle_phase = 2 * np.pi * (self.step_counter % self.resource_cycle_period) / self.resource_cycle_period
            # Apply sinusoidal variation to regeneration rate
            cycle_factor = 1.0 + self.resource_cycle_amplitude * np.sin(cycle_phase)
        
        # Scale based on population size - enhanced to more aggressively prevent population collapse
        if population_size is not None:
            # Increase regeneration for smaller populations (avoid extinction)
            # For critically low population (< 10), provide substantial boost to prevent extinction
            if population_size < 10:
                # Exponential boost for very low populations
                population_factor = 5.0 - (population_size / 2.0)
                population_factor = max(2.0, min(5.0, population_factor))  # Range: 2.0x - 5.0x
            # For moderately low population (10-20), provide strong boost
            elif population_size < 20:
                population_factor = 3.0 - ((population_size - 10) / 10.0)  # Range: 2.0x - 3.0x
                population_factor = max(1.5, min(3.0, population_factor))
            # For slightly low population (20-30), provide gentle boost
            elif population_size < 30:
                population_factor = 1.5 - ((population_size - 20) / 20.0)  # Range: 1.0x - 1.5x
                population_factor = max(1.0, min(1.5, population_factor))
            # For very large populations, reduce regeneration slightly
            elif population_size > 60:
                population_factor = 1.0 - min(0.4, (population_size - 60) / 100.0)
        
        # Scale based on resource scarcity - enhanced to be more responsive to resource shortages
        if resource_ratio is not None:
            # Boost regeneration when resources are scarce
            if resource_ratio < 0.1:
                # Severe resource shortage - extreme boost to prevent ecosystem collapse
                scarcity_factor = 4.0 + (1.0 - resource_ratio) * 2.0  # Ranges from 4.0x to 6.0x
            elif resource_ratio < 0.2:
                # Critical resource level - significant boost
                scarcity_factor = 3.0 + (0.2 - resource_ratio) * 10.0  # Ranges from 3.0x to 4.0x
            elif resource_ratio < 0.5:
                # Low resource level - moderate boost
                scarcity_factor = 1.5 + (0.5 - resource_ratio) * 5.0 / 3.0  # Ranges from 1.5x to 3.0x
        
        # Calculate final regeneration amount with dynamic scaling
        regeneration_amount = base_regeneration * population_factor * scarcity_factor * cycle_factor
        
        # Add regenerated resources
        self.resource_level += regeneration_amount
        
        # Apply resource pulse if enabled and it's a pulse step
        if (self.resource_pulse_enabled and 
            self.resource_pulse_period > 0 and 
            self.step_counter % self.resource_pulse_period == 0):
            # Increment pulse counter
            self.pulse_counter += 1
            
            # Scale pulse amount by √2 but with a cap to prevent excessive resources
            # Use a modified scale: Min(1.5, 1 + 0.1 * (pulse_counter-1))
            # This gives a gentler scaling that maxes out at 1.5x the base amount
            pulse_counter_capped = min(6, self.pulse_counter)  # Cap at 6 pulses
            scale_factor = math.pow(math.sqrt(2), pulse_counter_capped - 1)
            
            # Apply an upper limit to the scale factor (max 5x)
            scale_factor = min(5.0, scale_factor)
            pulse_amount = self.resource_pulse_amount * scale_factor
            
            # Add scaled pulse amount to resources
            self.resource_level += pulse_amount
            regeneration_amount += pulse_amount
            
            # Log the pulse event
            print(f"Resource Pulse #{self.pulse_counter}: Added {pulse_amount:.2f} resources (scale: {scale_factor:.2f})")
        
        # Cap at maximum resource level
        if self.resource_level > self.max_resource_level:
            excess = self.resource_level - self.max_resource_level
            regeneration_amount -= excess  # Adjust for reporting purposes
            self.resource_level = self.max_resource_level
            
        # Record in history
        self.resource_history.append(self.resource_level)
        
        return regeneration_amount
            
    def deplete_resources(self, amount):
        """
        Deplete resources by the specified amount.
        
        Args:
            amount (float): Amount of resources to deplete
            
        Returns:
            float: Actual amount depleted (may be less if not enough resources)
        """
        if amount <= 0:
            return 0
            
        if amount > self.resource_level:
            actual_amount = self.resource_level
            self.resource_level = 0
        else:
            actual_amount = amount
            self.resource_level -= actual_amount
            
        return actual_amount
        
    def get_energy_gain(self, protocell):
        """
        Calculate energy gain for a protocell based on its pattern stability
        and current resource level. Depletes resources in proportion to energy gained.
        
        Args:
            protocell: Protocell object with pattern_stability attribute
            
        Returns:
            tuple: (Energy gain amount, Resources depleted)
        """
        if self.resource_level <= 0:
            return 0, 0
            
        # Base efficiency increased to 0.50 as recommended for more aggressive settings
        base_efficiency = 0.50
        
        # Calculate efficiency with pattern-specific bonuses
        # Enhanced pattern-specific advantages based on pattern type
        if protocell.pattern_type == 'spots':
            # +15% bonus for spots pattern to further enhance rare pattern advantages
            pattern_bonus = 1.15
        elif protocell.pattern_type == 'maze' or protocell.pattern_type == 'mazes':
            # +5% energy bonus for maze patterns in addition to maintenance cost reduction
            pattern_bonus = 1.05
        elif protocell.pattern_type == 'stripes':
            # Add advantage for stripe patterns with good stability (0.6-0.8)
            if 0.6 <= protocell.pattern_stability <= 0.8:
                # +8% bonus for stable stripe patterns
                pattern_bonus = 1.08
            else:
                # +3% bonus for less stable stripe patterns
                pattern_bonus = 1.03
        else:
            # Default pattern bonus
            pattern_bonus = 1.0
            
        # Calculate final efficiency including pattern stability (squared) and pattern type bonus
        # Enhanced φ-based bonuses as requested by the team
        # Modified to include stronger φ influence: bonus = (stability)^2 * exp(-0.6*|stability - φ|)
        # The 0.6 multiplier in the exponent makes the φ-based bonus stronger (less penalty for distance from φ)
        # This creates stronger selection pressure for stable patterns, with a significantly larger boost for patterns near φ
        phi_bonus = math.exp(-0.6 * abs(protocell.pattern_stability - self.phi))  # Reduced penalty for distance from φ
        efficiency = base_efficiency * pattern_bonus * (1 + (protocell.pattern_stability * protocell.pattern_stability) * phi_bonus * 1.5)  # 50% increase in φ bonus impact
        
        # Calculate potential energy gain based on resource level and efficiency
        # Increased base rate from 0.15 to 0.25 for even stronger energy acquisition
        # This is a key change to push average energy levels above 30 as requested
        base_gain_rate = 0.25  # 25% energy conversion rate
        potential_gain = min(20.0, self.resource_level * base_gain_rate) * efficiency
        
        # Calculate resource depletion - protocells with higher efficiency deplete fewer resources
        # This creates a more sustainable resource competition model
        # More efficient protocells (better patterns) use resources more effectively
        resource_depletion = potential_gain / efficiency * 0.8
        
        # Deplete resources
        actual_depletion = self.deplete_resources(resource_depletion)
        
        # If we couldn't deplete the full amount, adjust energy gain proportionally
        if actual_depletion < resource_depletion and resource_depletion > 0:
            potential_gain *= (actual_depletion / resource_depletion)
        
        return potential_gain, actual_depletion
        
    def get_resource_level(self):
        """Get current resource level."""
        return self.resource_level
        
    def get_resource_history(self):
        """Get history of resource levels over time."""
        return self.resource_history
