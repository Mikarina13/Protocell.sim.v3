import numpy as np

class Environment:
    """
    Manages the spatial and resource dynamics of the simulation.
    
    Attributes:
        size (tuple): Dimensions of the environment
        resource_level (float): Current resource level
        max_resource_level (float): Maximum resource level
        regeneration_rate (float): Rate at which resources regenerate per step
        resource_history (list): History of resource levels over time
    """
    
    def __init__(self, size=(100, 100), initial_resource=100.0, max_resource=100.0, 
                 regeneration_rate=60.0):  # Further increased to 60.0 as recommended for extremely aggressive resource regeneration
        """
        Initialize the environment with resource parameters.
        
        Args:
            size (tuple): Dimensions of the environment (width, height)
            initial_resource (float): Initial resource level
            max_resource (float): Maximum resource level
            regeneration_rate (float): Rate at which resources regenerate per step
        """
        self.size = size
        self.resource_level = initial_resource
        self.max_resource_level = max_resource
        self.regeneration_rate = regeneration_rate
        self.resource_history = [initial_resource]
        
    def regenerate_resources(self):
        """
        Regenerate resources at the specified rate, capped at max_resource_level.
        """
        self.resource_level += self.regeneration_rate
        if self.resource_level > self.max_resource_level:
            self.resource_level = self.max_resource_level
        self.resource_history.append(self.resource_level)
            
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
        and current resource level. Also depletes resources accordingly.
        
        Args:
            protocell: Protocell object with pattern_stability attribute
            
        Returns:
            float: Energy gain amount
        """
        if self.resource_level <= 0:
            return 0
            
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
            
        # Calculate final efficiency including pattern stability and pattern type bonus
        efficiency = base_efficiency * pattern_bonus * (1 + protocell.pattern_stability)
        
        # Calculate potential energy gain based on resource level and efficiency
        # Further increased base rate from 0.15 to 0.20 for even more enhanced energy acquisition
        potential_gain = min(15.0, self.resource_level * 0.20) * efficiency
        
        # Deplete resources based on the energy gained but at a reduced rate (75%)
        # This creates a more sustainable resource competition model while allowing more energy gain
        self.deplete_resources(potential_gain * 0.75)
        
        return potential_gain
        
    def get_resource_level(self):
        """Get current resource level."""
        return self.resource_level
        
    def get_resource_history(self):
        """Get history of resource levels over time."""
        return self.resource_history
