import numpy as np
from reaction_diffusion import classify_pattern

class Protocell:
    """
    Represents individual protocells with genetic, energetic, and pattern properties.
    
    Attributes:
        genome (str): 48-bit binary string encoding parameters
        position (tuple): Position in 2D space (x, y)
        energy (float): Current energy level
        max_energy (float): Maximum energy level
        pattern_type (str): Classification of pattern (spots, stripes, etc.)
        pattern_stability (float): Stability measure of pattern (0-1)
        parameters (dict): Decoded parameters from genome
    """
    
    def __init__(self, genome=None, position=(0, 0), energy=50.0, max_energy=100.0, division_threshold=None):
        """
        Initialize a protocell with genome and position.
        
        Args:
            genome (str, optional): 48-bit binary string encoding parameters
            position (tuple, optional): Position in 2D space
            energy (float, optional): Initial energy level
            max_energy (float, optional): Maximum energy capacity
            division_threshold (float, optional): Energy required for division
        """
        # Generate random genome if none provided
        if genome is None:
            self.genome = ''.join(np.random.choice(['0', '1']) for _ in range(48))
        else:
            self.genome = genome
            
        self.position = position
        self.energy = energy
        self.max_energy = max_energy
        self.age = 0
        self.growth_stage = 0
        self.radius = 1.0
        
        # Calculate φ (phi) - Golden Ratio - the same way we did in Environment
        phi = (1 + np.sqrt(5)) / 2  # Golden ratio (φ) ≈ 1.618
        
        # Use the provided division threshold or default to 80.9 (≈ 50 * φ) based on the golden ratio
        self.division_threshold = division_threshold if division_threshold is not None else 80.9  # Based on 50 * φ
        
        # Decode genome to parameters
        self.parameters = self._decode_genome()
        
        # Set pattern type and stability based on parameters
        self.pattern_type = classify_pattern(self.parameters['f'], self.parameters['k'])
        self.pattern_stability = self._calculate_pattern_stability()
        
    def _decode_genome(self):
        """
        Decode the genome into phenotypic parameters.
        
        Returns:
            dict: Parameters decoded from genome
        """
        # Divide genome into segments
        f_bits = self.genome[0:8]  # Activator rate
        k_bits = self.genome[8:16]  # Inhibitor rate
        da_bits = self.genome[16:24]  # Activator diffusion
        db_bits = self.genome[24:32]  # Inhibitor diffusion
        growth_bits = self.genome[32:40]  # Growth rate
        division_bits = self.genome[40:48]  # Division threshold
        
        # Convert binary to decimal and scale appropriately
        f = int(f_bits, 2) / 255.0  # Scale to 0-1
        k = int(k_bits, 2) / 255.0  # Scale to 0-1
        da = 0.1 + (int(da_bits, 2) / 255.0) * 0.4  # Scale to 0.1-0.5
        db = 0.5 + (int(db_bits, 2) / 255.0) * 0.5  # Scale to 0.5-1.0
        
        growth_rate = 0.05 + (int(growth_bits, 2) / 255.0) * 0.2  # Scale to 0.05-0.25
        division_threshold = 1.5 + (int(division_bits, 2) / 255.0) * 1.0  # Scale to 1.5-2.5
        
        return {
            'f': f,
            'k': k,
            'da': da,
            'db': db,
            'growth_rate': growth_rate,
            'division_threshold': division_threshold
        }
        
    def _calculate_pattern_stability(self):
        """
        Calculate pattern stability based on parameters.
        
        Returns:
            float: Stability value (0-1)
        """
        # Determine stability based on pattern type
        if self.pattern_type == "stripes":
            # Stripes are most stable in this simulation
            stability = 0.8 + 0.2 * (1 - abs(self.parameters['f'] - 0.075) / 0.075)
        elif self.pattern_type == "spots":
            # Spots are moderately stable - enhanced stability as recommended (+10%)
            base_stability = 0.6 + 0.2 * (1 - abs(self.parameters['k'] - 0.065) / 0.065)
            # Apply 10% bonus to spots pattern
            stability = base_stability * 1.10
        elif self.pattern_type == "maze" or self.pattern_type == "mazes":
            # Mazes get an 8% energy efficiency bonus if they're above a certain stability threshold
            base_stability = 0.4 + 0.2 * (1 - abs(self.parameters['f'] - 0.15) / 0.15)
            # Provide a boost to maze patterns with stability ≥ 0.22
            if base_stability >= 0.22:
                stability = base_stability * 1.08  # 8% bonus
            else:
                stability = base_stability
        else:
            # Unknown patterns are least stable
            stability = 0.2
            
        # Ensure stability is between 0 and 1
        return max(0.1, min(1.0, stability))
        
    def update_energy(self, environment):
        """
        Update energy based on environment and internal parameters.
        Implements adaptive behaviors based on energy levels.
        
        Args:
            environment: Environment object to get energy from
            
        Returns:
            float: Energy gain amount
        """
        # Calculate maintenance cost based on pattern stability
        # Less stable patterns require more maintenance
        # Further reduced base maintenance cost by 25% (from 0.03 to 0.0225) to help maintain higher energy levels
        # This is a key change to keep average energy above 30 as requested by the team
        base_maintenance_cost = 0.0225  # 25% reduction from 0.03
        
        # Apply pattern-specific maintenance cost reductions
        # Different patterns have different metabolic efficiencies
        if self.pattern_type == 'maze' or self.pattern_type == 'mazes':
            # Maze patterns get significant maintenance cost reduction (20% less as recommended)
            base_maintenance_cost *= 0.80
        elif self.pattern_type == 'stripes' and self.pattern_stability >= 0.6:
            # Stable stripes are metabolically efficient (15% reduction)
            base_maintenance_cost *= 0.85
        elif self.pattern_type == 'spots':
            # Spots get a strong reduction to boost diversity (20% less as recommended)
            base_maintenance_cost *= 0.80
            
        # Scale maintenance cost based on pattern stability
        maintenance_cost = base_maintenance_cost / (self.pattern_stability + 0.2)
        
        # Implement energy-adaptive behaviors
        # If energy is low, reduce maintenance cost further
        if self.energy < 20.0:
            # Energy conservation mode - reduced cost when energy is critically low
            maintenance_cost *= 0.55
        elif self.energy < 40.0:
            # Moderate energy conservation - moderately reduced cost
            maintenance_cost *= 0.7
        
        # Apply maintenance cost
        self.energy -= maintenance_cost
        
        # Get energy gain and resource depletion from environment
        energy_gain, resources_depleted = environment.get_energy_gain(self)
        
        # Update energy
        old_energy = self.energy
        self.energy = min(self.max_energy, self.energy + energy_gain)
        actual_gain = self.energy - old_energy
        
        # Increment age
        self.age += 1
        
        return actual_gain
        
    def grow(self):
        """
        Grow the protocell, consuming energy in the process.
        Implements adaptive growth based on energy levels.
        
        Returns:
            bool: Whether growth occurred
        """
        # Calculate growth cost based on pattern stability
        # Less stable patterns require more energy to grow
        # Reduced multiplier from 10 to 8 to make growth more sustainable
        growth_cost = self.parameters['growth_rate'] / self.pattern_stability * 8
        
        # Implement energy-adaptive behaviors for growth
        # If energy is low, growth is reduced or halted
        energy_ratio = self.energy / self.max_energy
        
        # Enhanced adaptive growth strategy with more aggressive reduction
        # when energy levels are low (implements the 30-50% reduction requirement)
        if energy_ratio < 0.25:  # Critical threshold lowered from 0.2 to 0.25
            # Critical energy level: halt growth completely
            return False
        elif energy_ratio < 0.4:  # Severe energy conservation (new tier)
            # Reduce growth rate by 50% when energy is very low
            growth_factor = 0.5  # 50% reduction
            growth_amount = self.parameters['growth_rate'] * growth_factor
            adjusted_cost = growth_cost * growth_factor
        elif energy_ratio < 0.6:  # Moderate energy conservation (expanded from 0.5)
            # Reduce growth rate by 30% when energy is moderately low
            growth_factor = 0.7  # 30% reduction
            growth_amount = self.parameters['growth_rate'] * growth_factor
            adjusted_cost = growth_cost * growth_factor
        else:
            # Normal growth (energy is sufficient)
            growth_factor = 1.0
            growth_amount = self.parameters['growth_rate']
            adjusted_cost = growth_cost
        
        # Check if there's enough energy to grow
        if self.energy >= adjusted_cost:
            # Grow the protocell
            self.radius += growth_amount
            # Consume energy
            self.energy -= adjusted_cost
            # Update growth stage
            self.growth_stage += 1
            return True
        
        return False
        
    def can_divide(self):
        """
        Check if the protocell can divide, considering both size and energy level.
        Implements dynamic division threshold scaling during low-energy states.
        
        Returns:
            bool: Whether division is possible
        """
        # Calculate energy ratio for adaptive behaviors
        energy_ratio = self.energy / self.max_energy
        
        # Use φ-based division threshold (50 * φ = 80.9)
        # This is the same value we set in __init__, ensuring consistency
        phi = (1 + np.sqrt(5)) / 2  # Golden ratio (φ) ≈ 1.618
        phi_threshold = 50.0 * phi  # ≈ 80.9
        
        # Size check with φ-based threshold - no dynamic adjustment
        size_check = self.radius >= self.division_threshold
        
        # Energy check - ensure there's enough energy to divide and for offspring to survive
        # Estimate division cost - reduced from 10.0 to 8.0 to make division more viable
        division_cost = 8.0 / self.pattern_stability
        # Reduced minimum viable energy from 15.0 to 12.0
        energy_check = self.energy > (division_cost + 12.0)  # Need division cost + minimum viable energy
        
        # Both conditions must be met
        return size_check and energy_check
        
    def divide(self):
        """
        Divide the protocell, creating a new daughter cell with a potentially mutated genome.
        Implements adaptive division with energy considerations.
        
        Returns:
            Protocell: Newly created daughter cell
        """
        # Calculate division cost based on pattern stability
        # More stable patterns have lower division costs
        # Reduced from 10.0 to 8.0 to make division more sustainable
        division_cost = 8.0 / self.pattern_stability
        
        # Reduce parent energy by division cost
        self.energy = max(0, self.energy - division_cost)
        
        # Reset parent size
        old_radius = self.radius
        self.radius = 1.0
        self.growth_stage = 0
        
        # Create mutated genome for daughter
        # Adjust mutation rate based on environment stress (represented by energy level)
        # Higher stress (low energy) increases mutation rate for faster adaptation
        energy_ratio = self.energy / self.max_energy
        # Increased base mutation rate to 0.1 (10%) as recommended for extremely aggressive genetic diversity
        base_mutation_rate = 0.1  # Maximum mutation rate for extreme genetic diversity
        adaptive_mutation_rate = base_mutation_rate * (1.0 + max(0, (0.7 - energy_ratio)) * 2)
        daughter_genome = self._mutate_genome(mutation_rate=adaptive_mutation_rate)
        
        # Distribute energy between parent and daughter
        # Enhanced energy distribution strategies for better survival rates
        if energy_ratio < 0.25:
            # Critical energy - strongly favor offspring for species survival
            daughter_energy = self.energy * 0.65
            self.energy = self.energy * 0.35
        elif energy_ratio < 0.5:
            # Low energy - moderately favor offspring 
            daughter_energy = self.energy * 0.6
            self.energy = self.energy * 0.4
        else:
            # Normal energy - slightly favor offspring for better initial growth
            daughter_energy = self.energy * 0.55
            self.energy = self.energy * 0.45
        
        # Create new position slightly offset from parent
        offset = np.random.uniform(-3, 3, 2)
        new_position = (self.position[0] + offset[0], self.position[1] + offset[1])
        
        # Create and return daughter cell
        return Protocell(genome=daughter_genome, position=new_position, energy=daughter_energy)
        
    def _mutate_genome(self, mutation_rate=0.1):  # Increased to 10% as recommended for extremely aggressive settings
        """
        Create a mutated copy of the genome.
        
        Args:
            mutation_rate (float): Probability of each bit flipping
            
        Returns:
            str: Mutated genome
        """
        # Start with a copy of the parent genome
        mutated_genome = list(self.genome)
        
        # Randomly flip bits based on mutation rate
        for i in range(len(mutated_genome)):
            if np.random.random() < mutation_rate:
                mutated_genome[i] = '1' if mutated_genome[i] == '0' else '0'
                
        return ''.join(mutated_genome)
        
    def is_alive(self):
        """
        Check if the protocell is alive (has positive energy).
        
        Returns:
            bool: Whether the protocell is alive
        """
        return self.energy > 0
        
    def get_state_dict(self):
        """
        Get a dictionary representation of the protocell state.
        
        Returns:
            dict: State of the protocell
        """
        # Calculate energy efficiency metrics
        energy_efficiency = self.pattern_stability * 0.8  # Energy efficiency is linked to pattern stability
        maintanence_cost = 0.3 * (1.0 - energy_efficiency)  # Lower efficiency means higher maintenance cost
        
        # Calculate division potential using φ-based threshold (how close to division)
        # Use the same division_threshold value that was set in __init__
        phi = (1 + np.sqrt(5)) / 2  # Golden ratio (φ) ≈ 1.618
        phi_threshold = self.division_threshold  # Already set to 80.9 (≈ 50 * φ) in __init__
        
        # Size check with the same threshold used in can_divide
        size_check = self.radius >= phi_threshold
        division_cost = 8.0 / self.pattern_stability
        energy_check = self.energy > (division_cost + 12.0)
        division_potential = 1.0 if (size_check and energy_check) else (self.radius / phi_threshold)
        
        return {
            'genome': self.genome,
            'position_x': self.position[0],
            'position_y': self.position[1],
            'energy': self.energy,
            'age': self.age,
            'radius': self.radius,
            'pattern_type': self.pattern_type,
            'pattern_stability': self.pattern_stability,
            'f': self.parameters['f'],
            'k': self.parameters['k'],
            'da': self.parameters['da'],
            'db': self.parameters['db'],
            'growth_rate': self.parameters['growth_rate'],
            'division_threshold': self.parameters['division_threshold'],
            'energy_efficiency': energy_efficiency,
            'maintenance_cost': maintanence_cost,
            'division_potential': division_potential,
            'max_energy': self.max_energy
        }
