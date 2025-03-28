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
    
    def __init__(self, genome=None, position=(0, 0), energy=50.0, max_energy=100.0):
        """
        Initialize a protocell with genome and position.
        
        Args:
            genome (str, optional): 48-bit binary string encoding parameters
            position (tuple, optional): Position in 2D space
            energy (float, optional): Initial energy level
            max_energy (float, optional): Maximum energy capacity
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
        self.division_threshold = 2.0
        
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
            # Spots are moderately stable
            stability = 0.6 + 0.2 * (1 - abs(self.parameters['k'] - 0.065) / 0.065)
        elif self.pattern_type == "mazes":
            # Mazes are less stable
            stability = 0.4 + 0.2 * (1 - abs(self.parameters['f'] - 0.15) / 0.15)
        else:
            # Unknown patterns are least stable
            stability = 0.2
            
        # Ensure stability is between 0 and 1
        return max(0.1, min(1.0, stability))
        
    def update_energy(self, environment):
        """
        Update energy based on environment and internal parameters.
        
        Args:
            environment: Environment object to get energy from
            
        Returns:
            float: Energy gain amount
        """
        # Calculate maintenance cost based on pattern stability
        # Less stable patterns require more maintenance
        maintenance_cost = 1.0 / (self.pattern_stability + 0.1)
        
        # Apply maintenance cost
        self.energy -= maintenance_cost
        
        # Get energy gain from environment
        energy_gain = environment.get_energy_gain(self)
        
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
        
        Returns:
            bool: Whether growth occurred
        """
        # Calculate growth cost based on pattern stability
        # Less stable patterns require more energy to grow
        growth_cost = self.parameters['growth_rate'] / self.pattern_stability * 10
        
        # Check if there's enough energy to grow
        if self.energy >= growth_cost:
            # Grow the protocell
            self.radius += self.parameters['growth_rate']
            # Consume energy
            self.energy -= growth_cost
            # Update growth stage
            self.growth_stage += 1
            return True
        
        return False
        
    def can_divide(self):
        """
        Check if the protocell can divide.
        
        Returns:
            bool: Whether division is possible
        """
        # Division is possible if radius exceeds division threshold
        return self.radius >= self.parameters['division_threshold']
        
    def divide(self):
        """
        Divide the protocell, creating a new daughter cell with a potentially mutated genome.
        
        Returns:
            Protocell: Newly created daughter cell
        """
        # Calculate division cost
        division_cost = 10.0 / self.pattern_stability
        
        # Reduce parent energy
        self.energy = max(0, self.energy - division_cost)
        
        # Reset parent size
        old_radius = self.radius
        self.radius = 1.0
        self.growth_stage = 0
        
        # Create mutated genome for daughter
        daughter_genome = self._mutate_genome()
        
        # Create daughter cell with half the parent's energy
        daughter_energy = self.energy / 2
        self.energy = self.energy / 2
        
        # Create new position slightly offset from parent
        offset = np.random.uniform(-3, 3, 2)
        new_position = (self.position[0] + offset[0], self.position[1] + offset[1])
        
        # Create and return daughter cell
        return Protocell(genome=daughter_genome, position=new_position, energy=daughter_energy)
        
    def _mutate_genome(self, mutation_rate=0.02):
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
            'division_threshold': self.parameters['division_threshold']
        }
