import numpy as np
import pandas as pd
import time
from collections import defaultdict
import os
from environment import Environment
from protocell import Protocell
from utils import calculate_genetic_diversity, calculate_pattern_entropy

class Simulation:
    """
    Coordinates the simulation, updating protocells and the environment each step.
    
    Attributes:
        environment (Environment): Environment instance
        protocells (list): List of Protocell instances
        history (dict): History of simulation metrics
        step_count (int): Number of steps executed
        config (dict): Simulation configuration parameters
    """
    
    def __init__(self, environment=None, protocells=None, config=None):
        """
        Initialize simulation with environment and protocells.
        
        Args:
            environment (Environment, optional): Environment instance
            protocells (list, optional): List of Protocell instances
            config (dict, optional): Simulation configuration parameters
        """
        # Set default configuration
        self.config = {
            'max_steps': 1000,
            'initial_population': 30,
            'min_population': 10,
            'max_population': 100,
            'data_output_interval': 10,
            'visualization_interval': 50,
            'auto_repopulate': True,
            'mutation_rate': 0.1,  # Increased to 10% as recommended for extreme genetic diversity
            'division_threshold': 20.0,  # Further lowered division threshold to 20 as recommended
            'pattern_bonuses': True,  # Enable pattern-specific bonuses
            'min_genetic_diversity': 0.4,  # Minimum acceptable genetic diversity
            'diversity_mutation_boost': 0.05,  # Mutation rate boost when diversity is low
            'pattern_diversity_threshold': 0.5  # Minimum acceptable pattern diversity
        }
        
        # Update with user configuration if provided
        if config:
            self.config.update(config)
            
        # Create environment if not provided
        if environment is None:
            self.environment = Environment(
                size=(100, 100),
                initial_resource=100.0,
                max_resource=100.0,
                regeneration_rate=60.0,  # Further increased to 60.0 as recommended for extremely aggressive resource regeneration
                resource_cycle_enabled=True,    # Enable resource cycles by default
                resource_cycle_period=20,       # 20-step cycle period as requested
                resource_cycle_amplitude=0.3,   # 30% amplitude for resource cycles
                resource_pulse_enabled=True,    # Enable resource pulses by default
                resource_pulse_period=20,       # Pulse every 20 steps as requested
                resource_pulse_amount=20.0      # Add 20 units per pulse
            )
        else:
            self.environment = environment
            
        # Create initial protocells if not provided
        if protocells is None:
            self.protocells = [Protocell() for _ in range(self.config['initial_population'])]
        else:
            self.protocells = protocells
            
        # Track additional adaptive parameters
        self.current_mutation_rate = self.config['mutation_rate']
        self.diversity_state = {
            'genetic_diversity': 0.5,  # Initial assumption
            'pattern_entropy': 0.5,    # Initial assumption
            'low_diversity_count': 0,  # Counter for consecutive low diversity steps
            'adaptive_measures_active': False  # Flag for when adaptive measures are in effect
        }
            
        # Initialize history dictionary
        self.history = defaultdict(list)
        self.step_count = 0
        
        # Initialize metrics
        self._update_metrics()
        
    def run_step(self, repopulate=None):
        """
        Execute one simulation step, updating environment and protocells.
        
        Args:
            repopulate (bool, optional): Whether to repopulate if population is low
            
        Returns:
            dict: Updated metrics
        """
        if repopulate is None:
            repopulate = self.config['auto_repopulate']
            
        # Increment step counter
        self.step_count += 1
        
        # First, regenerate environment resources with dynamic scaling
        population_size = len(self.protocells)
        resource_ratio = self.environment.resource_level / self.environment.max_resource_level
        self.environment.regenerate_resources(population_size=population_size, resource_ratio=resource_ratio)
        
        # Track metrics for this step
        total_energy_gain = 0
        resources_depleted = 0
        
        # Update each protocell's energy and grow/divide if possible
        new_protocells = []
        for protocell in self.protocells:
            # Update energy (resources are already depleted in the environment.get_energy_gain method)
            energy_gain = protocell.update_energy(self.environment)
            total_energy_gain += energy_gain
            
            # Attempt to grow
            protocell.grow()
            
            # Check for division
            if protocell.can_divide():
                # Create new daughter cell
                daughter = protocell.divide()
                new_protocells.append(daughter)
                
        # Resource depletion is now handled directly in the environment.get_energy_gain method
        
        # Add new protocells to population
        self.protocells.extend(new_protocells)
        
        # Remove dead protocells
        self.protocells = [p for p in self.protocells if p.is_alive()]
        
        # Repopulate if needed and enabled
        if repopulate and len(self.protocells) < self.config['min_population']:
            self._repopulate()
            
        # Limit population if exceeds maximum
        if len(self.protocells) > self.config['max_population']:
            # Sort by energy and keep the highest
            self.protocells.sort(key=lambda p: p.energy, reverse=True)
            self.protocells = self.protocells[:self.config['max_population']]
            
        # Update metrics
        self._update_metrics()
        
        # Save detailed protocell data at each step (for comprehensive data export)
        if self.protocells and self.step_count % self.config.get('protocell_data_interval', 10) == 0:
            # Create data directory if it doesn't exist
            os.makedirs('data', exist_ok=True)
            
            # Create or append to the all steps protocell data file
            all_steps_file = 'data/all_steps_protocells.csv'
            
            # Check if file exists to determine if we need to write headers
            file_exists = os.path.isfile(all_steps_file)
            
            # Prepare data for all protocells at this step
            step_protocell_states = []
            for p in self.protocells:
                state = p.get_state_dict()
                state['step'] = self.step_count
                step_protocell_states.append(state)
            
            # Convert to DataFrame
            if step_protocell_states:
                step_df = pd.DataFrame(step_protocell_states)
                
                # Save with mode='a' to append data if file exists
                step_df.to_csv(all_steps_file, 
                             mode='a' if file_exists else 'w',
                             header=not file_exists,
                             index=False)
        
        # Return current metrics
        return {k: v[-1] if v else None for k, v in self.history.items()}

    def run_simulation(self, steps=None, callback=None):
        """
        Run simulation for a specified number of steps.
        
        Args:
            steps (int, optional): Number of steps to run
            callback (callable, optional): Function to call after each step
            
        Returns:
            dict: Final simulation metrics
        """
        if steps is None:
            steps = self.config['max_steps']
            
        start_time = time.time()
        
        for i in range(steps):
            # Run a single step
            metrics = self.run_step()
            
            # Call callback if provided
            if callback and callable(callback):
                continue_sim = callback(i, metrics, self)
                if continue_sim is False:
                    break
                    
            # Output data at specified intervals
            if i % self.config['data_output_interval'] == 0:
                self._log_data()
                
        end_time = time.time()
        print(f"Simulation completed in {end_time - start_time:.2f} seconds")
        
        # Save final state
        self.save_final_state()
        
        return {k: v[-1] if v else None for k, v in self.history.items()}
        
    def _update_metrics(self):
        """Update simulation metrics and store in history."""
        if not self.protocells:
            # If no protocells, record zero values
            self.history['population_size'].append(0)
            self.history['avg_energy'].append(0)
            self.history['genetic_diversity'].append(0)
            self.history['pattern_entropy'].append(0)
            self.history['resource_level'].append(self.environment.resource_level)
            self.history['avg_pattern_stability'].append(0)
            self.history['avg_age'].append(0)
            self.history['pattern_types'].append({})
            self.history['current_mutation_rate'].append(self.current_mutation_rate)
            self.history['adaptive_measures_active'].append(False)
            return
            
        # Basic metrics
        self.history['population_size'].append(len(self.protocells))
        self.history['avg_energy'].append(np.mean([p.energy for p in self.protocells]))
        self.history['resource_level'].append(self.environment.resource_level)
        
        # Genetic diversity (average Hamming distance between genomes)
        current_genetic_diversity = calculate_genetic_diversity(self.protocells)
        self.history['genetic_diversity'].append(current_genetic_diversity)
        self.diversity_state['genetic_diversity'] = current_genetic_diversity
        
        # Pattern entropy (diversity of pattern types)
        pattern_types = [p.pattern_type for p in self.protocells]
        current_pattern_entropy = calculate_pattern_entropy(pattern_types)
        self.history['pattern_entropy'].append(current_pattern_entropy)
        self.diversity_state['pattern_entropy'] = current_pattern_entropy
        
        # Pattern stability
        self.history['avg_pattern_stability'].append(np.mean([p.pattern_stability for p in self.protocells]))
        
        # Age statistics
        self.history['avg_age'].append(np.mean([p.age for p in self.protocells]))
        
        # Count of pattern types
        pattern_type_counts = {}
        for p in self.protocells:
            pattern_type_counts[p.pattern_type] = pattern_type_counts.get(p.pattern_type, 0) + 1
        self.history['pattern_types'].append(pattern_type_counts)
        
        # Genetic Diversity Monitoring and Adaptation
        # Check if genetic diversity is below minimum acceptable level
        if current_genetic_diversity < self.config['min_genetic_diversity']:
            self.diversity_state['low_diversity_count'] += 1
            
            # If diversity has been low for multiple steps, activate adaptive measures
            if self.diversity_state['low_diversity_count'] >= 3:
                self.diversity_state['adaptive_measures_active'] = True
                # Boost mutation rate to increase diversity
                self.current_mutation_rate = self.config['mutation_rate'] + self.config['diversity_mutation_boost']
                print(f"Low genetic diversity ({current_genetic_diversity:.3f}). Boosting mutation rate to {self.current_mutation_rate:.3f}")
            
        else:
            # Reset counter if diversity is acceptable
            self.diversity_state['low_diversity_count'] = 0
            
            # If previously boosted and now recovered, gradually return to normal mutation rate
            if self.diversity_state['adaptive_measures_active']:
                self.current_mutation_rate = max(
                    self.config['mutation_rate'],
                    self.current_mutation_rate - 0.01  # Gradual reduction
                )
                if self.current_mutation_rate <= self.config['mutation_rate'] + 0.005:  # Small tolerance
                    self.diversity_state['adaptive_measures_active'] = False
                    self.current_mutation_rate = self.config['mutation_rate']
                    print("Genetic diversity restored. Returning to normal mutation rate.")
        
        # Record the current mutation rate
        self.history['current_mutation_rate'].append(self.current_mutation_rate)
        self.history['adaptive_measures_active'].append(self.diversity_state['adaptive_measures_active'])
        
    def _repopulate(self):
        """Add new protocells if population is below minimum threshold."""
        current_pop = len(self.protocells)
        target_pop = max(self.config['min_population'], current_pop * 2)
        target_pop = min(target_pop, self.config['max_population'])
        
        # Number of new protocells to add
        num_new = target_pop - current_pop
        
        if num_new <= 0:
            return
            
        # If we have existing protocells, derive new ones from them
        if current_pop > 0:
            # Select parents with probability proportional to energy
            energies = np.array([p.energy for p in self.protocells])
            probs = energies / np.sum(energies)
            
            for _ in range(num_new):
                # Select parent
                parent = np.random.choice(self.protocells, p=probs)
                
                # Create child with mutation using adaptive mutation rate
                # Increase mutation rate by 6.5% (within the requested 5-8% range)
                precise_mutation_boost = 1.065  # 6.5% increase as precisely requested
                mutated_genome = parent._mutate_genome(mutation_rate=self.current_mutation_rate * precise_mutation_boost)
                
                # Add new protocell with energy boost for sustainability
                self.protocells.append(Protocell(genome=mutated_genome, energy=30.0))
        else:
            # If no protocells exist, create completely new ones with higher initial energy
            for _ in range(num_new):
                self.protocells.append(Protocell(energy=30.0))
                
    def _log_data(self):
        """Log current simulation data to database and CSV."""
        # Create data directory if it doesn't exist
        os.makedirs('data', exist_ok=True)
        
        # Format timestamp
        timestamp = time.strftime("%Y%m%d-%H%M%S")
        
        # Save current history to CSV (for backward compatibility)
        history_df = pd.DataFrame({
            'step': list(range(self.step_count + 1)),
            'population_size': self.history['population_size'],
            'avg_energy': self.history['avg_energy'],
            'resource_level': self.history['resource_level'],
            'genetic_diversity': self.history['genetic_diversity'],
            'pattern_entropy': self.history['pattern_entropy'],
            'avg_pattern_stability': self.history['avg_pattern_stability'],
            'avg_age': self.history['avg_age']
        })
        
        # Save pattern type counts at each step
        if 'pattern_types' in self.history and self.history['pattern_types']:
            for i, pattern_counts in enumerate(self.history['pattern_types']):
                if i < len(history_df):
                    # Add each pattern type as a column
                    for pattern, count in pattern_counts.items():
                        column_name = f"pattern_{pattern}_count"
                        if column_name not in history_df.columns:
                            # Initialize the column with zeros
                            history_df[column_name] = 0
                        # Set the value for this step
                        history_df.at[i, column_name] = count
        
        # Generate unique timestamp identifier for file name
        unique_id = f"{time.strftime('%Y%m%d_%H%M%S')}_{np.random.randint(10000, 99999)}"
        
        # Save the enhanced history to CSV with unique identifier
        history_df.to_csv(f'data/simulation_history_{unique_id}.csv', index=False)
        
        # Save to database if simulation_id is set
        if hasattr(self, 'simulation_id'):
            try:
                from database import update_simulation_progress, save_simulation_history
                
                # Update simulation progress
                update_simulation_progress(self.simulation_id, self.step_count)
                
                # Save current step's history
                current_metrics = {k: v[-1] if v else None for k, v in self.history.items()}
                save_simulation_history(self.simulation_id, self.step_count, current_metrics)
            except Exception as e:
                print(f"Error saving to database: {e}")
        
    def save_final_state(self):
        """Save final state of all protocells to database and CSV."""
        if not self.protocells:
            print("No protocells to save")
            return
            
        # Create data directory if it doesn't exist
        os.makedirs('data', exist_ok=True)
        
        # Extract state dictionaries for all protocells
        protocell_states = [p.get_state_dict() for p in self.protocells]
        
        # Convert to DataFrame
        protocell_df = pd.DataFrame(protocell_states)
        
        # Generate unique timestamp identifier for file name
        unique_id = f"{time.strftime('%Y%m%d_%H%M%S')}_{np.random.randint(10000, 99999)}"
        
        # Save to CSV with unique identifier
        protocell_df.to_csv(f'data/final_protocells_{unique_id}.csv', index=False)
        
        # Also save a more detailed protocell data file with step information
        # This includes data for all protocells at the current step
        step_protocell_states = []
        for p in self.protocells:
            state = p.get_state_dict()
            state['step'] = self.step_count
            step_protocell_states.append(state)
        
        # Create a unique all steps protocell data file with timestamp and random number
        if not hasattr(self, 'unique_run_id'):
            self.unique_run_id = f"{time.strftime('%Y%m%d_%H%M%S')}_{np.random.randint(10000, 99999)}"
            
        # Use the unique identifier for this run
        all_steps_file = f'data/all_steps_protocells_{self.unique_run_id}.csv'
        
        # Check if file exists to determine if we need to write headers
        file_exists = os.path.isfile(all_steps_file)
        
        # Convert to DataFrame
        step_df = pd.DataFrame(step_protocell_states)
        
        # Save with mode='a' to append data if file exists
        step_df.to_csv(all_steps_file, 
                     mode='a' if file_exists else 'w',
                     header=not file_exists,
                     index=False)
        
        # Save to database if simulation_id is set
        if hasattr(self, 'simulation_id'):
            try:
                from database import update_simulation_progress, save_protocells
                
                # Mark simulation as completed
                update_simulation_progress(self.simulation_id, self.step_count, is_completed=True)
                
                # Save final protocells
                save_protocells(self.simulation_id, self.step_count, self.protocells)
            except Exception as e:
                print(f"Error saving final state to database: {e}")
                
    def save_to_database(self, name=None):
        """Save simulation to database and return simulation_id."""
        try:
            from database import save_simulation_run, save_simulation_history, save_protocells
            
            # Save simulation run
            simulation_id = save_simulation_run(self, name)
            if simulation_id:
                self.simulation_id = simulation_id
                
                # Save current history
                for i, step in enumerate(range(self.step_count + 1)):
                    metrics = {k: v[i] if i < len(v) else None for k, v in self.history.items()}
                    save_simulation_history(simulation_id, step, metrics)
                
                # Save current protocells
                save_protocells(simulation_id, self.step_count, self.protocells)
                
                return simulation_id
        except Exception as e:
            print(f"Error saving to database: {e}")
        
        return None
        
    @classmethod
    def load_from_database(cls, simulation_id):
        """Load simulation from database."""
        try:
            from database import get_simulation_run, get_simulation_history, get_protocells
            from environment import Environment
            from protocell import Protocell
            
            # Get simulation run
            simulation_data = get_simulation_run(simulation_id)
            if not simulation_data:
                return None
                
            # Get history
            history = get_simulation_history(simulation_id)
            
            # Get protocells
            protocell_data = get_protocells(simulation_id)
            
            # Create environment
            env_config = simulation_data['config'].get('environment', {})
            environment = Environment(
                initial_resource=env_config.get('initial_resource', 100.0),
                max_resource=env_config.get('max_resource', 100.0),
                regeneration_rate=env_config.get('regeneration_rate', 10.0)
            )
            
            # Create protocells
            protocells = []
            for p_data in protocell_data:
                p = Protocell(
                    genome=p_data['genome'],
                    position=(p_data['position_x'], p_data['position_y']),
                    energy=p_data['energy']
                )
                p.age = p_data['age']
                p.radius = p_data['radius']
                p.pattern_stability = p_data['pattern_stability']
                protocells.append(p)
            
            # Create simulation
            simulation = cls(environment, protocells, simulation_data['config'])
            simulation.simulation_id = simulation_id
            simulation.history = history
            simulation.step_count = simulation_data['steps_completed']
            
            return simulation
        except Exception as e:
            print(f"Error loading from database: {e}")
            
        return None
        
    def get_history(self):
        """Get simulation history dictionary."""
        return self.history
        
    def get_protocells(self):
        """Get current protocells list."""
        return self.protocells
        
    def get_environment(self):
        """Get environment instance."""
        return self.environment
        
    def get_step_count(self):
        """Get current step count."""
        return self.step_count
