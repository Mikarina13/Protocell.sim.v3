"""
AI-powered Simulation Scenario Generator

This module provides functionality to generate diverse simulation scenarios 
based on specified goals or constraints. It uses a rule-based approach to create
parameter sets optimized for different evolutionary outcomes.

Classes:
    ScenarioGenerator: Generates simulation scenarios based on goals
    Scenario: Represents a single simulation scenario with parameters
"""

import random
import numpy as np
import json
import time
from collections import defaultdict

# Scenario templates with pre-defined parameter ranges for specific goals
SCENARIO_TEMPLATES = {
    "high_diversity": {
        "description": "Maximize genetic diversity in the protocell population",
        "parameters": {
            "initial_resource": (80, 120),           # (min, max)
            "max_resource": (100, 150),              # (min, max)
            "regeneration_rate": (40, 50),           # (min, max)
            "initial_population": (25, 40),          # (min, max)
            "min_population": (8, 15),               # (min, max)
            "max_population": (45, 65),              # (min, max)
            "mutation_rate": (0.04, 0.08),           # (min, max)
            "auto_repopulate": True,                 # Fixed
        }
    },
    "pattern_dominance": {
        "description": "Encourage dominance of specific pattern types",
        "parameters": {
            "initial_resource": (90, 120),           # (min, max)
            "max_resource": (120, 180),              # (min, max)
            "regeneration_rate": (35, 45),           # (min, max)
            "initial_population": (20, 35),          # (min, max)
            "min_population": (5, 12),               # (min, max)
            "max_population": (40, 60),              # (min, max)
            "mutation_rate": (0.02, 0.05),           # (min, max)
            "auto_repopulate": True,                 # Fixed
            "target_pattern": ["spots", "stripes", "maze"] # One will be selected
        }
    },
    "resource_competition": {
        "description": "Create intense resource competition",
        "parameters": {
            "initial_resource": (60, 90),            # (min, max)
            "max_resource": (80, 120),               # (min, max)
            "regeneration_rate": (20, 35),           # (min, max)
            "initial_population": (35, 50),          # (min, max)
            "min_population": (10, 20),              # (min, max)
            "max_population": (45, 70),              # (min, max)
            "mutation_rate": (0.03, 0.06),           # (min, max)
            "auto_repopulate": True,                 # Fixed
        }
    },
    "energy_efficiency": {
        "description": "Optimize for energy efficiency in protocells",
        "parameters": {
            "initial_resource": (70, 100),           # (min, max)
            "max_resource": (90, 130),               # (min, max)
            "regeneration_rate": (30, 40),           # (min, max)
            "initial_population": (20, 30),          # (min, max)
            "min_population": (8, 15),               # (min, max)
            "max_population": (35, 55),              # (min, max)
            "mutation_rate": (0.02, 0.05),           # (min, max)
            "auto_repopulate": True,                 # Fixed
        }
    },
    "rapid_evolution": {
        "description": "Accelerate evolutionary processes",
        "parameters": {
            "initial_resource": (90, 120),           # (min, max)
            "max_resource": (120, 150),              # (min, max)
            "regeneration_rate": (45, 55),           # (min, max)
            "initial_population": (25, 40),          # (min, max)
            "min_population": (10, 20),              # (min, max)
            "max_population": (50, 80),              # (min, max)
            "mutation_rate": (0.05, 0.09),           # (min, max)
            "auto_repopulate": True,                 # Fixed
        }
    },
    "stable_population": {
        "description": "Maintain stable population with minimal fluctuations",
        "parameters": {
            "initial_resource": (95, 110),           # (min, max)
            "max_resource": (110, 130),              # (min, max)
            "regeneration_rate": (42, 48),           # (min, max)
            "initial_population": (28, 32),          # (min, max)
            "min_population": (15, 25),              # (min, max)
            "max_population": (40, 50),              # (min, max)
            "mutation_rate": (0.03, 0.05),           # (min, max)
            "auto_repopulate": True,                 # Fixed
        }
    },
    "survival_challenge": {
        "description": "Test protocell resilience under harsh conditions",
        "parameters": {
            "initial_resource": (50, 70),            # (min, max)
            "max_resource": (70, 90),                # (min, max)
            "regeneration_rate": (15, 25),           # (min, max)
            "initial_population": (15, 25),          # (min, max)
            "min_population": (5, 10),               # (min, max)
            "max_population": (30, 45),              # (min, max)
            "mutation_rate": (0.04, 0.07),           # (min, max)
            "auto_repopulate": False,                # Fixed - no automatic repopulation for true survival test
        }
    },
    "optimized_growth": {
        "description": "Optimized settings for sustained growth and pattern diversity",
        "parameters": {
            "initial_resource": (100, 130),          # (min, max) - Starting with more resources
            "max_resource": (130, 160),              # (min, max) - Higher resource ceiling
            "regeneration_rate": (40, 50),           # (min, max) - Boosted from 15.0 to 30.0+ range
            "initial_population": (25, 35),          # (min, max) - Moderate starting population
            "min_population": (10, 15),              # (min, max) - Prevent complete extinction
            "max_population": (60, 80),              # (min, max) - Allow for larger populations
            "mutation_rate": (0.045, 0.065),         # (min, max) - Enhanced mutation rate for diversity
            "auto_repopulate": True,                 # Fixed - Automatically repopulate if needed
            "division_threshold": (30, 35),          # (min, max) - Lower division threshold (reduced from 50)
            "pattern_bonuses": True,                 # Fixed - Enable pattern-specific advantages
        }
    },
    "adaptive_survival": {
        "description": "Specialized adaptation settings with pattern diversity focus",
        "parameters": {
            "initial_resource": (85, 120),           # (min, max) - Moderate initial resources
            "max_resource": (120, 150),              # (min, max) - Moderate resource ceiling
            "regeneration_rate": (45, 55),           # (min, max) - Very aggressive regeneration rate
            "initial_population": (30, 40),          # (min, max) - Larger starting population
            "min_population": (12, 18),              # (min, max) - Higher minimum to maintain diversity
            "max_population": (70, 90),              # (min, max) - Allow very large populations
            "mutation_rate": (0.05, 0.08),           # (min, max) - Higher mutation rate to maintain diversity
            "auto_repopulate": True,                 # Fixed - Automatically repopulate if needed
            "division_threshold": (30, 32),          # (min, max) - Lowest division threshold
            "pattern_bonuses": True,                 # Fixed - Enable pattern-specific advantages
        }
    },
    "pattern_diversity_max": {
        "description": "Maximum pattern diversity with balanced advantages",
        "parameters": {
            "initial_resource": (100, 140),          # (min, max) - Abundant initial resources
            "max_resource": (140, 180),              # (min, max) - High resource ceiling
            "regeneration_rate": (50, 60),           # (min, max) - Extremely aggressive regeneration
            "initial_population": (40, 50),          # (min, max) - Very large starting population 
            "min_population": (15, 20),              # (min, max) - High minimum population
            "max_population": (80, 100),             # (min, max) - Very large maximum population
            "mutation_rate": (0.07, 0.09),           # (min, max) - Extremely high mutation rate
            "auto_repopulate": True,                 # Fixed - Automatically repopulate if needed
            "division_threshold": (28, 30),          # (min, max) - Absolute minimum division threshold
            "pattern_bonuses": True,                 # Fixed - Enable pattern-specific advantages
        }
    },
    "extreme_optimization": {
        "description": "Extreme optimization for maximum diversity and sustainability",
        "parameters": {
            "initial_resource": (120, 160),          # (min, max) - Maximum initial resources
            "max_resource": (160, 200),              # (min, max) - Maximum resource ceiling
            "regeneration_rate": (55, 65),           # (min, max) - Maximum regeneration rate
            "initial_population": (45, 55),          # (min, max) - Maximum starting population
            "min_population": (18, 25),              # (min, max) - Maximum minimum population
            "max_population": (90, 120),             # (min, max) - Maximum population capacity
            "mutation_rate": (0.09, 0.12),           # (min, max) - Maximum mutation rate (10%+)
            "auto_repopulate": True,                 # Fixed - Automatically repopulate if needed
            "division_threshold": (18, 22),          # (min, max) - Minimum division threshold (20)
            "pattern_bonuses": True,                 # Fixed - Enable pattern-specific advantages
            "maintenance_cost": (0.04, 0.06),        # (min, max) - Minimum maintenance cost (0.05)
            "energy_efficiency": (0.45, 0.55),       # (min, max) - Maximum energy efficiency (0.5)
        }
    },
}

class Scenario:
    """
    Represents a single simulation scenario with parameter settings.
    
    Attributes:
        name (str): Name of the scenario
        description (str): Description of the scenario
        parameters (dict): Dictionary of parameter settings
        id (str): Unique identifier for the scenario
    """
    def __init__(self, name, description, parameters, template_name=None):
        """
        Initialize a scenario with parameters.
        
        Args:
            name (str): Name of the scenario
            description (str): Description of the scenario
            parameters (dict): Dictionary of parameter settings
            template_name (str, optional): Name of the template used to generate this scenario
        """
        self.name = name
        self.description = description
        self.parameters = parameters
        self.template_name = template_name
        self.id = f"scenario_{int(time.time())}_{random.randint(1000, 9999)}"
        self.created_at = time.strftime("%Y-%m-%d %H:%M:%S")
    
    def to_dict(self):
        """
        Convert scenario to a dictionary for storage or display.
        
        Returns:
            dict: Dictionary representation of the scenario
        """
        return {
            "id": self.id,
            "name": self.name,
            "description": self.description,
            "parameters": self.parameters,
            "template_name": self.template_name,
            "created_at": self.created_at
        }
    
    @classmethod
    def from_dict(cls, data):
        """
        Create a scenario from a dictionary.
        
        Args:
            data (dict): Dictionary with scenario data
            
        Returns:
            Scenario: New scenario instance
        """
        scenario = cls(
            name=data["name"],
            description=data["description"],
            parameters=data["parameters"],
            template_name=data.get("template_name")
        )
        scenario.id = data.get("id", scenario.id)
        scenario.created_at = data.get("created_at", scenario.created_at)
        return scenario
    
    def to_json(self):
        """
        Convert scenario to JSON string.
        
        Returns:
            str: JSON representation of the scenario
        """
        return json.dumps(self.to_dict())
    
    @classmethod
    def from_json(cls, json_str):
        """
        Create a scenario from a JSON string.
        
        Args:
            json_str (str): JSON string with scenario data
            
        Returns:
            Scenario: New scenario instance
        """
        data = json.loads(json_str)
        return cls.from_dict(data)

class ScenarioGenerator:
    """
    Generates simulation scenarios based on specified goals or constraints.
    
    Attributes:
        templates (dict): Dictionary of scenario templates
    """
    def __init__(self, templates=None):
        """
        Initialize the scenario generator with templates.
        
        Args:
            templates (dict, optional): Dictionary of scenario templates
        """
        self.templates = templates or SCENARIO_TEMPLATES
    
    def generate_scenario(self, template_name=None, custom_constraints=None):
        """
        Generate a new scenario based on a template or custom constraints.
        
        Args:
            template_name (str, optional): Name of the template to use
            custom_constraints (dict, optional): Custom parameter constraints
            
        Returns:
            Scenario: Generated scenario
        """
        # If no template specified, randomly select one
        if template_name is None:
            template_name = random.choice(list(self.templates.keys()))
        
        # Get the template
        if template_name not in self.templates:
            raise ValueError(f"Unknown template: {template_name}")
        
        template = self.templates[template_name]
        
        # Apply custom constraints if provided
        constraints = template["parameters"].copy()
        if custom_constraints:
            for param, value in custom_constraints.items():
                if param in constraints:
                    constraints[param] = value
        
        # Generate parameters based on constraints
        parameters = {}
        for param, constraint in constraints.items():
            if param == "target_pattern":
                # Special handling for pattern type selection
                parameters[param] = random.choice(constraint)
            elif isinstance(constraint, tuple) and len(constraint) == 2:
                # Range constraint (min, max)
                min_val, max_val = constraint
                if isinstance(min_val, int) and isinstance(max_val, int):
                    parameters[param] = random.randint(min_val, max_val)
                else:
                    parameters[param] = random.uniform(min_val, max_val)
                    # Round floats to 2 decimal places for readability
                    if isinstance(parameters[param], float):
                        parameters[param] = round(parameters[param], 2)
            else:
                # Fixed value
                parameters[param] = constraint
        
        # Generate name and description
        scenario_id = random.randint(1, 999)
        name = f"{template_name.replace('_', ' ').title()} Scenario {scenario_id}"
        description = f"{template['description']} (AI-generated)"
        
        # Add max_steps parameter
        parameters["max_steps"] = random.randint(800, 1500)
        
        return Scenario(name, description, parameters, template_name)
    
    def generate_multiple_scenarios(self, count=3, template_names=None):
        """
        Generate multiple scenarios.
        
        Args:
            count (int, optional): Number of scenarios to generate
            template_names (list, optional): List of template names to use
            
        Returns:
            list: List of generated scenarios
        """
        scenarios = []
        
        # If template_names is provided, use them; otherwise, use all templates
        if template_names:
            templates_to_use = [t for t in template_names if t in self.templates]
            if not templates_to_use:
                templates_to_use = list(self.templates.keys())
        else:
            templates_to_use = list(self.templates.keys())
        
        # Generate scenarios
        for _ in range(count):
            # Pick a random template if we have more to generate than templates
            if count > len(templates_to_use):
                template_name = random.choice(templates_to_use)
            else:
                # Otherwise, go through each template
                template_name = templates_to_use[_ % len(templates_to_use)]
            
            scenarios.append(self.generate_scenario(template_name))
        
        return scenarios
    
    def get_available_templates(self):
        """
        Get a list of available template names.
        
        Returns:
            list: List of template names
        """
        return list(self.templates.keys())
    
    def get_template_description(self, template_name):
        """
        Get description for a specific template.
        
        Args:
            template_name (str): Name of the template
            
        Returns:
            str: Template description
        """
        if template_name not in self.templates:
            return "Unknown template"
        return self.templates[template_name]["description"]

# Helper functions for managing scenarios
def save_scenarios_to_file(scenarios, filename="data/ai_scenarios.json"):
    """
    Save scenarios to a file.
    
    Args:
        scenarios (list): List of Scenario objects
        filename (str, optional): Path to save the file
    """
    # Ensure the data directory exists
    import os
    os.makedirs(os.path.dirname(filename), exist_ok=True)
    
    # Convert scenarios to dictionaries
    scenario_dicts = [s.to_dict() for s in scenarios]
    
    # Save to file
    with open(filename, "w") as f:
        json.dump(scenario_dicts, f, indent=2)

def load_scenarios_from_file(filename="data/ai_scenarios.json"):
    """
    Load scenarios from a file.
    
    Args:
        filename (str, optional): Path to the file
        
    Returns:
        list: List of Scenario objects
    """
    try:
        # Check if file exists
        import os
        if not os.path.exists(filename):
            return []
        
        # Load from file
        with open(filename, "r") as f:
            scenario_dicts = json.load(f)
        
        # Convert dictionaries to Scenario objects
        scenarios = [Scenario.from_dict(s) for s in scenario_dicts]
        return scenarios
    except Exception as e:
        print(f"Error loading scenarios: {e}")
        return []

def get_template_parameter_ranges(template_name):
    """
    Get the parameter ranges for a specific template.
    
    Args:
        template_name (str): Name of the template
        
    Returns:
        dict: Dictionary of parameter ranges
    """
    if template_name not in SCENARIO_TEMPLATES:
        return {}
    
    return SCENARIO_TEMPLATES[template_name]["parameters"]

# Example usage:
if __name__ == "__main__":
    generator = ScenarioGenerator()
    
    # Generate a scenario based on a specific template
    diversity_scenario = generator.generate_scenario("high_diversity")
    print(f"Generated scenario: {diversity_scenario.name}")
    print(f"Description: {diversity_scenario.description}")
    print(f"Parameters: {diversity_scenario.parameters}")
    
    # Generate multiple scenarios
    print("\nGenerating multiple scenarios:")
    scenarios = generator.generate_multiple_scenarios(count=3)
    for scenario in scenarios:
        print(f"- {scenario.name}: {scenario.description}")
    
    # Save scenarios to file
    save_scenarios_to_file(scenarios)
    
    # Load scenarios from file
    loaded_scenarios = load_scenarios_from_file()
    print(f"\nLoaded {len(loaded_scenarios)} scenarios from file")