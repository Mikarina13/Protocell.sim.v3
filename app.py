import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os
import time
import glob
import zipfile
from environment import Environment
from protocell import Protocell
from simulation import Simulation
from reaction_diffusion import simulate_reaction_diffusion, analyze_pattern
from visualization import (
    plot_simulation_history, 
    plot_reaction_diffusion, 
    plot_protocell_metrics,
    fig_to_base64
)
from utils import load_simulation_from_csv
from ai_scenario_generator import ScenarioGenerator, Scenario, save_scenarios_to_file, load_scenarios_from_file
from environment_presets import EnvironmentPreset, PresetManager, create_preset_from_scenario
# Import database with error handling
try:
    import database
    DATABASE_AVAILABLE = True
except Exception as e:
    print(f"Database module couldn't be loaded: {e}")
    DATABASE_AVAILABLE = False

# Helper function to check database availability
def check_database_available():
    """Check if database is available and configured correctly."""
    if not DATABASE_AVAILABLE:
        st.warning("Database features are not available in this session. Data will only be saved locally.")
        return False
    
    try:
        # Test database connection with a simple query
        runs = database.get_simulation_runs()
        return True
    except Exception as e:
        st.warning(f"Database connection failed: {e}. Data will only be saved locally.")
        return False

# Set page configuration
st.set_page_config(
    page_title="Protocell Evolution Simulation",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Make sure the data directory exists
os.makedirs('data', exist_ok=True)

# Initialize session state
if 'simulation' not in st.session_state:
    st.session_state.simulation = None
if 'running' not in st.session_state:
    st.session_state.running = False
if 'step_count' not in st.session_state:
    st.session_state.step_count = 0
if 'last_update_time' not in st.session_state:
    st.session_state.last_update_time = time.time()

def create_new_simulation(config):
    """Create a new simulation with the given configuration."""
    environment = Environment(
        initial_resource=config['initial_resource'],
        max_resource=config['max_resource'],
        regeneration_rate=config['regeneration_rate']
    )
    
    protocells = [Protocell() for _ in range(config['initial_population'])]
    
    simulation_config = {
        'max_steps': config['max_steps'],
        'initial_population': config['initial_population'],
        'min_population': config['min_population'],
        'max_population': config['max_population'],
        'data_output_interval': 10,
        'visualization_interval': 1,
        'auto_repopulate': config['auto_repopulate'],
        'mutation_rate': config['mutation_rate']
    }
    
    return Simulation(environment, protocells, simulation_config)

def load_existing_simulation():
    """Load an existing simulation from CSV files."""
    if os.path.exists('data/simulation_history.csv') and os.path.exists('data/final_protocells.csv'):
        environment, protocells, history = load_simulation_from_csv(
            'data/simulation_history.csv',
            'data/final_protocells.csv'
        )
        
        if environment and protocells:
            simulation = Simulation(environment, protocells)
            # Update history with loaded data
            simulation.history = history
            simulation.step_count = len(history['population_size']) - 1
            return simulation
    
    return None

def run_simulation_step():
    """Run a single simulation step and update the UI."""
    if st.session_state.simulation and st.session_state.running:
        # Check if we've reached max steps
        if (st.session_state.step_count >= st.session_state.simulation.config['max_steps']):
            st.session_state.running = False
            return
        
        # Run step and update count
        st.session_state.simulation.run_step()
        st.session_state.step_count = st.session_state.simulation.step_count
        
        # Update time
        current_time = time.time()
        st.session_state.last_update_time = current_time

def toggle_simulation():
    """Toggle the simulation running state."""
    st.session_state.running = not st.session_state.running

def reset_simulation():
    """Reset the simulation to initial state."""
    st.session_state.simulation = None
    st.session_state.running = False
    st.session_state.step_count = 0

# Sidebar with simulation controls
st.sidebar.title("Simulation Controls")

# Initialize AI scenario generator and preset manager if not in session state
if 'scenario_generator' not in st.session_state:
    st.session_state.scenario_generator = ScenarioGenerator()

if 'preset_manager' not in st.session_state:
    st.session_state.preset_manager = PresetManager()

if 'generated_scenarios' not in st.session_state:
    st.session_state.generated_scenarios = []

if 'current_preset' not in st.session_state:
    st.session_state.current_preset = None

# Create or load simulation
if st.session_state.simulation is None:
    # Create tabs for different ways to start a simulation
    setup_tabs = st.sidebar.tabs(["Manual Setup", "Use Presets", "AI Generator"])
    
    with setup_tabs[0]:  # Manual Setup tab
        st.header("Create New Simulation")
        
        # Environment parameters
        st.subheader("Environment Parameters")
        initial_resource = st.slider("Initial Resource Level", 50, 200, 100)
        max_resource = st.slider("Max Resource Level", 50, 200, 100)
        regeneration_rate = st.slider("Resource Regeneration Rate", 1.0, 50.0, 45.0)
        
        # Resource competition info
        st.info("Resources are now depleted based on protocell energy consumption, creating a realistic ecosystem. The aggressive regeneration rate (45.0) helps balance depletion and prevents system collapse while supporting higher genetic diversity.")
        
        # Population parameters
        st.subheader("Population Parameters")
        initial_population = st.slider("Initial Population", 10, 100, 30)
        st.info("Initial population of 30 is recommended for optimal genetic diversity while maintaining resource sustainability.")
        min_population = st.slider("Minimum Population", 5, 50, 10)
        max_population = st.slider("Maximum Population", 20, 200, 50)
        
        # Evolution parameters
        st.subheader("Evolution Parameters")
        mutation_rate = st.slider("Mutation Rate", 0.001, 0.1, 0.05, format="%.3f")
        st.info("Increased default mutation rate to 5% to enhance genetic diversity and allow for more rapid adaptation.")
        auto_repopulate = st.checkbox("Auto-Repopulate", True)
        
        # Simulation parameters
        st.subheader("Simulation Parameters")
        max_steps = st.slider("Maximum Steps", 100, 2000, 1000)
        
        # Create config dictionary
        config = {
            'initial_resource': initial_resource,
            'max_resource': max_resource,
            'regeneration_rate': regeneration_rate,
            'initial_population': initial_population,
            'min_population': min_population,
            'max_population': max_population,
            'mutation_rate': mutation_rate,
            'auto_repopulate': auto_repopulate,
            'max_steps': max_steps
        }
        
        # Create button
        if st.button("Create New Simulation", key="create_new_manual"):
            st.session_state.simulation = create_new_simulation(config)
            st.session_state.step_count = 0
            
            # Save initial state to database
            simulation_name = st.text_input("Simulation Name:", 
                                          value=f"Simulation {time.strftime('%Y-%m-%d %H:%M:%S')}",
                                          key="simulation_name")
            if st.button("Save to Database", key="save_db"):
                simulation_id = st.session_state.simulation.save_to_database(simulation_name)
                if simulation_id:
                    st.session_state["simulation_id"] = simulation_id
                    st.success(f"Saved simulation to database with ID: {simulation_id}")
                else:
                    st.warning("Failed to save simulation to database")
    
    with setup_tabs[1]:  # Use Presets tab
        st.header("Environment Presets")
        
        # Get all presets
        presets = st.session_state.preset_manager.get_all_presets()
        
        if presets:
            # Create a selection list
            preset_options = {f"{p.name} ({'AI' if p.is_ai_generated else 'Manual'})": p.id for p in presets}
            selected_preset = st.selectbox("Select a preset:", 
                                          options=list(preset_options.keys()),
                                          key="preset_selector")
            
            # Get the selected preset
            preset_id = preset_options[selected_preset]
            preset = st.session_state.preset_manager.get_preset(preset_id)
            
            if preset:
                st.session_state.current_preset = preset
                
                # Show preset details
                st.subheader("Preset Details")
                st.write(f"**Description:** {preset.description}")
                st.write("**Parameters:**")
                
                # Display parameters in columns for better layout
                params = list(preset.parameters.items())
                mid = len(params) // 2
                
                col1, col2 = st.columns(2)
                with col1:
                    for key, value in params[:mid]:
                        st.write(f"- **{key.replace('_', ' ').title()}:** {value}")
                with col2:
                    for key, value in params[mid:]:
                        st.write(f"- **{key.replace('_', ' ').title()}:** {value}")
                
                # Create simulation with preset
                if st.button("Create Simulation from Preset", key="create_from_preset"):
                    st.session_state.simulation = create_new_simulation(preset.parameters)
                    st.session_state.step_count = 0
                    
                    # Mark simulations created from AI presets
                    if preset.is_ai_generated:
                        st.success("Created new simulation from AI-generated preset!")
                    else:
                        st.success("Created new simulation from preset!")
        else:
            st.info("No presets available. Create some from the Manual Setup tab or generate them with the AI Generator.")
    
    with setup_tabs[2]:  # AI Generator tab
        st.header("AI Scenario Generator")
        st.write("""
        The AI Scenario Generator automatically creates parameter sets optimized for specific 
        evolutionary goals or research questions. Select a template or generate multiple scenarios.
        """)
        
        # Get available templates
        templates = st.session_state.scenario_generator.get_available_templates()
        template_options = {t.replace('_', ' ').title(): t for t in templates}
        
        # Create two columns for UI layout
        col1, col2 = st.columns([2, 1])
        
        with col1:
            # Template selection
            selected_template_name = st.selectbox(
                "Select scenario template:", 
                options=list(template_options.keys()),
                key="template_selector"
            )
            template_id = template_options[selected_template_name]
            
            # Show template description
            template_desc = st.session_state.scenario_generator.get_template_description(template_id)
            st.info(f"**Goal:** {template_desc}")
            
            # Generate a single scenario
            if st.button("Generate Single Scenario", key="generate_single"):
                with st.spinner("Generating scenario..."):
                    scenario = st.session_state.scenario_generator.generate_scenario(template_id)
                    st.session_state.generated_scenarios = [scenario]
                    st.success(f"Generated new scenario: {scenario.name}")
            
            # Multi-scenario generation
            st.subheader("Generate Multiple Scenarios")
            num_scenarios = st.slider("Number of scenarios:", 1, 10, 3)
            
            if st.button("Generate Multiple Scenarios", key="generate_multiple"):
                with st.spinner(f"Generating {num_scenarios} scenarios..."):
                    # Generate diverse scenarios from different templates
                    scenarios = st.session_state.scenario_generator.generate_multiple_scenarios(count=num_scenarios)
                    st.session_state.generated_scenarios = scenarios
                    st.success(f"Generated {len(scenarios)} diverse scenarios")
        
        with col2:
            # Show save options
            if st.session_state.generated_scenarios:
                st.subheader("Save Options")
                save_as_preset = st.checkbox("Save as preset(s)", True)
                save_to_file = st.checkbox("Save to file", True)
                
                if st.button("Save Generated Scenarios", key="save_scenarios"):
                    # Save as presets
                    if save_as_preset:
                        for scenario in st.session_state.generated_scenarios:
                            preset = create_preset_from_scenario(scenario)
                            st.session_state.preset_manager.add_preset(preset)
                    
                    # Save to file
                    if save_to_file:
                        save_scenarios_to_file(st.session_state.generated_scenarios)
                    
                    st.success(f"Saved {len(st.session_state.generated_scenarios)} scenarios")
        
        # If scenarios have been generated, show them
        if st.session_state.generated_scenarios:
            st.subheader("Generated Scenarios")
            
            # Create tabs for each scenario
            scenario_tabs = st.tabs([s.name for s in st.session_state.generated_scenarios])
            
            for i, scenario in enumerate(st.session_state.generated_scenarios):
                with scenario_tabs[i]:
                    st.write(f"**Description:** {scenario.description}")
                    st.write("**Parameters:**")
                    
                    # Display parameters in columns for better layout
                    params = list(scenario.parameters.items())
                    mid = len(params) // 2
                    
                    col1, col2 = st.columns(2)
                    with col1:
                        for key, value in params[:mid]:
                            st.write(f"- **{key.replace('_', ' ').title()}:** {value}")
                    with col2:
                        for key, value in params[mid:]:
                            st.write(f"- **{key.replace('_', ' ').title()}:** {value}")
                    
                    # Create simulation from this scenario
                    if st.button("Create Simulation from this Scenario", key=f"create_from_scenario_{i}"):
                        st.session_state.simulation = create_new_simulation(scenario.parameters)
                        st.session_state.step_count = 0
                        st.success(f"Created new simulation from AI-generated scenario: {scenario.name}")
    
    # Add a separator
    st.sidebar.markdown("---")
    
    # Load existing simulation options
    st.sidebar.header("Load Existing Simulation")
    load_option = st.sidebar.radio("Load from:", ["CSV", "Database"], horizontal=True)
    
    if load_option == "CSV" and st.sidebar.button("Load from CSV", key="load_csv"):
        loaded_simulation = load_existing_simulation()
        if loaded_simulation:
            st.session_state.simulation = loaded_simulation
            st.session_state.step_count = loaded_simulation.step_count
        else:
            st.sidebar.error("Failed to load existing simulation. Files not found or corrupted.")
    
    elif load_option == "Database":
            # Check database availability first
            if not check_database_available():
                st.warning("Cannot access database. Please use CSV option instead.")
                simulation_runs = []
            else:
                # Get list of saved simulations
                try:
                    simulation_runs = database.get_simulation_runs()
                except Exception as e:
                    st.error(f"Error retrieving simulations: {e}")
                    simulation_runs = []
                    
            if simulation_runs:
                # Create a selection list with simulation names and IDs
                simulation_options = {f"{run['name']} (ID: {run['id']})": run['id'] for run in simulation_runs}
                selected_simulation = st.selectbox("Select a saved simulation:", 
                                                 options=list(simulation_options.keys()),
                                                 key="simulation_selector")
                
                if st.button("Load Selected", key="load_db"):
                    simulation_id = simulation_options[selected_simulation]
                    loaded_simulation = Simulation.load_from_database(simulation_id)
                    
                    if loaded_simulation:
                        st.session_state.simulation = loaded_simulation
                        st.session_state.step_count = loaded_simulation.step_count
                        st.success(f"Loaded simulation with ID: {simulation_id}")
                    else:
                        st.error("Failed to load simulation from database")
            else:
                st.info("No saved simulations found in database")

# If simulation exists, show control buttons
if st.session_state.simulation is not None:
    st.sidebar.subheader("Simulation Controls")
    
    col1, col2, col3 = st.sidebar.columns(3)
    with col1:
        if st.button("▶️ Run" if not st.session_state.running else "⏸️ Pause"):
            toggle_simulation()
    
    with col2:
        if st.button("▶️ Step"):
            run_simulation_step()
    
    with col3:
        if st.button("🔄 Reset"):
            reset_simulation()
    
    # Show current simulation stats
    st.sidebar.subheader("Current Stats")
    
    if st.session_state.simulation:
        history = st.session_state.simulation.history
        current_step = st.session_state.simulation.step_count
        
        if current_step > 0:
            st.sidebar.text(f"Step: {current_step}")
            st.sidebar.text(f"Population: {history['population_size'][-1]}")
            st.sidebar.text(f"Avg Energy: {history['avg_energy'][-1]:.2f}")
            st.sidebar.text(f"Resource Level: {history['resource_level'][-1]:.2f}")
            st.sidebar.text(f"Pattern Types:")
            
            # Show pattern type distribution
            if 'pattern_types' in history and history['pattern_types']:
                pattern_counts = history['pattern_types'][-1]
                for pattern, count in pattern_counts.items():
                    st.sidebar.text(f"  - {pattern}: {count}")
    
    # Pattern Explorer
    st.sidebar.subheader("Pattern Explorer")
    st.sidebar.text("Explore reaction-diffusion patterns")
    
    f_param = st.sidebar.slider("Feed Rate (F)", 0.01, 0.15, 0.055, 0.005)
    k_param = st.sidebar.slider("Kill Rate (K)", 0.01, 0.07, 0.062, 0.002)
    
    if st.sidebar.button("Generate Pattern"):
        with st.spinner("Generating pattern..."):
            pattern_result = analyze_pattern(f_param, k_param, 0.2, 0.8)
            st.session_state.pattern_result = pattern_result

# Main content area
st.title("Protocell Evolution Simulation")

if st.session_state.simulation is None:
    # Show welcome message if no simulation is running
    st.write("""
    ## Welcome to the Protocell Evolution Simulation
    
    This interactive simulation models the evolution of protocells based on reaction-diffusion 
    patterns, exploring concepts related to the origins of life.
    
    ### Key Features:
    - **Dynamic Resource Competition**: Resources regenerate and deplete based on protocell consumption, creating realistic ecological dynamics
    - **Adaptive Behaviors**: Protocells adjust growth, division, and maintenance based on energy levels and environmental stress
    - **Pattern-Based Efficiency**: Different reaction-diffusion patterns have varying energy efficiencies, with stable patterns requiring less energy
    - **Evolutionary Dynamics**: Genomes mutate and pass to offspring, with adaptive mutation rates based on environmental stress
    - **AI-Powered Scenario Generator**: Automatically generate optimized parameter sets for exploring specific evolutionary questions
    - **Environment Presets**: Save and load parameter configurations for reproducible experiments
    - **Database Integration**: Save and compare multiple simulation runs to analyze evolutionary outcomes
    
    ### Getting Started:
    1. Use the tabs in the sidebar to:
       - **Manual Setup**: Configure parameters yourself (recommended: Resource Regeneration Rate=45, Initial Population=30, Mutation Rate=0.05)
       - **Use Presets**: Load from saved parameter configurations
       - **AI Generator**: Let the AI create optimized scenarios based on your research goals
    2. Create a new simulation from any of these starting points
    3. Use the controls to run, pause, step through, or reset the simulation (run to 500-1000 steps for best results)
    4. Explore the visualizations and data to understand the evolutionary dynamics
    
    ### Pattern Explorer:
    Use the Pattern Explorer in the sidebar to generate and visualize different reaction-diffusion patterns.
    
    ### AI Scenario Generator:
    The AI Scenario Generator creates parameter sets optimized for specific evolutionary outcomes or research questions. It analyzes the complex interactions between parameters to create environments that promote particular evolutionary trajectories.
    """)
    
    # Show pattern explorer results if available
    if hasattr(st.session_state, 'pattern_result'):
        pattern = st.session_state.pattern_result
        st.subheader(f"Sample Pattern: {pattern['pattern_type'].title()}")
        
        col1, col2 = st.columns(2)
        with col1:
            fig, _ = plot_reaction_diffusion(pattern['u'], pattern['v'], 
                                            f"Pattern Type: {pattern['pattern_type'].title()}")
            st.pyplot(fig)
        
        with col2:
            st.write(f"**Pattern Type:** {pattern['pattern_type'].title()}")
            st.write(f"**Stability:** {pattern['stability']:.3f}")
            st.write(f"**Complexity:** {pattern['complexity']:.3f}")
            st.write(f"**Scale:** {pattern['scale']:.3f}")
            st.write("""
            **Pattern Properties:**
            - **Stability**: Higher values mean more stable patterns that require less energy to maintain
            - **Complexity**: Measures the information content or entropy of the pattern
            - **Scale**: Approximate measure of the pattern's wavelength or feature size
            """)
else:
    # Run a simulation step if it's set to running
    if st.session_state.running:
        run_simulation_step()
        st.rerun()
    
    # Show simulation visualizations
    col1, col2 = st.columns([2, 1])
    
    with col1:
        # Show simulation history plots
        st.subheader("Simulation History")
        history = st.session_state.simulation.history
        if history and len(history['population_size']) > 1:
            fig, _ = plot_simulation_history(history)
            st.pyplot(fig)
        else:
            st.info("Run the simulation to see history plots")
    
    with col2:
        # Show protocell metrics
        st.subheader("Protocell Population")
        protocells = st.session_state.simulation.get_protocells()
        if protocells:
            fig, _ = plot_protocell_metrics(protocells)
            st.pyplot(fig)
        else:
            st.info("No protocells currently in the simulation")
    
    # Show selected protocell details
    st.subheader("Individual Protocell Details")
    
    if protocells:
        # Group protocells by pattern type
        pattern_groups = {}
        for p in protocells:
            if p.pattern_type not in pattern_groups:
                pattern_groups[p.pattern_type] = []
            pattern_groups[p.pattern_type].append(p)
        
        # Create tabs for each pattern type
        pattern_tabs = st.tabs(list(pattern_groups.keys()))
        
        for i, pattern_type in enumerate(pattern_groups.keys()):
            with pattern_tabs[i]:
                group_protocells = pattern_groups[pattern_type]
                
                # Select a representative protocell from this group
                selected_protocell = max(group_protocells, key=lambda p: p.pattern_stability)
                
                # Create columns
                col1, col2 = st.columns([1, 2])
                
                with col1:
                    # Show protocell details
                    st.write(f"**ID:** {id(selected_protocell) % 10000}")
                    st.write(f"**Energy:** {selected_protocell.energy:.2f}")
                    st.write(f"**Age:** {selected_protocell.age}")
                    st.write(f"**Radius:** {selected_protocell.radius:.2f}")
                    st.write(f"**Pattern Type:** {selected_protocell.pattern_type}")
                    st.write(f"**Pattern Stability:** {selected_protocell.pattern_stability:.3f}")
                    st.write("**Parameters:**")
                    for param, value in selected_protocell.parameters.items():
                        st.write(f"  - {param}: {value:.3f}")
                
                with col2:
                    # Generate and show pattern
                    f = selected_protocell.parameters['f']
                    k = selected_protocell.parameters['k']
                    da = selected_protocell.parameters['da']
                    db = selected_protocell.parameters['db']
                    
                    # Only regenerate if pattern doesn't exist
                    if not hasattr(st.session_state, f'pattern_{id(selected_protocell) % 10000}'):
                        with st.spinner("Generating pattern..."):
                            u, v = simulate_reaction_diffusion(f, k, da, db, grid_size=50, steps=100)
                            st.session_state[f'pattern_{id(selected_protocell) % 10000}'] = (u, v)
                    
                    u, v = st.session_state[f'pattern_{id(selected_protocell) % 10000}']
                    fig, _ = plot_reaction_diffusion(u, v, f"{pattern_type.title()} Pattern")
                    st.pyplot(fig)
    else:
        st.info("No protocells to display")
    
    # Data section
    st.subheader("Data")
    
    # Show table of current protocells
    if protocells:
        # Convert protocells to DataFrame
        protocell_data = [p.get_state_dict() for p in protocells]
        df = pd.DataFrame(protocell_data)
        
        # Select columns to display
        display_columns = ['energy', 'age', 'pattern_type', 'pattern_stability', 'f', 'k']
        
        # Show data
        st.dataframe(df[display_columns])
        
        # Data management tabs
        data_tabs = st.tabs(["Local Storage", "Database Management", "Analysis"])
        
        with data_tabs[0]:  # Local Storage
            st.subheader("Save and Download Simulation Data")
            
            col1, col2 = st.columns(2)
            
            with col1:
                if st.button("Save to CSV Files"):
                    st.session_state.simulation._log_data()
                    st.session_state.simulation.save_final_state()
                    
                    # Generate timestamp for display
                    timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
                    
                    st.success(f"Simulation data saved to CSV files with timestamp {timestamp}")
                    st.info("Files are saved with unique identifiers to prevent overwriting previous exports")
            
                # Add download buttons for simulation data
                # Find most recent history file using glob
                history_files = glob.glob('data/simulation_history_*.csv')
                if history_files:
                    # Sort by modification time, newest first
                    latest_history = max(history_files, key=os.path.getmtime)
                    with open(latest_history, 'rb') as f:
                        history_data = f.read()
                    # Extract the unique ID for the filename
                    unique_id = os.path.basename(latest_history).replace('simulation_history_', '').replace('.csv', '')
                    st.download_button(
                        label="Download Latest History Data",
                        data=history_data,
                        file_name=f"simulation_history_{unique_id}.csv",
                        mime="text/csv"
                    )
                
                # Find most recent protocell file using glob
                protocell_files = glob.glob('data/final_protocells_*.csv')
                if protocell_files:
                    # Sort by modification time, newest first
                    latest_protocell = max(protocell_files, key=os.path.getmtime)
                    with open(latest_protocell, 'rb') as f:
                        protocell_data = f.read()
                    # Extract the unique ID for the filename
                    unique_id = os.path.basename(latest_protocell).replace('final_protocells_', '').replace('.csv', '')
                    st.download_button(
                        label="Download Latest Protocell Data",
                        data=protocell_data,
                        file_name=f"final_protocells_{unique_id}.csv",
                        mime="text/csv"
                    )
                
                # Find most recent all steps file using glob
                all_steps_files = glob.glob('data/all_steps_protocells_*.csv')
                if all_steps_files:
                    # Sort by modification time, newest first
                    latest_all_steps = max(all_steps_files, key=os.path.getmtime)
                    with open(latest_all_steps, 'rb') as f:
                        all_steps_data = f.read()
                    # Extract the unique ID for the filename
                    unique_id = os.path.basename(latest_all_steps).replace('all_steps_protocells_', '').replace('.csv', '')
                    st.download_button(
                        label="Download Latest All Steps Data",
                        data=all_steps_data,
                        file_name=f"all_steps_protocells_{unique_id}.csv",
                        mime="text/csv",
                        help="Contains detailed information about energy, age, pattern stability, and pattern types at each recorded step"
                    )
                    
                # Add a "Create Master File" button that combines all history and protocell files
                if glob.glob('data/simulation_history_*.csv') or glob.glob('data/final_protocells_*.csv'):
                    if st.button("Create and Download Master Results File"):
                        # Create master history file
                        master_history_df = pd.DataFrame()
                        history_files = glob.glob('data/simulation_history_*.csv')
                        
                        # Process all history files
                        for i, file_path in enumerate(history_files):
                            try:
                                # Extract the unique ID from filename
                                file_id = os.path.basename(file_path).replace('simulation_history_', '').replace('.csv', '')
                                
                                # Read the CSV data
                                df = pd.read_csv(file_path)
                                
                                # Add simulation ID column
                                df['simulation_id'] = f"sim_{file_id}"
                                
                                # Append to master dataframe
                                if i == 0:
                                    master_history_df = df
                                else:
                                    master_history_df = pd.concat([master_history_df, df], ignore_index=True)
                            except Exception as e:
                                st.warning(f"Error processing file {file_path}: {e}")
                        
                        # Create master protocell file
                        master_protocell_df = pd.DataFrame()
                        protocell_files = glob.glob('data/final_protocells_*.csv')
                        
                        # Process all protocell files
                        for i, file_path in enumerate(protocell_files):
                            try:
                                # Extract the unique ID from filename
                                file_id = os.path.basename(file_path).replace('final_protocells_', '').replace('.csv', '')
                                
                                # Read the CSV data
                                df = pd.read_csv(file_path)
                                
                                # Add simulation ID column
                                df['simulation_id'] = f"sim_{file_id}"
                                
                                # Append to master dataframe
                                if i == 0:
                                    master_protocell_df = df
                                else:
                                    master_protocell_df = pd.concat([master_protocell_df, df], ignore_index=True)
                            except Exception as e:
                                st.warning(f"Error processing file {file_path}: {e}")
                        
                        # Save master files
                        timestamp = time.strftime("%Y%m%d_%H%M%S")
                        master_history_path = f'data/MASTER_history_{timestamp}.csv'
                        master_protocell_path = f'data/MASTER_protocells_{timestamp}.csv'
                        
                        if not master_history_df.empty:
                            master_history_df.to_csv(master_history_path, index=False)
                        
                        if not master_protocell_df.empty:
                            master_protocell_df.to_csv(master_protocell_path, index=False)
                        
                        # Create a zip file containing both master files
                        import zipfile
                        
                        master_zip_path = f'data/MASTER_combined_results_{timestamp}.zip'
                        with zipfile.ZipFile(master_zip_path, 'w') as zipf:
                            if not master_history_df.empty:
                                zipf.write(master_history_path, os.path.basename(master_history_path))
                            if not master_protocell_df.empty:
                                zipf.write(master_protocell_path, os.path.basename(master_protocell_path))
                        
                        # Provide download button for the zip file
                        with open(master_zip_path, 'rb') as f:
                            master_data = f.read()
                        
                        st.download_button(
                            label="Download Master Combined Results",
                            data=master_data,
                            file_name=f"MASTER_combined_results_{timestamp}.zip",
                            mime="application/zip",
                            help="Combined file containing all simulation history and protocell data"
                        )
                        
                        st.success(f"Master file created successfully with data from {len(history_files)} history files and {len(protocell_files)} protocell files")
                    
                    st.info("The master file combines data from all your previous simulation runs, adding a unique simulation ID to each record for easy filtering and analysis.")
            
            with col2:
                # Add sample data download section
                st.subheader("Sample Data Files")
                st.write("Download sample data files for reference or analysis:")
                
                # Sample protocell data from attached assets
                if os.path.exists('attached_assets/2025-03-28T13-40_export.csv'):
                    with open('attached_assets/2025-03-28T13-40_export.csv', 'rb') as f:
                        sample_data = f.read()
                    st.download_button(
                        label="Download Sample Protocell Data",
                        data=sample_data,
                        file_name="sample_protocell_data.csv",
                        mime="text/csv"
                    )
        
        with data_tabs[1]:  # Database Management
            col1, col2 = st.columns(2)
            
            with col1:
                simulation_name = st.text_input("Simulation Name:",
                                             value=f"Simulation {time.strftime('%Y-%m-%d %H:%M:%S')}",
                                             key="db_save_name")
                if st.button("Save to Database"):
                    simulation_id = st.session_state.simulation.save_to_database(simulation_name)
                    if simulation_id:
                        st.session_state["simulation_id"] = simulation_id
                        st.success(f"Saved simulation to database with ID: {simulation_id}")
                    else:
                        st.warning("Failed to save simulation to database")
            
            with col2:
                st.subheader("Saved Simulations")
                simulation_runs = database.get_simulation_runs()
                
                if simulation_runs:
                    # Create a DataFrame of saved simulations
                    sim_df = pd.DataFrame([{
                        'ID': run['id'],
                        'Name': run['name'],
                        'Date': run['created_at'] if isinstance(run['created_at'], str) else run['created_at'].strftime('%Y-%m-%d %H:%M'),
                        'Steps': run['steps_completed'],
                        'Status': 'Completed' if run['is_completed'] else 'In Progress'
                    } for run in simulation_runs])
                    
                    st.dataframe(sim_df, width=400)
                    
                    # Delete option
                    selected_sim = st.selectbox("Select simulation:", 
                                             options=[f"{run['name']} (ID: {run['id']})" for run in simulation_runs],
                                             key="delete_selector")
                    
                    # Extract ID from selection
                    sim_id = int(selected_sim.split("ID: ")[1].split(")")[0])
                    
                    col1, col2 = st.columns(2)
                    with col1:
                        if st.button("Delete Selected"):
                            # Confirm deletion
                            if st.checkbox("Confirm deletion", key="confirm_delete"):
                                try:
                                    database.delete_simulation(sim_id)
                                    st.success(f"Deleted simulation with ID: {sim_id}")
                                    st.rerun()  # Refresh page to show updated list
                                except Exception as e:
                                    st.error(f"Error deleting simulation: {e}")
                    
                    with col2:
                        if st.button("Load Selected"):
                            loaded_simulation = Simulation.load_from_database(sim_id)
                            
                            if loaded_simulation:
                                st.session_state.simulation = loaded_simulation
                                st.session_state.step_count = loaded_simulation.step_count
                                st.success(f"Loaded simulation with ID: {sim_id}")
                                st.rerun()  # Refresh page to show loaded simulation
                            else:
                                st.error("Failed to load simulation from database")
                else:
                    st.info("No saved simulations found in database")
        
        with data_tabs[2]:  # Analysis
            st.subheader("Comparative Analysis")
            
            # Get list of simulations for comparison
            simulation_runs = database.get_simulation_runs()
            if simulation_runs:
                # Allow user to select multiple simulations for comparison
                simulation_options = {f"{run['name']} (ID: {run['id']})": run['id'] for run in simulation_runs}
                selected_sims = st.multiselect("Select simulations to compare:", 
                                              options=list(simulation_options.keys()),
                                              key="compare_selector")
                
                if selected_sims and st.button("Compare Selected"):
                    try:
                        # Extract IDs
                        sim_ids = [simulation_options[sim] for sim in selected_sims]
                        
                        # Get history data for each simulation
                        histories = {}
                        for sim_id in sim_ids:
                            sim_data = database.get_simulation_run(sim_id)
                            history = database.get_simulation_history(sim_id)
                            
                            if history:
                                # Add to comparison dict with simulation name as key
                                histories[f"{sim_data['name']} (ID: {sim_id})"] = history
                        
                        if histories:
                            # Create comparison plot
                            fig, axs = plt.subplots(2, 2, figsize=(12, 8))
                            
                            # Plot population size for each simulation
                            for name, history in histories.items():
                                steps = list(range(len(history['population_size'])))
                                axs[0, 0].plot(steps, history['population_size'], label=name)
                            axs[0, 0].set_title("Population Size")
                            axs[0, 0].set_xlabel("Step")
                            axs[0, 0].set_ylabel("Population")
                            axs[0, 0].legend()
                            
                            # Plot avg energy
                            for name, history in histories.items():
                                steps = list(range(len(history['avg_energy'])))
                                axs[0, 1].plot(steps, history['avg_energy'], label=name)
                            axs[0, 1].set_title("Average Energy")
                            axs[0, 1].set_xlabel("Step")
                            axs[0, 1].set_ylabel("Energy")
                            axs[0, 1].legend()
                            
                            # Plot resource level
                            for name, history in histories.items():
                                steps = list(range(len(history['resource_level'])))
                                axs[1, 0].plot(steps, history['resource_level'], label=name)
                            axs[1, 0].set_title("Resource Level")
                            axs[1, 0].set_xlabel("Step")
                            axs[1, 0].set_ylabel("Resource")
                            axs[1, 0].legend()
                            
                            # Plot genetic diversity
                            for name, history in histories.items():
                                steps = list(range(len(history['genetic_diversity'])))
                                axs[1, 1].plot(steps, history['genetic_diversity'], label=name)
                            axs[1, 1].set_title("Genetic Diversity")
                            axs[1, 1].set_xlabel("Step")
                            axs[1, 1].set_ylabel("Diversity")
                            axs[1, 1].legend()
                            
                            plt.tight_layout()
                            st.pyplot(fig)
                            
                            # Add detailed stats
                            st.subheader("Comparison Statistics")
                            
                            # Create comparison table
                            stats = []
                            for name, history in histories.items():
                                stats.append({
                                    'Simulation': name,
                                    'Final Population': history['population_size'][-1] if history['population_size'] else 0,
                                    'Final Avg Energy': history['avg_energy'][-1] if history['avg_energy'] else 0,
                                    'Final Resource Level': history['resource_level'][-1] if history['resource_level'] else 0,
                                    'Final Genetic Diversity': history['genetic_diversity'][-1] if history['genetic_diversity'] else 0,
                                    'Steps Completed': len(history['population_size']) - 1 if history['population_size'] else 0
                                })
                            
                            stats_df = pd.DataFrame(stats)
                            st.dataframe(stats_df)
                            
                    except Exception as e:
                        st.error(f"Error comparing simulations: {e}")
                        
            else:
                st.info("No simulations available for comparison. Run and save at least two simulations first.")
