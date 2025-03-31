import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os
import time
import glob
import zipfile
import base64
import uuid
import io
from matplotlib.backends.backend_agg import FigureCanvasAgg as FigureCanvas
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
# New session state variables for multi-simulation feature
if 'generated_scenarios' not in st.session_state:
    st.session_state.generated_scenarios = []
if 'last_multi_sim_settings' not in st.session_state:
    st.session_state.last_multi_sim_settings = {
        'template_id': 'adaptive_survival',  # Default template
        'num_scenarios': 10,
        'last_scenarios': []
    }

def create_new_simulation(config):
    """Create a new simulation with the given configuration."""
    # Check for new environmental variability parameters
    resource_cycle_enabled = config.get('resource_cycle_enabled', True)
    resource_cycle_period = config.get('resource_cycle_period', 20)
    resource_cycle_amplitude = config.get('resource_cycle_amplitude', 0.3)
    resource_pulse_enabled = config.get('resource_pulse_enabled', True)
    resource_pulse_period = config.get('resource_pulse_period', 20)
    resource_pulse_amount = config.get('resource_pulse_amount', 20.0)
    
    environment = Environment(
        initial_resource=config['initial_resource'],
        max_resource=config['max_resource'],
        regeneration_rate=config['regeneration_rate'],
        # Add environmental variability parameters
        resource_cycle_enabled=resource_cycle_enabled,
        resource_cycle_period=resource_cycle_period,
        resource_cycle_amplitude=resource_cycle_amplitude,
        resource_pulse_enabled=resource_pulse_enabled,
        resource_pulse_period=resource_pulse_period,
        resource_pulse_amount=resource_pulse_amount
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
        'mutation_rate': config['mutation_rate'],
        # Include environmental variability parameters in config for future reference
        'resource_cycle_enabled': resource_cycle_enabled,
        'resource_cycle_period': resource_cycle_period,
        'resource_cycle_amplitude': resource_cycle_amplitude,
        'resource_pulse_enabled': resource_pulse_enabled,
        'resource_pulse_period': resource_pulse_period,
        'resource_pulse_amount': resource_pulse_amount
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
    
def get_image_download_link(fig, filename, text):
    """
    Generates a link to download a matplotlib figure as a PNG/PDF/SVG.
    
    Args:
        fig: Matplotlib figure object
        filename: Name of the file to download
        text: Text to display on the download link
        
    Returns:
        str: HTML download link
    """
    # Save figure to a BytesIO buffer
    buf = io.BytesIO()
    canvas = FigureCanvas(fig)
    
    # Determine file format from filename extension
    format_type = filename.split('.')[-1].lower()
    if format_type == 'pdf':
        fig.savefig(buf, format='pdf', bbox_inches='tight')
    elif format_type == 'svg':
        fig.savefig(buf, format='svg', bbox_inches='tight')
    else:  # Default to PNG
        fig.savefig(buf, format='png', dpi=300, bbox_inches='tight')
    
    # Encode the bytes data to base64
    data = base64.b64encode(buf.getbuffer()).decode("utf8")
    
    # Determine MIME type based on file format
    if format_type == 'pdf':
        mime_type = "application/pdf"
    elif format_type == 'svg':
        mime_type = "image/svg+xml"
    else:
        mime_type = "image/png"
    
    # Create an HTML link for download
    href = f'<a href="data:{mime_type};base64,{data}" download="{filename}">{text}</a>'
    return href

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

# Initialize storage for multi-simulation settings
if 'last_multi_sim_settings' not in st.session_state:
    st.session_state.last_multi_sim_settings = {
        'template_id': 'extreme_optimization', 
        'num_scenarios': 10,
        'last_scenarios': []
    }

# Create or load simulation
if st.session_state.simulation is None:
    # Create tabs for different ways to start a simulation
    setup_tabs = st.sidebar.tabs(["Manual Setup", "Use Presets", "AI Generator", "Quick Multi-Sim"])
    
    with setup_tabs[0]:  # Manual Setup tab
        st.header("Create New Simulation")
        
        # Environment parameters
        st.subheader("Environment Parameters")
        initial_resource = st.slider("Initial Resource Level", 50, 200, 100)
        max_resource = st.slider("Max Resource Level", 50, 200, 100)
        regeneration_rate = st.slider("Resource Regeneration Rate", 1.0, 50.0, 45.0)
        
        # Environmental Variability Parameters
        st.subheader("Environmental Variability")
        
        # Resource cycles parameters
        resource_cycle_enabled = st.checkbox("Enable Resource Cycles", True,
                                           help="Enable cyclical fluctuations in resource regeneration rate")
        
        resource_cycle_col1, resource_cycle_col2 = st.columns(2)
        with resource_cycle_col1:
            resource_cycle_period = st.slider("Cycle Period (steps)", 5, 50, 20,
                                            help="Number of steps for a complete resource cycle")
        with resource_cycle_col2:
            resource_cycle_amplitude = st.slider("Cycle Amplitude", 0.1, 0.5, 0.3, 
                                              format="%.2f",
                                              help="Magnitude of cycle fluctuation (±30% by default)")
        
        # Resource pulse parameters
        resource_pulse_enabled = st.checkbox("Enable Resource Pulses", True,
                                           help="Enable periodic resource pulses for environmental disruption")
        
        resource_pulse_col1, resource_pulse_col2 = st.columns(2)
        with resource_pulse_col1:
            resource_pulse_period = st.slider("Pulse Period (steps)", 5, 50, 20,
                                            help="Number of steps between resource pulses")
        with resource_pulse_col2:
            resource_pulse_amount = st.slider("Pulse Amount", 5.0, 40.0, 20.0,
                                           help="Amount of resources added during each pulse")
        
        # Resource competition info
        st.info("Resources are now depleted based on protocell energy consumption, creating a realistic ecosystem. The aggressive regeneration rate (45.0) helps balance depletion and prevents system collapse while supporting higher genetic diversity. Environmental variability through resource cycles and pulses creates selection pressure for adaptable protocells.")
        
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
        max_steps = st.slider("Maximum Steps", 100, 2000, 150)  # Changed default from 1000 to 150 as requested
        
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
            'max_steps': max_steps,
            # Add the environmental variability parameters
            'resource_cycle_enabled': resource_cycle_enabled,
            'resource_cycle_period': resource_cycle_period,
            'resource_cycle_amplitude': resource_cycle_amplitude,
            'resource_pulse_enabled': resource_pulse_enabled,
            'resource_pulse_period': resource_pulse_period,
            'resource_pulse_amount': resource_pulse_amount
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
    
    with setup_tabs[3]:  # Quick Multi-Sim tab
        st.header("Quick Multi-Simulation")
        st.write("""
        ### Run 10 simulations at once! 
        Generate multiple AI optimized scenarios and instantly run them with a single click.
        Perfect for quickly exploring diverse evolutionary outcomes or repeating the same batch of scenarios.
        """)
        
        st.subheader("Multi-Simulation Settings")
        
        # Template selection for quick multi-sim
        templates = st.session_state.scenario_generator.get_available_templates()
        template_options = {t.replace('_', ' ').title(): t for t in templates}
        
        selected_template_name = st.selectbox(
            "Template:", 
            options=list(template_options.keys()),
            index=list(template_options.values()).index(st.session_state.last_multi_sim_settings['template_id']) 
                if st.session_state.last_multi_sim_settings['template_id'] in template_options.values() else 0,
            key="multi_template_selector"
        )
        template_id = template_options[selected_template_name]
        
        # Update the stored template_id when changed
        if template_id != st.session_state.last_multi_sim_settings['template_id']:
            st.session_state.last_multi_sim_settings['template_id'] = template_id
        
        # Number of scenarios selection
        num_scenarios = st.slider(
            "Number of simulations:", 1, 20, 
            st.session_state.last_multi_sim_settings['num_scenarios'],
            key="multi_num_scenarios"
        )
        
        # Update stored num_scenarios when changed
        if num_scenarios != st.session_state.last_multi_sim_settings['num_scenarios']:
            st.session_state.last_multi_sim_settings['num_scenarios'] = num_scenarios
        
        # Show template description
        template_desc = st.session_state.scenario_generator.get_template_description(template_id)
        st.info(f"**Template Goal:** {template_desc}")
        
        # Generate button with clear labeling
        col1, col2 = st.columns(2)
        
        with col1:
            if st.button(f"🚀 Generate {num_scenarios} New Simulations", key="multi_generate"):
                with st.spinner(f"Generating {num_scenarios} optimized scenarios..."):
                    # Generate scenarios with the same template (more consistent results)
                    scenarios = []
                    for i in range(num_scenarios):
                        scenario = st.session_state.scenario_generator.generate_scenario(template_id)
                        scenarios.append(scenario)
                    
                    # Save to session state
                    st.session_state.generated_scenarios = scenarios
                    st.session_state.last_multi_sim_settings['last_scenarios'] = scenarios
                    
                    # Save as presets automatically
                    for scenario in scenarios:
                        preset = create_preset_from_scenario(scenario)
                        st.session_state.preset_manager.add_preset(preset)
                    
                    st.success(f"✅ Generated {len(scenarios)} scenarios with '{selected_template_name}' template")
                    st.info("Select any scenario below to start a simulation, or use the 'Repeat Last Batch' button to generate the same settings again.")
        
        with col2:
            # "Repeat Last Batch" button to regenerate the same scenarios
            if st.button("🔄 Repeat Last Batch", key="repeat_last_batch"):
                if st.session_state.last_multi_sim_settings['last_scenarios']:
                    # Use the same template and count as before
                    template_id = st.session_state.last_multi_sim_settings['template_id']
                    num_to_generate = len(st.session_state.last_multi_sim_settings['last_scenarios'])
                    
                    with st.spinner(f"Regenerating {num_to_generate} scenarios with same settings..."):
                        # Generate scenarios with the same template
                        scenarios = []
                        for i in range(num_to_generate):
                            scenario = st.session_state.scenario_generator.generate_scenario(template_id)
                            scenarios.append(scenario)
                        
                        # Save to session state
                        st.session_state.generated_scenarios = scenarios
                        st.session_state.last_multi_sim_settings['last_scenarios'] = scenarios
                        
                        # Save as presets automatically
                        for scenario in scenarios:
                            preset = create_preset_from_scenario(scenario)
                            st.session_state.preset_manager.add_preset(preset)
                        
                        template_name = [k for k, v in template_options.items() if v == template_id][0]
                        st.success(f"✅ Regenerated {len(scenarios)} scenarios with '{template_name}' template")
                else:
                    st.warning("No previous batch found. Generate a batch first.")
        
        # Show generated scenarios in a compact grid layout
        if st.session_state.generated_scenarios:
            st.subheader("Select a Simulation to Run")
            
            # Determine grid layout based on number of scenarios
            num_cols = 2
            num_scenarios = len(st.session_state.generated_scenarios)
            
            # Create a grid of scenario cards
            rows = []
            for i in range(0, num_scenarios, num_cols):
                # Create a row with up to num_cols columns
                cols = st.columns(num_cols)
                row_scenarios = st.session_state.generated_scenarios[i:i+num_cols]
                
                for j, scenario in enumerate(row_scenarios):
                    with cols[j]:
                        # Create a card-like container for each scenario
                        st.markdown(f"### 🧬 {scenario.name}")
                        st.markdown(f"**Description:** {scenario.description}")
                        
                        # Show 3 key parameters for quick reference
                        st.markdown("**Key Parameters:**")
                        if 'mutation_rate' in scenario.parameters:
                            st.markdown(f"- Mutation Rate: **{scenario.parameters['mutation_rate']:.3f}**")
                        if 'regeneration_rate' in scenario.parameters:
                            st.markdown(f"- Regeneration: **{scenario.parameters['regeneration_rate']:.1f}**")
                        if 'initial_population' in scenario.parameters:
                            st.markdown(f"- Initial Pop: **{scenario.parameters['initial_population']}**")
                        
                        # Button to create simulation from this scenario
                        if st.button("▶️ Run This Simulation", key=f"run_multi_sim_{i+j}"):
                            st.session_state.simulation = create_new_simulation(scenario.parameters)
                            st.session_state.step_count = 0
                            st.success(f"Created new simulation from scenario: {scenario.name}")
    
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
    
    # Parameter Dashboard - NEW FEATURE
    with st.expander("Parameter Dashboard", expanded=True):
        st.subheader("Current Simulation Parameters")
        
        # Create a clean dashboard layout with 3 columns
        col1, col2, col3 = st.columns(3)
        
        # Get current configuration and environment settings
        config = st.session_state.simulation.config
        env = st.session_state.simulation.environment
        
        # Column 1: Resource & Environment Parameters
        with col1:
            st.markdown("**Resource Parameters**")
            st.info(f"Resource Level: {env.resource_level:.1f} / {env.max_resource_level:.1f}")
            st.progress(min(1.0, env.resource_level / env.max_resource_level))
            st.markdown(f"Regeneration Rate: **{env.regeneration_rate:.1f}** per step")
            
            # Show environmental variability settings
            st.markdown("**Environmental Variability**")
            if env.resource_cycle_enabled:
                cycle_status = f"✓ Cycles: {env.resource_cycle_period} steps (±{int(env.resource_cycle_amplitude*100)}%)"
                st.success(cycle_status)
            else:
                st.info("❌ Resource Cycles: Disabled")
                
            if env.resource_pulse_enabled:
                pulse_status = f"✓ Pulses: +{env.resource_pulse_amount:.1f} every {env.resource_pulse_period} steps"
                st.success(pulse_status)
            else:
                st.info("❌ Resource Pulses: Disabled")
            
            # Show steps and current progress
            st.markdown("**Simulation Progress**")
            current_step = st.session_state.simulation.step_count
            max_steps = config.get('max_steps', 1000)
            st.info(f"Step: {current_step} / {max_steps}")
            st.progress(min(1.0, current_step / max_steps))
        
        # Column 2: Population Parameters
        with col2:
            st.markdown("**Population Parameters**")
            pop_size = len(st.session_state.simulation.protocells)
            max_pop = config.get('max_population', 100)
            st.info(f"Population Size: {pop_size} / {max_pop}")
            st.progress(min(1.0, pop_size / max_pop))
            st.markdown(f"Min Population: **{config.get('min_population', 10)}**")
            
            # Show mutation settings
            st.markdown("**Genetic Parameters**")
            current_mutation_rate = st.session_state.simulation.current_mutation_rate
            base_mutation_rate = config.get('mutation_rate', 0.05)
            
            # Highlight if adaptive mutation is active
            if current_mutation_rate > base_mutation_rate:
                st.warning(f"Mutation Rate: **{current_mutation_rate:.3f}** (Adaptive Boost Active)")
            else:
                st.info(f"Mutation Rate: **{base_mutation_rate:.3f}**")
        
        # Column 3: Energy & Pattern Parameters 
        with col3:
            # Calculate average energy metrics from protocells
            protocells = st.session_state.simulation.protocells
            if protocells:
                avg_energy = sum(p.energy for p in protocells) / len(protocells)
                max_energy = protocells[0].max_energy if protocells else 100
                st.markdown("**Energy Parameters**")
                st.info(f"Average Energy: {avg_energy:.1f} / {max_energy:.1f}")
                st.progress(min(1.0, avg_energy / max_energy))
                
                # Show pattern-related metrics
                pattern_counts = {}
                for p in protocells:
                    pattern_counts[p.pattern_type] = pattern_counts.get(p.pattern_type, 0) + 1
                
                st.markdown("**Pattern Distribution**")
                # Calculate percentages for each pattern type
                for pattern, count in pattern_counts.items():
                    percentage = (count / len(protocells)) * 100
                    st.markdown(f"**{pattern.title()}**: {count} ({percentage:.1f}%)")
            else:
                st.info("No protocells currently available")
    
    # Real-Time Monitoring - NEW FEATURE
    tabs = st.tabs(["Simulation History", "Population Metrics", "Real-Time Monitor"])
    
    with tabs[0]:
        # Show simulation history plots
        st.subheader("Simulation History")
        history = st.session_state.simulation.history
        if history and len(history['population_size']) > 1:
            fig, _ = plot_simulation_history(history)
            st.pyplot(fig)
        else:
            st.info("Run the simulation to see history plots")
    
    with tabs[1]:
        # Show protocell metrics
        st.subheader("Protocell Population")
        protocells = st.session_state.simulation.get_protocells()
        if protocells:
            fig, _ = plot_protocell_metrics(protocells)
            st.pyplot(fig)
        else:
            st.info("No protocells currently in the simulation")
            
    with tabs[2]:
        # Real-time monitor showing key metrics over the last 50 steps
        st.subheader("Real-Time Monitoring")
        
        if history and len(history['population_size']) > 1:
            # Create two columns for the monitoring display
            monitor_col1, monitor_col2 = st.columns(2)
            
            with monitor_col1:
                # Population and resource monitoring
                # Take the last 50 steps (or all if less than 50)
                window_size = min(50, len(history['population_size']))
                steps = list(range(max(0, len(history['population_size']) - window_size), len(history['population_size'])))
                
                # Plot real-time population trend
                pop_fig, ax = plt.subplots(figsize=(8, 3))
                ax.plot(steps, history['population_size'][-window_size:], 'b-', label='Population')
                ax.set_xlabel('Simulation Step')
                ax.set_ylabel('Population', color='b')
                ax.tick_params(axis='y', labelcolor='b')
                
                # Add resource level on secondary y-axis
                ax2 = ax.twinx()
                ax2.plot(steps, history['resource_level'][-window_size:], 'r-', label='Resources')
                ax2.set_ylabel('Resource Level', color='r')
                ax2.tick_params(axis='y', labelcolor='r')
                
                ax.set_title('Real-Time Population & Resources')
                st.pyplot(pop_fig)
            
            with monitor_col2:
                # Energy and diversity monitoring
                energy_fig, ax = plt.subplots(figsize=(8, 3))
                ax.plot(steps, history['avg_energy'][-window_size:], 'g-', label='Avg Energy')
                ax.set_xlabel('Simulation Step')
                ax.set_ylabel('Average Energy', color='g')
                ax.tick_params(axis='y', labelcolor='g')
                
                # Add genetic diversity on secondary y-axis
                ax2 = ax.twinx()
                ax2.plot(steps, history['genetic_diversity'][-window_size:], 'orange', label='Genetic Diversity')
                ax2.set_ylabel('Genetic Diversity', color='orange')
                ax2.tick_params(axis='y', labelcolor='orange')
                
                ax.set_title('Real-Time Energy & Genetic Diversity')
                st.pyplot(energy_fig)
                
            # Pattern distribution monitoring
            if 'pattern_types' in history and history['pattern_types']:
                st.subheader("Pattern Distribution Trend")
                
                # Get the pattern counts for the recent window
                recent_patterns = history['pattern_types'][-window_size:]
                
                # Get all unique pattern types
                all_patterns = set()
                for patterns in recent_patterns:
                    all_patterns.update(patterns.keys())
                
                # Create arrays for each pattern type
                pattern_data = {pattern: [] for pattern in all_patterns}
                
                # Fill in the data
                for step_patterns in recent_patterns:
                    for pattern in all_patterns:
                        pattern_data[pattern].append(step_patterns.get(pattern, 0))
                
                # Plot pattern distribution
                pattern_fig, ax = plt.subplots(figsize=(10, 4))
                
                # Use a different color for each pattern type
                colors = ['b', 'g', 'r', 'c', 'm', 'y', 'k', 'orange', 'purple', 'brown']
                
                for i, (pattern, counts) in enumerate(pattern_data.items()):
                    ax.plot(steps, counts, color=colors[i % len(colors)], 
                           label=pattern.title(), linewidth=2)
                
                ax.set_xlabel('Simulation Step')
                ax.set_ylabel('Count')
                ax.legend(loc='upper left')
                ax.set_title('Pattern Type Distribution Over Time')
                
                st.pyplot(pattern_fig)
        else:
            st.info("Run the simulation to see real-time monitoring data")
    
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
            
            # Export functions are defined at the top of the file

        # New Simulation History Log feature
        with st.expander("Simulation History Log", expanded=True):
            st.markdown("**Track and compare your simulation runs:**")
            
            # Create columns for the history log table
            log_cols = st.columns([2, 1, 1, 1, 1, 1, 1])
            log_cols[0].markdown("**Timestamp**")
            log_cols[1].markdown("**Duration**")
            log_cols[2].markdown("**Steps**")
            log_cols[3].markdown("**Final Pop.**")
            log_cols[4].markdown("**Regeneration**")
            log_cols[5].markdown("**Mutation**")
            log_cols[6].markdown("**Diversity**")
            
            # Get list of all history files
            all_history_files = glob.glob('data/simulation_history_*.csv')
            
            # Initialize list to store run metadata
            run_metadata = []
            
            # Process each file to extract metadata
            for history_file in all_history_files:
                try:
                    # Extract timestamp from filename
                    filename = os.path.basename(history_file)
                    timestamp_str = filename.replace('simulation_history_', '').replace('.csv', '')
                    
                    # Try to parse the timestamp
                    if '_' in timestamp_str:
                        parts = timestamp_str.split('_')
                        if len(parts) >= 2:
                            date_part = parts[0]
                            time_part = parts[1]
                            
                            # Format date as YYYY-MM-DD HH:MM:SS
                            formatted_date = f"{date_part[:4]}-{date_part[4:6]}-{date_part[6:8]} {time_part[:2]}:{time_part[2:4]}:{time_part[4:6]}"
                        else:
                            formatted_date = timestamp_str
                    else:
                        formatted_date = timestamp_str
                    
                    # Load data from CSV
                    try:
                        df = pd.read_csv(history_file)
                        if not df.empty:
                            # Extract final metrics
                            final_step = df['step'].max() if 'step' in df.columns else 0
                            final_pop = df['population_size'].iloc[-1] if 'population_size' in df.columns else 0
                            
                            # Extract resource regeneration rate if available
                            # (This might not be directly stored in the history file)
                            regen_rate = "N/A"
                            
                            # Extract mutation rate if available
                            mutation_rate = "N/A"
                            if 'current_mutation_rate' in df.columns:
                                mutation_rate = f"{df['current_mutation_rate'].iloc[-1]:.3f}"
                            
                            # Extract genetic diversity
                            genetic_diversity = "N/A"
                            if 'genetic_diversity' in df.columns:
                                genetic_diversity = f"{df['genetic_diversity'].iloc[-1]:.3f}"
                            
                            # Calculate duration based on steps
                            duration = f"{final_step} steps"
                            
                            # Add to metadata list
                            run_metadata.append({
                                'timestamp': formatted_date,
                                'duration': duration,
                                'steps': final_step,
                                'population': int(final_pop),
                                'regeneration': regen_rate,
                                'mutation': mutation_rate,
                                'diversity': genetic_diversity,
                                'filename': history_file
                            })
                    except Exception as e:
                        # If failed to load, just skip this file
                        pass
                except Exception as e:
                    # If parsing failed, use the raw filename
                    pass
                
            # Sort by timestamp (newest first)
            run_metadata.sort(key=lambda x: x['timestamp'], reverse=True)
            
            # Display the runs in the table
            for run in run_metadata[:10]:  # Show the most recent 10 runs
                run_cols = st.columns([2, 1, 1, 1, 1, 1, 1])
                run_cols[0].write(run['timestamp'])
                run_cols[1].write(run['duration'])
                run_cols[2].write(str(run['steps']))
                run_cols[3].write(str(run['population']))
                run_cols[4].write(run['regeneration'])
                run_cols[5].write(run['mutation'])
                run_cols[6].write(run['diversity'])
            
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
            st.subheader("Data Visualization Suite")
            st.write("Analyze simulation results with advanced visualizations")
            
            # Data Visualization Suite - NEW FEATURE
            viz_tabs = st.tabs(["Population Dynamics", "Energy Trends", "Pattern Heatmap", "Genetic Analysis", "Custom Plots"])
            
            # Get current simulation data
            history = st.session_state.simulation.history
            protocells = st.session_state.simulation.protocells
            
            with viz_tabs[0]:  # Population Dynamics
                st.markdown("### Population Dynamics Over Time")
                
                if history and len(history['population_size']) > 5:
                    # Create enhanced population visualization
                    pop_fig, ax = plt.subplots(figsize=(10, 5))
                    
                    # Plot main population line
                    ax.plot(history['population_size'], 'b-', linewidth=2, label='Population Size')
                    ax.set_xlabel('Simulation Step')
                    ax.set_ylabel('Population Size', color='b')
                    ax.tick_params(axis='y', labelcolor='b')
                    
                    # Add resource level on secondary y-axis
                    ax2 = ax.twinx()
                    ax2.plot(history['resource_level'], 'r-', linewidth=2, label='Resource Level')
                    ax2.set_ylabel('Resource Level', color='r')
                    ax2.tick_params(axis='y', labelcolor='r')
                    
                    # Add events markers if population has significant changes
                    population = np.array(history['population_size'])
                    # Find peaks and valleys in population
                    peaks = []
                    valleys = []
                    
                    for i in range(2, len(population)-2):
                        # Simple peak detection
                        if (population[i-2] < population[i-1] < population[i] > population[i+1] > population[i+2]):
                            peaks.append(i)
                        # Simple valley detection
                        if (population[i-2] > population[i-1] > population[i] < population[i+1] < population[i+2]):
                            valleys.append(i)
                    
                    # Mark significant peaks
                    for peak in peaks:
                        if population[peak] > np.mean(population) + np.std(population):
                            ax.plot(peak, population[peak], 'g^', markersize=10, 
                                   label='_nolegend_')
                    
                    # Mark significant valleys
                    for valley in valleys:
                        if population[valley] < np.mean(population) - np.std(population):
                            ax.plot(valley, population[valley], 'rv', markersize=10, 
                                   label='_nolegend_')
                    
                    # Create custom legend
                    from matplotlib.lines import Line2D
                    custom_lines = [
                        Line2D([0], [0], color='b', lw=2),
                        Line2D([0], [0], color='r', lw=2),
                        Line2D([0], [0], marker='^', color='g', markersize=8, linestyle='None'),
                        Line2D([0], [0], marker='v', color='r', markersize=8, linestyle='None')
                    ]
                    ax.legend(custom_lines, ['Population', 'Resources', 'Population Peak', 'Population Crash'], 
                             loc='upper left', framealpha=0.7)
                    
                    ax.set_title('Population Dynamics with Resource Relationship')
                    ax.grid(linestyle='--', alpha=0.7)
                    
                    st.pyplot(pop_fig)
                    
                    # Add export buttons for the population dynamics visualization
                    col_export1, col_export2, col_export3 = st.columns(3)
                    with col_export1:
                        st.markdown(get_image_download_link(
                            pop_fig, 
                            f"population_dynamics_{time.strftime('%Y%m%d_%H%M%S')}.png", 
                            "📥 Download as PNG"
                        ), unsafe_allow_html=True)
                    with col_export2:
                        st.markdown(get_image_download_link(
                            pop_fig, 
                            f"population_dynamics_{time.strftime('%Y%m%d_%H%M%S')}.pdf", 
                            "📄 Download as PDF"
                        ), unsafe_allow_html=True)
                    with col_export3:
                        st.markdown(get_image_download_link(
                            pop_fig, 
                            f"population_dynamics_{time.strftime('%Y%m%d_%H%M%S')}.svg", 
                            "🖋️ Download as SVG"
                        ), unsafe_allow_html=True)
                    
                    # Add a population stability analysis
                    st.markdown("### Population Stability Analysis")
                    
                    # Calculate stability metrics
                    if len(population) > 10:
                        mean_pop = np.mean(population)
                        std_pop = np.std(population)
                        cv = (std_pop / mean_pop) * 100 if mean_pop > 0 else 0
                        
                        # Last 25% of simulation for stability assessment
                        last_quarter = population[int(len(population)*0.75):]
                        mean_recent = np.mean(last_quarter)
                        std_recent = np.std(last_quarter)
                        cv_recent = (std_recent / mean_recent) * 100 if mean_recent > 0 else 0
                        
                        # Create metrics display
                        col1, col2, col3 = st.columns(3)
                        
                        with col1:
                            st.metric("Average Population", f"{mean_pop:.1f}", 
                                    f"{((mean_recent-mean_pop)/mean_pop)*100:.1f}% in last quarter" if mean_pop > 0 else "")
                        
                        with col2:
                            st.metric("Population Stability", 
                                    f"{100-min(cv, 100):.1f}%", 
                                    f"{(cv-cv_recent):.1f}% change in last quarter")
                            
                        with col3:
                            # Classify the population pattern
                            stability_class = "Highly Stable"
                            if cv > 50:
                                stability_class = "Highly Volatile"
                            elif cv > 30:
                                stability_class = "Moderately Volatile"
                            elif cv > 15:
                                stability_class = "Somewhat Stable"
                                
                            st.metric("Population Pattern", stability_class)
                            
                        # Add explanation
                        st.info("""
                        **Population Stability** measures how consistent the population size remains over time.
                        - **Stability %** higher means less variation (100% = perfect stability)
                        - **Change %** positive means increasing stability (less variation) over time
                        """)
                else:
                    st.info("Run the simulation for at least 5 steps to see population dynamics")
                
            with viz_tabs[1]:  # Energy Trends
                st.markdown("### Energy Trends Analysis")
                
                if history and len(history['avg_energy']) > 5:
                    # Create enhanced energy visualization
                    energy_fig, ax = plt.subplots(figsize=(10, 5))
                    
                    # Plot main energy trend with confidence interval
                    if 'avg_energy' in history:
                        avg_energy = np.array(history['avg_energy'])
                        steps = np.arange(len(avg_energy))
                        
                        # Smooth the data for trend line
                        window_size = min(15, len(avg_energy)//5) if len(avg_energy) > 15 else 3
                        if window_size % 2 == 0:
                            window_size += 1  # Ensure odd window size
                            
                        from scipy.signal import savgol_filter
                        try:
                            # Apply Savitzky-Golay filter for smoothing if enough data points
                            if len(avg_energy) > window_size:
                                smoothed_energy = savgol_filter(avg_energy, window_size, 3)
                            else:
                                smoothed_energy = avg_energy
                                
                            # Plot original data as scatter with low alpha
                            ax.scatter(steps, avg_energy, alpha=0.3, color='blue', s=10)
                            
                            # Plot smoothed trend line
                            ax.plot(steps, smoothed_energy, 'b-', linewidth=2.5, label='Average Energy')
                            
                            # Calculate approximate confidence interval
                            rolling_std = np.zeros_like(avg_energy)
                            for i in range(len(avg_energy)):
                                start_idx = max(0, i - window_size//2)
                                end_idx = min(len(avg_energy), i + window_size//2 + 1)
                                rolling_std[i] = np.std(avg_energy[start_idx:end_idx])
                                
                            # Plot confidence interval
                            ax.fill_between(steps, 
                                          smoothed_energy - rolling_std, 
                                          smoothed_energy + rolling_std, 
                                          color='blue', alpha=0.2, label='Energy Variation')
                                          
                            # Calculate trend direction based on last 25% of data
                            quarter_point = int(len(smoothed_energy) * 0.75)
                            if len(smoothed_energy) > 4:
                                recent_trend = np.polyfit(steps[quarter_point:], smoothed_energy[quarter_point:], 1)[0]
                                
                                # Add trend direction annotation
                                if recent_trend > 0.05:
                                    trend_label = "Increasing Energy Trend ↑"
                                    trend_color = 'green'
                                elif recent_trend < -0.05:
                                    trend_label = "Decreasing Energy Trend ↓"
                                    trend_color = 'red'
                                else:
                                    trend_label = "Stable Energy Trend ↔"
                                    trend_color = 'blue'
                                    
                                ax.text(0.02, 0.05, trend_label, transform=ax.transAxes, 
                                       fontsize=12, color=trend_color, weight='bold')
                        except:
                            # Fallback if smoothing fails
                            ax.plot(steps, avg_energy, 'b-', linewidth=2, label='Average Energy')
                    
                    # Add genetic diversity on secondary y-axis if available
                    if 'genetic_diversity' in history:
                        ax2 = ax.twinx()
                        ax2.plot(history['genetic_diversity'], 'g-', linewidth=2, label='Genetic Diversity')
                        ax2.set_ylabel('Genetic Diversity', color='g')
                        ax2.tick_params(axis='y', labelcolor='g')
                    
                    # Add legend, labels, and grid
                    lines1, labels1 = ax.get_legend_handles_labels()
                    if 'genetic_diversity' in history:
                        lines2, labels2 = ax2.get_legend_handles_labels()
                        ax.legend(lines1 + lines2, labels1 + labels2, loc='upper left', framealpha=0.7)
                    else:
                        ax.legend(loc='upper left', framealpha=0.7)
                        
                    ax.set_xlabel('Simulation Step')
                    ax.set_ylabel('Average Energy', color='b')
                    ax.grid(linestyle='--', alpha=0.6)
                    ax.set_title('Energy Trend Analysis with Confidence Interval')
                    
                    st.pyplot(energy_fig)
                    
                    # Add export buttons for the energy trends visualization
                    col_export1, col_export2, col_export3 = st.columns(3)
                    with col_export1:
                        st.markdown(get_image_download_link(
                            energy_fig, 
                            f"energy_trends_{time.strftime('%Y%m%d_%H%M%S')}.png", 
                            "📥 Download as PNG"
                        ), unsafe_allow_html=True)
                    with col_export2:
                        st.markdown(get_image_download_link(
                            energy_fig, 
                            f"energy_trends_{time.strftime('%Y%m%d_%H%M%S')}.pdf", 
                            "📄 Download as PDF"
                        ), unsafe_allow_html=True)
                    with col_export3:
                        st.markdown(get_image_download_link(
                            energy_fig, 
                            f"energy_trends_{time.strftime('%Y%m%d_%H%M%S')}.svg", 
                            "🖋️ Download as SVG"
                        ), unsafe_allow_html=True)
                    
                    # Energy dynamics interpretation
                    st.markdown("### Energy Dynamics Interpretation")
                    
                    # Calculate energy metrics for interpretation
                    if len(avg_energy) > 10:
                        # Calculate energy stability/volatility
                        energy_cv = (np.std(avg_energy) / np.mean(avg_energy)) * 100 if np.mean(avg_energy) > 0 else 0
                        
                        # Determine energy sufficiency level
                        mean_energy_pct = np.mean(avg_energy) / 100  # Assuming max_energy is 100
                        
                        # Create interpretation text based on metrics
                        if mean_energy_pct > 0.7:
                            energy_status = "Abundant Energy"
                            energy_desc = "Protocells have excess energy, leading to rapid growth and division."
                        elif mean_energy_pct > 0.4:
                            energy_status = "Sufficient Energy"
                            energy_desc = "Good energy balance allowing for stable population growth."
                        elif mean_energy_pct > 0.2:
                            energy_status = "Limited Energy"
                            energy_desc = "Protocells are surviving but may be struggling to maintain growth."
                        else:
                            energy_status = "Critical Energy Shortage"
                            energy_desc = "Protocells are in survival mode with limited growth and division."
                        
                        # Create metrics display
                        col1, col2 = st.columns(2)
                        
                        with col1:
                            st.metric("Energy Status", energy_status)
                            st.write(energy_desc)
                            
                        with col2:
                            # Classify the energy stability
                            if energy_cv < 10:
                                stability_class = "Highly Stable"
                                stability_desc = "Energy levels remain consistent over time."
                            elif energy_cv < 25:
                                stability_class = "Moderately Stable"
                                stability_desc = "Some fluctuation in energy levels, but generally consistent."
                            elif energy_cv < 50:
                                stability_class = "Variable"
                                stability_desc = "Significant energy fluctuations indicate a dynamic environment."
                            else:
                                stability_class = "Highly Variable"
                                stability_desc = "Extreme energy fluctuations suggest boom-bust cycles."
                                
                            st.metric("Energy Stability", stability_class)
                            st.write(stability_desc)
                else:
                    st.info("Run the simulation for at least 5 steps to see energy trends")
                    
            with viz_tabs[2]:  # Pattern Heatmap
                st.markdown("### Pattern Distribution Heatmap")
                
                if history and 'pattern_types' in history and len(history['pattern_types']) > 5:
                    # Get pattern data from history
                    pattern_history = history['pattern_types']
                    
                    # Extract unique pattern types
                    all_patterns = set()
                    for patterns in pattern_history:
                        all_patterns.update(patterns.keys())
                    
                    if all_patterns:
                        # Sort patterns for consistent display
                        all_patterns = sorted(list(all_patterns))
                        
                        # Create a matrix for the heatmap data
                        # First dimension: time steps (rows)
                        # Second dimension: pattern types (columns)
                        steps = len(pattern_history)
                        heatmap_data = np.zeros((steps, len(all_patterns)))
                        
                        for t in range(steps):
                            current_patterns = pattern_history[t]
                            for i, pattern in enumerate(all_patterns):
                                heatmap_data[t, i] = current_patterns.get(pattern, 0)
                        
                        # Create a heatmap plot
                        fig, ax = plt.subplots(figsize=(12, 8))
                        
                        # Determine appropriate step size for y-axis tick labels based on data size
                        y_step = max(1, steps // 20)  # Show at most 20 tick labels on y-axis
                        
                        # Create the heatmap
                        im = ax.imshow(heatmap_data, aspect='auto', cmap='viridis')
                        
                        # Set axis labels
                        ax.set_yticks(np.arange(0, steps, y_step))
                        ax.set_yticklabels([str(i) for i in range(0, steps, y_step)])
                        ax.set_ylabel('Simulation Step')
                        
                        ax.set_xticks(np.arange(len(all_patterns)))
                        ax.set_xticklabels([p.title() for p in all_patterns], rotation=45, ha='right')
                        
                        # Add colorbar
                        cbar = fig.colorbar(im, ax=ax)
                        cbar.set_label('Count')
                        
                        # Add title
                        ax.set_title('Pattern Type Distribution Over Time')
                        
                        # Adjust layout
                        plt.tight_layout()
                        
                        # Display the heatmap
                        st.pyplot(fig)
                        
                        # Pattern dominance analysis
                        st.markdown("### Pattern Dominance Analysis")
                        
                        # Calculate which patterns are dominant at different phases
                        early_phase = heatmap_data[:steps//3].sum(axis=0)
                        mid_phase = heatmap_data[steps//3:2*steps//3].sum(axis=0)
                        late_phase = heatmap_data[2*steps//3:].sum(axis=0)
                        
                        # Create a bar chart for pattern dominance
                        dom_fig, ax = plt.subplots(figsize=(10, 5))
                        
                        bar_width = 0.25
                        x = np.arange(len(all_patterns))
                        
                        ax.bar(x - bar_width, early_phase, bar_width, label='Early Phase', color='skyblue')
                        ax.bar(x, mid_phase, bar_width, label='Mid Phase', color='orange')
                        ax.bar(x + bar_width, late_phase, bar_width, label='Late Phase', color='green')
                        
                        ax.set_xticks(x)
                        ax.set_xticklabels([p.title() for p in all_patterns], rotation=45, ha='right')
                        ax.set_ylabel('Total Count')
                        ax.set_title('Pattern Dominance by Simulation Phase')
                        ax.legend()
                        
                        plt.tight_layout()
                        st.pyplot(dom_fig)
                        
                        # Pattern transition analysis
                        st.markdown("### Pattern Transition Analysis")
                        
                        # Identify dominant pattern at each phase
                        early_dominant = all_patterns[np.argmax(early_phase)] if np.max(early_phase) > 0 else "None"
                        mid_dominant = all_patterns[np.argmax(mid_phase)] if np.max(mid_phase) > 0 else "None"
                        late_dominant = all_patterns[np.argmax(late_phase)] if np.max(late_phase) > 0 else "None"
                        
                        # Create a columns layout for dominance analysis
                        col1, col2, col3 = st.columns(3)
                        
                        with col1:
                            st.markdown(f"**Early Phase (Steps 1-{steps//3})**")
                            st.markdown(f"Dominant Pattern: **{early_dominant.title()}**")
                            early_pct = np.max(early_phase) / early_phase.sum() * 100 if early_phase.sum() > 0 else 0
                            st.markdown(f"Dominance: **{early_pct:.1f}%**")
                            
                        with col2:
                            st.markdown(f"**Mid Phase (Steps {steps//3+1}-{2*steps//3})**")
                            st.markdown(f"Dominant Pattern: **{mid_dominant.title()}**")
                            mid_pct = np.max(mid_phase) / mid_phase.sum() * 100 if mid_phase.sum() > 0 else 0
                            st.markdown(f"Dominance: **{mid_pct:.1f}%**")
                            
                        with col3:
                            st.markdown(f"**Late Phase (Steps {2*steps//3+1}-{steps})**")
                            st.markdown(f"Dominant Pattern: **{late_dominant.title()}**")
                            late_pct = np.max(late_phase) / late_phase.sum() * 100 if late_phase.sum() > 0 else 0
                            st.markdown(f"Dominance: **{late_pct:.1f}%**")
                            
                        # Pattern diversity analysis
                        pattern_entropy = history['pattern_entropy']
                        if len(pattern_entropy) > 0:
                            # Calculate pattern diversity trends
                            early_diversity = np.mean(pattern_entropy[:steps//3]) if steps//3 > 0 else 0
                            mid_diversity = np.mean(pattern_entropy[steps//3:2*steps//3]) if steps//3 > 0 else 0
                            late_diversity = np.mean(pattern_entropy[2*steps//3:]) if steps//3 > 0 else 0
                            
                            # Interpret diversity trend
                            if late_diversity > early_diversity * 1.1:
                                diversity_trend = "Increasing pattern diversity over time"
                                trend_color = "green"
                            elif late_diversity < early_diversity * 0.9:
                                diversity_trend = "Decreasing pattern diversity over time"
                                trend_color = "red"
                            else:
                                diversity_trend = "Stable pattern diversity throughout simulation"
                                trend_color = "blue"
                                
                            st.markdown(f"**Diversity Trend:** <span style='color:{trend_color}'>{diversity_trend}</span>", unsafe_allow_html=True)
                    else:
                        st.info("No pattern type data available in the simulation history")
                else:
                    st.info("Run the simulation for at least 5 steps to see pattern distribution")
                    
            with viz_tabs[3]:  # Genetic Analysis
                st.markdown("### Genetic Diversity Analysis")
                
                if history and 'genetic_diversity' in history and len(history['genetic_diversity']) > 5:
                    # Plot genetic diversity over time
                    gen_fig, ax = plt.subplots(figsize=(10, 6))
                    
                    genetic_diversity = np.array(history['genetic_diversity'])
                    steps = np.arange(len(genetic_diversity))
                    
                    # Plot main diversity line
                    ax.plot(steps, genetic_diversity, 'purple', linewidth=2.5, label='Genetic Diversity')
                    
                    # Add mutation rate if available
                    if 'current_mutation_rate' in history:
                        mutation_rate = np.array(history['current_mutation_rate'])
                        # Scale mutation rate to fit on the same plot
                        scaled_mutation = mutation_rate * (max(genetic_diversity) / max(mutation_rate)) if max(mutation_rate) > 0 else mutation_rate
                        
                        ax2 = ax.twinx()
                        ax2.plot(steps, mutation_rate, 'orange', linewidth=2, label='Mutation Rate')
                        ax2.set_ylabel('Mutation Rate', color='orange')
                        ax2.tick_params(axis='y', labelcolor='orange')
                        
                        # Add annotation for mutation rate scale
                        ax2.text(0.02, 0.05, f"Mutation Range: {min(mutation_rate):.3f}-{max(mutation_rate):.3f}", 
                               transform=ax2.transAxes, fontsize=10, color='orange')
                    
                    # Add title and labels
                    ax.set_title('Genetic Diversity Over Time')
                    ax.set_xlabel('Simulation Step')
                    ax.set_ylabel('Genetic Diversity', color='purple')
                    ax.tick_params(axis='y', labelcolor='purple')
                    ax.grid(linestyle='--', alpha=0.6)
                    
                    # Custom legend
                    lines1, labels1 = ax.get_legend_handles_labels()
                    if 'current_mutation_rate' in history:
                        lines2, labels2 = ax2.get_legend_handles_labels()
                        ax.legend(lines1 + lines2, labels1 + labels2, loc='upper left', framealpha=0.7)
                    else:
                        ax.legend(loc='upper left', framealpha=0.7)
                    
                    st.pyplot(gen_fig)
                    
                    # Genetic diversity interpretation
                    st.markdown("### Genetic Diversity Interpretation")
                    
                    # Calculate metrics for interpretation
                    if len(genetic_diversity) > 10:
                        mean_diversity = np.mean(genetic_diversity)
                        
                        # Calculate trend
                        last_quarter = genetic_diversity[int(len(genetic_diversity)*0.75):]
                        mean_recent = np.mean(last_quarter)
                        
                        # Determine diversity level
                        if mean_diversity > 0.6:
                            diversity_level = "High Genetic Diversity"
                            diversity_desc = "Excellent variation in the population, indicating healthy evolution."
                        elif mean_diversity > 0.4:
                            diversity_level = "Moderate Genetic Diversity"
                            diversity_desc = "Good variation in the population, supporting evolutionary adaptation."
                        elif mean_diversity > 0.2:
                            diversity_level = "Low Genetic Diversity"
                            diversity_desc = "Limited variation may be constraining evolutionary potential."
                        else:
                            diversity_level = "Very Low Genetic Diversity"
                            diversity_desc = "Poor variation suggests genetic bottleneck or strong selection pressure."
                        
                        # Determine trend direction
                        if mean_recent > mean_diversity * 1.1:
                            trend_direction = "Increasing"
                            trend_desc = "Diversity is improving over time, suggesting successful adaptation."
                            trend_color = "green"
                        elif mean_recent < mean_diversity * 0.9:
                            trend_direction = "Decreasing"
                            trend_desc = "Diversity is declining, which may indicate selection pressure or genetic drift."
                            trend_color = "red"
                        else:
                            trend_direction = "Stable"
                            trend_desc = "Diversity is maintaining a consistent level throughout the simulation."
                            trend_color = "blue"
                        
                        # Display metrics
                        col1, col2 = st.columns(2)
                        
                        with col1:
                            st.metric("Genetic Diversity Level", diversity_level, 
                                    f"{((mean_recent-mean_diversity)/mean_diversity)*100:.1f}% change in last quarter" if mean_diversity > 0 else "")
                            st.write(diversity_desc)
                            
                        with col2:
                            st.markdown(f"**Trend Direction:** <span style='color:{trend_color}'>{trend_direction}</span>", unsafe_allow_html=True)
                            st.write(trend_desc)
                            
                            # Add adaptive mutation info if available
                            if 'adaptive_measures_active' in history:
                                adaptive_count = sum(history['adaptive_measures_active'])
                                adaptive_pct = (adaptive_count / len(history['adaptive_measures_active'])) * 100
                                
                                if adaptive_pct > 0:
                                    st.metric("Adaptive Mutation Active", 
                                            f"{adaptive_pct:.1f}% of time", 
                                            f"{adaptive_count} steps")
                                    st.write("Simulation activated higher mutation rates to maintain genetic diversity.")
                else:
                    st.info("Run the simulation for at least 5 steps to see genetic diversity analysis")
                
            with viz_tabs[4]:  # Custom Plots
                st.markdown("### Custom Data Visualization")
                st.write("Create custom plots to explore relationships between different metrics")
                
                if history and len(history['population_size']) > 5:
                    # Get available metrics for selection
                    available_metrics = []
                    for key, value in history.items():
                        if isinstance(value, list) and len(value) > 0 and not isinstance(value[0], dict):
                            available_metrics.append(key)
                    
                    if available_metrics:
                        # Create selection and plotting options
                        col1, col2 = st.columns(2)
                        
                        with col1:
                            x_metric = st.selectbox("X-Axis Metric:", available_metrics, 
                                                 index=available_metrics.index('step') if 'step' in available_metrics else 0,
                                                 key="x_metric")
                        
                        with col2:
                            y_metric = st.selectbox("Y-Axis Metric:", available_metrics,
                                                 index=available_metrics.index('population_size') if 'population_size' in available_metrics else 0,
                                                 key="y_metric")
                        
                        # Additional plotting options
                        col1, col2, col3 = st.columns(3)
                        
                        with col1:
                            plot_type = st.selectbox("Plot Type:", ["Line", "Scatter", "Both"], index=2)
                        
                        with col2:
                            use_log_scale = st.checkbox("Logarithmic Scale", False)
                            
                        with col3:
                            add_trendline = st.checkbox("Add Trendline", True)
                        
                        # Get the data for the selected metrics
                        x_data = np.array(history[x_metric]) if x_metric in history else np.arange(len(history['population_size']))
                        y_data = np.array(history[y_metric]) if y_metric in history else np.zeros(len(x_data))
                        
                        # Create the custom plot
                        custom_fig, ax = plt.subplots(figsize=(10, 6))
                        
                        # Plot the data according to selected options
                        if plot_type in ["Line", "Both"]:
                            ax.plot(x_data, y_data, 'b-', linewidth=2, label=y_metric.replace('_', ' ').title())
                            
                        if plot_type in ["Scatter", "Both"]:
                            ax.scatter(x_data, y_data, color='blue', alpha=0.5, s=30, label='_nolegend_')
                        
                        # Add trendline if selected
                        if add_trendline and len(x_data) > 1:
                            try:
                                # Calculate and plot trendline
                                z = np.polyfit(x_data, y_data, 1)
                                p = np.poly1d(z)
                                ax.plot(x_data, p(x_data), "r--", linewidth=1.5, 
                                      label=f'Trend: y={z[0]:.4f}x+{z[1]:.4f}')
                                
                                # Calculate and display correlation coefficient
                                corr_coef = np.corrcoef(x_data, y_data)[0, 1]
                                ax.text(0.05, 0.95, f"Correlation: {corr_coef:.3f}", 
                                      transform=ax.transAxes, fontsize=10)
                            except:
                                # Skip trendline on error
                                pass
                        
                        # Set log scale if selected
                        if use_log_scale:
                            if np.all(y_data > 0):
                                ax.set_yscale('log')
                            else:
                                st.warning("Log scale not applied: Y data contains zero or negative values")
                        
                        # Set labels and title
                        ax.set_xlabel(x_metric.replace('_', ' ').title())
                        ax.set_ylabel(y_metric.replace('_', ' ').title())
                        ax.set_title(f'{y_metric.replace("_", " ").title()} vs {x_metric.replace("_", " ").title()}')
                        ax.grid(linestyle='--', alpha=0.6)
                        ax.legend()
                        
                        st.pyplot(custom_fig)
                        
                        # Simple data statistics
                        st.markdown("### Data Statistics")
                        
                        # Calculate basic statistics
                        stats_data = {
                            "Metric": [x_metric.replace('_', ' ').title(), y_metric.replace('_', ' ').title()],
                            "Mean": [np.mean(x_data), np.mean(y_data)],
                            "Median": [np.median(x_data), np.median(y_data)],
                            "Min": [np.min(x_data), np.min(y_data)],
                            "Max": [np.max(x_data), np.max(y_data)],
                            "Std Dev": [np.std(x_data), np.std(y_data)]
                        }
                        
                        # Convert to DataFrame and display
                        stats_df = pd.DataFrame(stats_data)
                        st.dataframe(stats_df, use_container_width=True)
                    else:
                        st.info("No numeric metrics available for plotting")
                else:
                    st.info("Run the simulation for at least 5 steps to create custom plots")
                    
            # Comparative Analysis section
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
