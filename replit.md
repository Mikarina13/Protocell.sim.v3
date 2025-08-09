# Protocell Evolution Simulation Platform

## Overview

This is an advanced protocell evolution simulation platform that models the evolution of protocells within customizable environments. The simulation visualizes protocell behaviors and population dynamics through mathematical modeling, reaction-diffusion systems, and interactive charts. The platform enables users to explore complex biological system dynamics through sophisticated modeling tools, monitor resource levels, and analyze evolutionary patterns in real-time.

The simulation uses mathematical constants (Pi, √2, Golden Ratio φ) to drive resource cycles, population dynamics, and pattern stability bonuses. Users can interact with the simulation through a Streamlit web interface, generate AI-powered scenarios, and export comprehensive data for analysis.

## User Preferences

Preferred communication style: Simple, everyday language.

## System Architecture

### Core Components

**Frontend Architecture:**
- Streamlit-based web interface (`app.py`) providing real-time monitoring and parameter adjustment
- Interactive visualization components with matplotlib for dynamic charts and graphs
- Real-time parameter controls and simulation management interface

**Backend Architecture:**
- Object-oriented simulation engine with three main classes:
  - `Environment`: Manages spatial and resource dynamics with mathematical constant-based cycles
  - `Protocell`: Represents individual protocells with 48-bit genome encoding and pattern properties
  - `Simulation`: Coordinates the simulation steps and manages population dynamics
- Reaction-diffusion pattern system (`reaction_diffusion.py`) using Gray-Scott model for pattern classification
- AI-powered scenario generator (`ai_scenario_generator.py`) for automatic parameter exploration

**Data Management:**
- PostgreSQL database integration with SQLAlchemy ORM for persistent storage
- Local CSV file export capabilities for data analysis
- Simulation history tracking and metrics collection
- Environment preset system for quick configuration switching

**Mathematical Modeling:**
- Pi-based 31-step resource cycles with sinusoidal variation
- √2 pulse scaling (capped at 5x) for resource variability  
- Golden ratio (φ) influenced pattern stability bonuses
- Dynamic resource allocation with emergency population boosts
- Optimized energy management with reduced maintenance costs

**Pattern Analysis:**
- Gray-Scott reaction-diffusion system for pattern generation
- Pattern classification system (spots, stripes, mazes, unknown)
- Genetic diversity calculations using Hamming distance
- Pattern entropy analysis for evolutionary tracking

### Key Architectural Decisions

**Resource Management:** Implemented sophisticated resource cycles based on mathematical constants rather than simple linear regeneration to create more realistic environmental challenges and opportunities.

**Genetic Encoding:** Uses 48-bit binary genome encoding to represent protocell parameters, enabling precise genetic inheritance and mutation tracking across generations.

**Pattern Integration:** Integrated reaction-diffusion patterns directly into protocell fitness and energy acquisition, creating a direct link between morphology and survival.

**Modular Design:** Separated concerns into distinct modules (environment, protocells, visualization, database) for maintainability and extensibility.

## External Dependencies

**Core Framework:**
- Streamlit for web interface and real-time interaction
- NumPy/Pandas for numerical computation and data processing
- Matplotlib for visualization and chart generation
- SciPy for reaction-diffusion pattern simulation

**Database Integration:**
- PostgreSQL for persistent data storage
- SQLAlchemy ORM for database operations and model management
- Connection pooling and SSL configuration for production deployment

**Mathematical Libraries:**
- NumPy for mathematical constant calculations and array operations
- SciPy's ndimage for convolution operations in reaction-diffusion systems
- Built-in math library for golden ratio and other constant calculations

**File Management:**
- Standard Python libraries (os, glob, zipfile) for file operations
- JSON for configuration and preset storage
- CSV for data export and analysis
- Base64 encoding for image handling in web interface

**Development Environment:**
- Replit platform integration for cloud-based development and deployment
- Environment variable configuration for database connections
- Error handling for graceful degradation when external services are unavailable