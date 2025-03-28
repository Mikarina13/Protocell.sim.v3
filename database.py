import os
import json
import numpy as np
import pandas as pd
from sqlalchemy import create_engine, Column, Integer, Float, String, Text, DateTime, ForeignKey
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker, relationship
from datetime import datetime
import pickle

# Get database connection string from environment variables
DATABASE_URL = os.environ.get('DATABASE_URL')
if DATABASE_URL and DATABASE_URL.startswith("postgres://"):
    DATABASE_URL = DATABASE_URL.replace("postgres://", "postgresql://", 1)

# Create SQLAlchemy engine with connection pool settings
engine = create_engine(
    DATABASE_URL, 
    pool_pre_ping=True,  # Test connections before using them
    pool_recycle=3600,   # Recycle connections after 1 hour
    connect_args={
        'sslmode': 'require',  # Use SSL for connection
        'connect_timeout': 10  # Timeout after 10 seconds
    }
)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()

class SimulationRun(Base):
    """Model for storing simulation run metadata"""
    __tablename__ = "simulation_runs"

    id = Column(Integer, primary_key=True, index=True)
    name = Column(String, default="Unnamed Simulation")
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    config = Column(Text)  # JSON string of configuration
    steps_completed = Column(Integer, default=0)
    is_completed = Column(Integer, default=0)  # 0=false, 1=true

    # Relationships
    history_records = relationship("SimulationHistory", back_populates="simulation", cascade="all, delete-orphan")
    protocells = relationship("ProtocellRecord", back_populates="simulation", cascade="all, delete-orphan")

    def to_dict(self):
        return {
            "id": self.id,
            "name": self.name,
            "created_at": self.created_at.isoformat() if self.created_at else None,
            "updated_at": self.updated_at.isoformat() if self.updated_at else None,
            "config": json.loads(self.config) if self.config else {},
            "steps_completed": self.steps_completed,
            "is_completed": bool(self.is_completed)
        }

class SimulationHistory(Base):
    """Model for storing simulation history metrics"""
    __tablename__ = "simulation_history"

    id = Column(Integer, primary_key=True, index=True)
    simulation_id = Column(Integer, ForeignKey("simulation_runs.id"))
    step = Column(Integer)
    population_size = Column(Integer)
    avg_energy = Column(Float)
    resource_level = Column(Float)
    genetic_diversity = Column(Float)
    pattern_entropy = Column(Float)
    avg_pattern_stability = Column(Float)
    avg_age = Column(Float)
    pattern_types = Column(Text)  # JSON string of pattern type counts

    # Relationships
    simulation = relationship("SimulationRun", back_populates="history_records")

    def to_dict(self):
        return {
            "id": self.id,
            "simulation_id": self.simulation_id,
            "step": self.step,
            "population_size": self.population_size,
            "avg_energy": self.avg_energy,
            "resource_level": self.resource_level,
            "genetic_diversity": self.genetic_diversity,
            "pattern_entropy": self.pattern_entropy,
            "avg_pattern_stability": self.avg_pattern_stability,
            "avg_age": self.avg_age,
            "pattern_types": json.loads(self.pattern_types) if self.pattern_types else {}
        }

class ProtocellRecord(Base):
    """Model for storing protocell data"""
    __tablename__ = "protocells"

    id = Column(Integer, primary_key=True, index=True)
    simulation_id = Column(Integer, ForeignKey("simulation_runs.id"))
    step = Column(Integer)  # At which step this was recorded
    genome = Column(String)
    position_x = Column(Float)
    position_y = Column(Float)
    energy = Column(Float)
    age = Column(Integer)
    radius = Column(Float)
    pattern_type = Column(String)
    pattern_stability = Column(Float)
    f = Column(Float)  # Feed rate parameter
    k = Column(Float)  # Kill rate parameter
    da = Column(Float)  # Diffusion rate of activator
    db = Column(Float)  # Diffusion rate of inhibitor
    growth_rate = Column(Float)
    division_threshold = Column(Float)

    # Relationships
    simulation = relationship("SimulationRun", back_populates="protocells")

    def to_dict(self):
        return {
            "id": self.id,
            "simulation_id": self.simulation_id,
            "step": self.step,
            "genome": self.genome,
            "position_x": self.position_x,
            "position_y": self.position_y,
            "energy": self.energy,
            "age": self.age,
            "radius": self.radius,
            "pattern_type": self.pattern_type,
            "pattern_stability": self.pattern_stability,
            "f": self.f,
            "k": self.k,
            "da": self.da,
            "db": self.db,
            "growth_rate": self.growth_rate,
            "division_threshold": self.division_threshold
        }

def init_db():
    """Create all tables in the database"""
    Base.metadata.create_all(bind=engine)

def get_db():
    """Get database session"""
    db = SessionLocal()
    try:
        return db
    finally:
        db.close()

def save_simulation_run(simulation, name=None):
    """Save a simulation run to the database"""
    db = SessionLocal()
    
    try:
        # Convert config to JSON string
        config_json = json.dumps(simulation.config)
        
        # Create new simulation run record
        simulation_run = SimulationRun(
            name=name or f"Simulation {datetime.utcnow().strftime('%Y-%m-%d %H:%M:%S')}",
            config=config_json,
            steps_completed=simulation.step_count,
            is_completed=0  # Not completed yet
        )
        
        db.add(simulation_run)
        db.commit()
        db.refresh(simulation_run)
        
        return simulation_run.id
    except Exception as e:
        db.rollback()
        print(f"Error saving simulation run: {e}")
        return None
    finally:
        db.close()

def update_simulation_progress(simulation_id, steps_completed, is_completed=False):
    """Update simulation run progress"""
    db = SessionLocal()
    
    try:
        simulation_run = db.query(SimulationRun).filter(SimulationRun.id == simulation_id).first()
        if simulation_run:
            simulation_run.steps_completed = steps_completed
            simulation_run.is_completed = 1 if is_completed else 0
            simulation_run.updated_at = datetime.utcnow()
            db.commit()
            return True
        return False
    except Exception as e:
        db.rollback()
        print(f"Error updating simulation progress: {e}")
        return False
    finally:
        db.close()

def save_simulation_history(simulation_id, step, metrics):
    """Save simulation history metrics for a specific step"""
    db = SessionLocal()
    
    try:
        # Convert pattern_types to JSON string
        pattern_types_json = json.dumps(metrics.get('pattern_types', {}))
        
        # Convert NumPy types to Python native types
        def to_native_type(value):
            if isinstance(value, (np.integer, np.floating)):
                return float(value)
            return value
            
        # Create history record
        history = SimulationHistory(
            simulation_id=simulation_id,
            step=step,
            population_size=int(metrics.get('population_size', 0)),
            avg_energy=to_native_type(metrics.get('avg_energy', 0.0)),
            resource_level=to_native_type(metrics.get('resource_level', 0.0)),
            genetic_diversity=to_native_type(metrics.get('genetic_diversity', 0.0)),
            pattern_entropy=to_native_type(metrics.get('pattern_entropy', 0.0)),
            avg_pattern_stability=to_native_type(metrics.get('avg_pattern_stability', 0.0)),
            avg_age=to_native_type(metrics.get('avg_age', 0.0)),
            pattern_types=pattern_types_json
        )
        
        db.add(history)
        db.commit()
        return True
    except Exception as e:
        db.rollback()
        print(f"Error saving simulation history: {e}")
        return False
    finally:
        db.close()

def save_protocells(simulation_id, step, protocells):
    """Save protocell records for a specific step"""
    db = SessionLocal()
    
    try:
        # Convert NumPy types to Python native types
        def to_native_type(value):
            if isinstance(value, (np.integer, np.floating)):
                return float(value)
            return value
            
        # Create protocell records
        protocell_records = []
        for p in protocells:
            protocell_record = ProtocellRecord(
                simulation_id=simulation_id,
                step=step,
                genome=p.genome,
                position_x=float(p.position[0]),
                position_y=float(p.position[1]),
                energy=float(p.energy),
                age=int(p.age),
                radius=float(p.radius),
                pattern_type=p.pattern_type,
                pattern_stability=float(p.pattern_stability),
                f=float(p.parameters['f']),
                k=float(p.parameters['k']),
                da=float(p.parameters['da']),
                db=float(p.parameters['db']),
                growth_rate=float(p.parameters['growth_rate']),
                division_threshold=float(p.parameters['division_threshold'])
            )
            protocell_records.append(protocell_record)
        
        db.add_all(protocell_records)
        db.commit()
        return True
    except Exception as e:
        db.rollback()
        print(f"Error saving protocells: {e}")
        return False
    finally:
        db.close()

def get_simulation_runs():
    """Get all simulation runs"""
    db = SessionLocal()
    
    try:
        simulation_runs = db.query(SimulationRun).order_by(SimulationRun.created_at.desc()).all()
        return [run.to_dict() for run in simulation_runs]
    except Exception as e:
        print(f"Error getting simulation runs: {e}")
        return []
    finally:
        db.close()

def get_simulation_run(simulation_id):
    """Get a specific simulation run"""
    db = SessionLocal()
    
    try:
        simulation_run = db.query(SimulationRun).filter(SimulationRun.id == simulation_id).first()
        if simulation_run:
            return simulation_run.to_dict()
        return None
    except Exception as e:
        print(f"Error getting simulation run: {e}")
        return None
    finally:
        db.close()

def get_simulation_history(simulation_id):
    """Get history records for a specific simulation"""
    db = SessionLocal()
    
    try:
        history_records = db.query(SimulationHistory).filter(
            SimulationHistory.simulation_id == simulation_id
        ).order_by(SimulationHistory.step).all()
        
        # Convert to dictionary format for use with visualization functions
        history = {
            'population_size': [],
            'avg_energy': [],
            'resource_level': [],
            'genetic_diversity': [],
            'pattern_entropy': [],
            'avg_pattern_stability': [],
            'avg_age': [],
            'pattern_types': []
        }
        
        for record in history_records:
            history['population_size'].append(record.population_size)
            history['avg_energy'].append(record.avg_energy)
            history['resource_level'].append(record.resource_level)
            history['genetic_diversity'].append(record.genetic_diversity)
            history['pattern_entropy'].append(record.pattern_entropy)
            history['avg_pattern_stability'].append(record.avg_pattern_stability)
            history['avg_age'].append(record.avg_age)
            history['pattern_types'].append(json.loads(record.pattern_types) if record.pattern_types else {})
        
        return history
    except Exception as e:
        print(f"Error getting simulation history: {e}")
        return {}
    finally:
        db.close()

def get_protocells(simulation_id, step=None):
    """Get protocells for a specific simulation and step"""
    db = SessionLocal()
    
    try:
        query = db.query(ProtocellRecord).filter(ProtocellRecord.simulation_id == simulation_id)
        
        # Filter by step if provided
        if step is not None:
            query = query.filter(ProtocellRecord.step == step)
        else:
            # Get the latest step for this simulation
            latest_step = db.query(ProtocellRecord.step).filter(
                ProtocellRecord.simulation_id == simulation_id
            ).order_by(ProtocellRecord.step.desc()).first()
            
            if latest_step:
                query = query.filter(ProtocellRecord.step == latest_step[0])
        
        protocell_records = query.all()
        return [record.to_dict() for record in protocell_records]
    except Exception as e:
        print(f"Error getting protocells: {e}")
        return []
    finally:
        db.close()

def delete_simulation(simulation_id):
    """Delete a simulation run and all associated data"""
    db = SessionLocal()
    
    try:
        # Delete the simulation run (cascade will delete history and protocells)
        simulation_run = db.query(SimulationRun).filter(SimulationRun.id == simulation_id).first()
        if simulation_run:
            db.delete(simulation_run)
            db.commit()
            return True
        return False
    except Exception as e:
        db.rollback()
        print(f"Error deleting simulation: {e}")
        return False
    finally:
        db.close()

# Create tables when this module is imported
try:
    init_db()
    print("Database tables created successfully")
except Exception as e:
    print(f"Warning: Database initialization failed: {e}")
    print("The application will function without database features")