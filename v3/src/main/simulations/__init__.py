"""
Simulations module for thesis project.
Implements physics simulations that provide optimization problems.
"""

from .base_simulation import BaseSimulation
from .lbm_d2q9 import LBMSolver
from .fluid_dynamics import FluidDynamicsSimulation
from .wing_optimizer import WingOptimizer
from .static_solver import StaticSolver
from .rigid_body import BridgeSimulation
from .bridge_optimizer import BridgeOptimizer

__all__ = [
    'BaseSimulation',
    'LBMSolver',
    'FluidDynamicsSimulation',
    'WingOptimizer',
    'StaticSolver',
    'BridgeSimulation',
    'BridgeOptimizer',
]