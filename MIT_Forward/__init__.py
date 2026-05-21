"""MIT forward eddy-current solver package."""

from .A_distribution import ADistribution
from .B_distribution import BDistribution
from .current_distribution import CurrentDistribution
from .distribution import Cuboid, Cylinder, Distribution, Ellipsoid, Shape3D, Sphere
from .net_J import NetJ
from .net_psi import NetPsi, NeuralNetworkPsi
from .secondary_field import SecondaryFieldCalculator
from .sigma_distribution import SigmaDistribution
from .solver import EddyCurrentSolver
from .utils import select_device

__all__ = [
    "ADistribution",
    "BDistribution",
    "Cuboid",
    "Cylinder",
    "CurrentDistribution",
    "Distribution",
    "EddyCurrentSolver",
    "Ellipsoid",
    "NetJ",
    "NetPsi",
    "NeuralNetworkPsi",
    "SecondaryFieldCalculator",
    "Shape3D",
    "SigmaDistribution",
    "Sphere",
    "select_device",
]
