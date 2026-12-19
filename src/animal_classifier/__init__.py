"""Animal classifier: 25-class transfer-learning image classifier."""

from animal_classifier.classes import CLASSES, CLASS_TO_IDX
from animal_classifier.model import build_model

__all__ = ["CLASSES", "CLASS_TO_IDX", "build_model"]
__version__ = "0.1.0"
