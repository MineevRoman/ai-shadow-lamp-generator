"""Silhouette extraction, 4-connected island bridging, and contour vectorization."""

from pipeline.silhouette.connectivity import ConnectivityResult, repair_connectivity
from pipeline.silhouette.segmenter import SegmentationResult, extract_silhouette
from pipeline.silhouette.vectorizer import vectorize_cutouts

__all__ = [
    "ConnectivityResult",
    "SegmentationResult",
    "extract_silhouette",
    "repair_connectivity",
    "vectorize_cutouts",
]
