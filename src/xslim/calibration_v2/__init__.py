# Copyright (c) 2026 SpacemiT. All rights reserved.
"""Local quantization diagnostics, independent of PPQ execution state."""

from .numerics import fake_quantize
from .statistics import ActivationCollector, select_activation

from .search import run_search, search_block
from .analysis import error_attribution, sensitivity, run_analysis
