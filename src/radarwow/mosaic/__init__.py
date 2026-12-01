"""radar-wow stage 8: multi-radar compositing and radar-to-radar comparison."""

from .composite import composite, mosaic_grid, mosaic_hourly, overlap_difference, quality_index, to_grid
from .opera import OPERA_PROJ, OperaGrid, compare, default_qc, despike, lowest_beam_composite, lowest_sweep, marshall_palmer_rate, max_composite, read_opera_composite, sweep_to_opera

PLANNED = ["SeamlessHybridScan (Qi & Zhang 2017)"]
__all__ = ["composite", "mosaic_grid", "mosaic_hourly", "overlap_difference", "quality_index", "to_grid",
           "OPERA_PROJ", "OperaGrid", "compare", "default_qc", "despike", "lowest_beam_composite", "lowest_sweep", "marshall_palmer_rate", "max_composite", "read_opera_composite", "sweep_to_opera"]
