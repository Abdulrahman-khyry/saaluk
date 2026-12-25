"""Sa'luk v2.5 (127.4M) — inference, prosodic verification, Nahw auditing and branched generation."""

from .fluency import ArabicFluencyAuditor, FluencyResult, PoemFluencyResult

__version__ = "2.5.0"

__all__ = ["__version__", "ArabicFluencyAuditor", "FluencyResult", "PoemFluencyResult"]
