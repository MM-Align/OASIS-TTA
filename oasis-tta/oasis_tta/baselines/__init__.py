"""Baselines, all run through the same stream, model, patch and metric code."""
from .classic import COME, EATA, SAR, CoTTA, MemBN, Source, Tent
from .extra import DRTTA, TEGDA, DeYO, GraTa, RoTTA, SicTTA
from .medical import PASS, TTGA, VPTTA, SmaRT, TestFit
from .vista import VISTA

BASELINES = {
    "source": Source,
    "tent": Tent, "eata": EATA, "sar": SAR, "cotta": CoTTA, "come": COME, "membn": MemBN,
    "rotta": RoTTA, "deyo": DeYO,
    "smart": SmaRT, "vptta": VPTTA, "pass": PASS, "testfit": TestFit, "ttga": TTGA,
    "vista": VISTA, "tegda": TEGDA, "sictta": SicTTA, "grata": GraTa, "drtta": DRTTA,
}
