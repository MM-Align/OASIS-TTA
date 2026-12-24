"""MRI-sequence availability states.

The sequence order is fixed: index 0 = T1, 1 = T1Gd, 2 = T2, 3 = FLAIR.
A state is a tuple in {0,1}^4 (1 = available, 0 = missing); the code of a
state is the same tuple written as a string, e.g. '1110' = FLAIR missing.
There are 2^4 - 1 = 15 non-empty states.
"""
from itertools import product

MODALITIES = ("T1", "T1Gd", "T2", "FLAIR")


def all_states():
    """The 15 states, ordered from complete input to a single sequence."""
    states = [s for s in product((0, 1), repeat=4) if any(s)]
    states.sort(key=lambda s: (-sum(s), s))
    return states


def state_to_code(state):
    return "".join(str(int(x)) for x in state)


def code_to_state(code):
    return tuple(int(c) for c in code)


def n_missing(state):
    return sum(1 for s in state if s == 0)


def state_name(state):
    """'full', 'missing:FLAIR', 'only:T1', ..."""
    available = [m for m, s in zip(MODALITIES, state) if s]
    missing = [m for m, s in zip(MODALITIES, state) if not s]
    if not missing:
        return "full"
    if len(available) == 1:
        return f"only:{available[0]}"
    return "missing:" + "+".join(missing)
