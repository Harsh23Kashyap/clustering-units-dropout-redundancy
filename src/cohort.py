"""Evaluation cohort and fixed settings, registered in PROTOCOL.md. Runs 0, 1 and 900 were seen before the seal."""
L2 = 1e-5
DROPS = (0.0, 0.5)
RUNS = tuple(range(100, 109))
UNTRAINED_RUNS = (100, 101, 102)
MAX_EPOCHS = 20
MC_STEPS = 5000
TAU = 0.8
SENSITIVITY_TAU = 0.7
N_RANDOM = 8
MARGIN = 0.007
MIN_TEST_ACC = 0.8
EXPOSED_RUNS = (0, 1, 900)


def jobs():
    trained = [(drop, run, True) for run in RUNS for drop in DROPS]
    return trained + [(0.0, run, False) for run in UNTRAINED_RUNS]
