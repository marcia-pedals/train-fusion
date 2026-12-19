"""Stage 2: what is the phone doing?

  resting   lying still on a surface: the IMU measures the train
  held      in a hand, more or less still (reading, typing): the IMU measures the hand,
            the microphone still hears the train
  handled   being moved about (walking, boarding, pocketing): the IMU measures that, and
            the microphone picks up rubbing and knocks

Classified directly from each second's log10 AC gyroscope RMS against two thresholds
(RESTING_MAX, HELD_MAX). Instantaneous and causal — no learned HMM, and no transition lag
when the phone is picked up or put down. Its output gates the phone-dependent measurements
(features/motion.py, model/emissions.py).
"""

import numpy as np

STATES = ("resting", "held", "handled")
RESTING, HELD, HANDLED = range(3)
# Midpoints between resting (~-2.25), held (~-1.16) and handled (~-0.09) log10(rad/s) AC RMS.
RESTING_MAX = -1.7
HELD_MAX = -0.6


def classify(f: dict) -> np.ndarray:
    """[T] phone state per second (RESTING / HELD / HANDLED) from log10 AC gyro RMS."""
    x = f["gyro_rms"]
    return np.where(x < RESTING_MAX, RESTING, np.where(x < HELD_MAX, HELD, HANDLED)).astype(np.int8)
