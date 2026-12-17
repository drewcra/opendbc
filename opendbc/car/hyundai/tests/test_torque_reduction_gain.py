import unittest

import numpy as np

from opendbc.car.hyundai.carcontroller import DRIVER_TORQUE_HOLD_FRAMES, DRIVER_TORQUE_IMMEDIATE, DriverTorqueHold, compute_torque_reduction_gain


def settled_gain(torque, v_ego, fast_handoff):
  gain = 0.6
  for _ in range(400):
    gain = compute_torque_reduction_gain(torque, v_ego, True, gain, fast_handoff=fast_handoff)
  return gain


class TestTorqueReductionGain(unittest.TestCase):
  SPEEDS = np.arange(0., 36., 1.)

  def test_default_curve_unchanged(self):
    for torque, expected in ((0, 0.85), (150, 0.596), (250, 0.596), (400, 0.38), (700, 0.176)):
      self.assertAlmostEqual(settled_gain(torque, 23 / 2.237, False), expected, delta=0.02, msg=f"torque {torque}")

  def test_fast_handoff_never_stronger_than_default(self):
    for v_ego in self.SPEEDS:
      for torque in range(0, 1000, 25):
        self.assertLessEqual(settled_gain(torque, v_ego, True), settled_gain(torque, v_ego, False) + 0.005, msg=f"{v_ego=} {torque=}")

  def test_fast_handoff_same_for_light_torque(self):
    for v_ego in self.SPEEDS:
      for torque in (0, 50, 100, 150, 170):
        self.assertAlmostEqual(settled_gain(torque, v_ego, True), settled_gain(torque, v_ego, False), delta=0.005, msg=f"{v_ego=} {torque=}")

  def test_fast_handoff_reaches_floor(self):
    for v_ego in self.SPEEDS[3:]:
      self.assertAlmostEqual(settled_gain(450, v_ego, True), 0.1, delta=0.005, msg=f"{v_ego=}")

  def test_inactive_goes_to_zero(self):
    gain = 0.85
    for _ in range(400):
      gain = compute_torque_reduction_gain(0, 20., False, gain, fast_handoff=True)
    self.assertEqual(gain, 0.)



class TestDriverTorqueHold(unittest.TestCase):
  def test_short_burst_ignored(self):
    hold = DriverTorqueHold()
    for torque in [0] * 30 + [300] * (DRIVER_TORQUE_HOLD_FRAMES - 1) + [0] * 30:
      self.assertEqual(hold.update(torque), 0)

  def test_held_torque_passes(self):
    for sign in (-1, 1):
      hold = DriverTorqueHold()
      for _ in range(DRIVER_TORQUE_HOLD_FRAMES):
        out = hold.update(sign * 200)
      self.assertEqual(out, sign * 200)

  def test_strong_torque_is_immediate(self):
    for sign in (-1, 1):
      hold = DriverTorqueHold()
      self.assertEqual(hold.update(sign * DRIVER_TORQUE_IMMEDIATE), sign * DRIVER_TORQUE_IMMEDIATE)

  def test_alternating_torque_ignored(self):
    hold = DriverTorqueHold()
    for i in range(100):
      self.assertEqual(hold.update(200 if i % 10 < 5 else -200), 0)


if __name__ == "__main__":
  unittest.main()
