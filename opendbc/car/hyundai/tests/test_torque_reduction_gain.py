import unittest

import numpy as np

from opendbc.car.hyundai.carcontroller import DRIVER_TORQUE_HOLD_FRAMES, DRIVER_TORQUE_IMMEDIATE, DriverTorqueHold, compute_torque_reduction_gain

MPH = 0.44704


def settled_gain(torque, v_ego, fast_handoff, full_strength=False):
  gain = 0.6
  for _ in range(400):
    gain = compute_torque_reduction_gain(torque, v_ego, True, gain, fast_handoff=fast_handoff, full_strength=full_strength)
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



class TestFullStrength(unittest.TestCase):
  def test_full_strength_at_speed(self):
    for mph in (25, 30, 45, 55, 70):
      self.assertAlmostEqual(settled_gain(0, mph * MPH, True, full_strength=True), 1.0, delta=0.001, msg=f"{mph=}")

  def test_never_above_one(self):
    # the panda rejects gain raw > 250 (1.0)
    for v_ego in np.arange(0., 40., 0.5):
      for torque in range(0, 1000, 25):
        self.assertLessEqual(settled_gain(torque, v_ego, True, full_strength=True), 1.0, msg=f"{v_ego=} {torque=}")

  def test_unchanged_below_20_mph(self):
    for mph in (3, 5, 10, 15, 19.9):
      for torque in range(0, 1000, 25):
        self.assertAlmostEqual(settled_gain(torque, mph * MPH, True, full_strength=True), settled_gain(torque, mph * MPH, True), delta=0.001,
                               msg=f"{mph=} {torque=}")

  def test_handoff_unchanged_when_driver_steers(self):
    # firm driver torque still drops the gain to the same shelf and floor as before
    for mph in (25, 40, 60):
      for torque in (275, 350, 450, 700):
        self.assertAlmostEqual(settled_gain(torque, mph * MPH, True, full_strength=True), settled_gain(torque, mph * MPH, True), delta=0.001,
                               msg=f"{mph=} {torque=}")

  def test_default_cars_unchanged(self):
    self.assertAlmostEqual(settled_gain(0, 30 * MPH, False), 0.85, delta=0.005)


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
