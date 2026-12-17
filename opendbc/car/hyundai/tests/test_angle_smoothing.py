import unittest

import numpy as np

from opendbc.car import DT_CTRL
from opendbc.car.common.filter_simple import FirstOrderFilter
from opendbc.car.hyundai.carcontroller import ANGLE_SMOOTHING, ANGLE_SMOOTHING_FAST, FAST_ANGLE_SMOOTHING_CARS
from opendbc.car.hyundai.values import CAR

STEER_LIMITED_THRESHOLD = 2.5  # deg, STEER_ANGLE_SATURATION_THRESHOLD in openpilot's latcontrol_angle.py
MPH_TO_MS = 1 / 2.23694


def ramp_lag(smoothing, v_ego, rate):
  """How far the filtered command trails a request that moves at a steady rate (deg/s)."""
  angle_filter = FirstOrderFilter(0.0, 0.2, DT_CTRL)
  request = 0.0
  for _ in range(300):
    request += rate * DT_CTRL
    angle_filter.update_alpha(float(np.interp(v_ego, *smoothing)))
    angle_filter.update(request)
  return request - angle_filter.x


class TestAngleSmoothing(unittest.TestCase):
  def test_only_carnival(self):
    self.assertEqual(FAST_ANGLE_SMOOTHING_CARS, (CAR.KIA_CARNIVAL_4TH_GEN,))

  def test_default_unchanged(self):
    for v_ego, tau in ((0, 0.2), (5, 0.2), (7.5, 0.15), (10, 0.1), (20, 0.0), (30, 0.0)):
      self.assertAlmostEqual(float(np.interp(v_ego, *ANGLE_SMOOTHING)), tau)

  def test_fast_never_smooths_more(self):
    for v_ego in np.arange(0, 36, 0.5):
      self.assertLessEqual(np.interp(v_ego, *ANGLE_SMOOTHING_FAST), np.interp(v_ego, *ANGLE_SMOOTHING))

  def test_fast_matches_default_when_crawling(self):
    for v_ego in np.arange(0, 2.1, 0.5):
      self.assertEqual(np.interp(v_ego, *ANGLE_SMOOTHING_FAST), np.interp(v_ego, *ANGLE_SMOOTHING))

  def test_ordinary_turn_not_limited(self):
    for mph in (11, 13, 15, 20, 25):
      self.assertLess(ramp_lag(ANGLE_SMOOTHING_FAST, mph * MPH_TO_MS, 48), STEER_LIMITED_THRESHOLD, msg=f"{mph} mph")
    # the default trails by more than the threshold at the same speeds
    self.assertGreater(ramp_lag(ANGLE_SMOOTHING, 13 * MPH_TO_MS, 20), STEER_LIMITED_THRESHOLD)


if __name__ == "__main__":
  unittest.main()
