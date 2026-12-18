import os
import re
import unittest

from opendbc.car import structs
from opendbc.car.hyundai.values import CAR, CarControllerParams, HyundaiFlags

ANGLE = structs.CarParams.SteerControlType.angle
TORQUE = structs.CarParams.SteerControlType.torque


def ccp(fingerprint, steer_type):
  return CarControllerParams(structs.CarParams(carFingerprint=fingerprint, steerControlType=steer_type, flags=int(HyundaiFlags.CANFD)))


class TestCarnivalTuning(unittest.TestCase):
  def test_carnival_angle_steer_threshold(self):
    # resting hands on the Carnival read 175-250; only a deliberate push (over 300) counts as the driver steering
    self.assertEqual(ccp(CAR.KIA_CARNIVAL_4TH_GEN, ANGLE).STEER_THRESHOLD, 300)

  def test_other_cars_threshold_unchanged(self):
    self.assertEqual(ccp(CAR.KIA_EV6, ANGLE).STEER_THRESHOLD, 175)
    self.assertEqual(ccp(CAR.KIA_CARNIVAL_4TH_GEN, TORQUE).STEER_THRESHOLD, 250)

  def test_steer_ratio_matches_panda(self):
    # the car code and the panda must use the same steer ratio for the angle limits, or the panda blocks commands
    path = os.path.join(os.path.dirname(__file__), '..', '..', '..', 'safety', 'modes', 'hyundai_canfd_angle_models.h')
    with open(path) as f:
      src = f.read()
    m = re.search(r'\[HYUNDAI_ANGLE_MODEL_KIA_CARNIVAL_4TH_GEN\] = \{[^}]*\.steer_ratio = ([0-9.]+)', src)
    self.assertIsNotNone(m)
    self.assertAlmostEqual(float(m.group(1)), CAR.KIA_CARNIVAL_4TH_GEN.config.specs.steerRatio, places=4)


if __name__ == "__main__":
  unittest.main()
