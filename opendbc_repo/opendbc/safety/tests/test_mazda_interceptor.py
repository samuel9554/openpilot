from unittest.mock import patch

import numpy as np
import pytest

from opendbc.car import gen_empty_fingerprint, structs
from opendbc.car.mazda.interface import CarInterface
from opendbc.car.mazda.values import CAR, MazdaFlags
from opendbc.car.structs import CarParams
from opendbc.safety.tests.common import CANPackerSafety
from opendbc.safety.tests.libsafety.libsafety_py import libsafety, make_CANPacket
from openpilot.common.params import Params


def setup_mode(flags, experience=0):
  libsafety.set_alternative_experience(experience)
  assert libsafety.set_safety_hooks(CarParams.SafetyModel.mazda, int(flags)) == 0
  libsafety.init_tests()
  libsafety.set_timer(0)


def test_ti2_checks_steering_and_acceleration_authority():
  setup_mode(MazdaFlags.GEN2)
  packer = CANPackerSafety("mazda_2019")
  steer = packer.make_can_msg_safety("EPS_LKAS", 1, {"LKAS_REQUEST": 35})
  acc = packer.make_can_msg_safety("ACC", 2, {"ACCEL_CMD": 2020})
  hold = packer.make_can_msg_safety("ACC", 2, {"ACCEL_CMD": 2000, "HOLD": 1})
  neutral = packer.make_can_msg_safety("ACC", 2, {"ACCEL_CMD": 2000})
  assert not libsafety.safety_tx_hook(steer)
  assert not libsafety.safety_tx_hook(acc)
  assert not libsafety.safety_tx_hook(hold)
  assert libsafety.safety_tx_hook(neutral)

  libsafety.set_controls_allowed(True)
  assert libsafety.safety_tx_hook(steer)
  assert libsafety.safety_tx_hook(acc)
  assert libsafety.safety_tx_hook(hold)
  excessive = packer.make_can_msg_safety("ACC", 2, {"ACCEL_CMD": 2401})
  assert not libsafety.safety_tx_hook(excessive)


@pytest.mark.parametrize("candidate,gen,dbc", [
  (CAR.MAZDA_3_2019, MazdaFlags.GEN2, "mazda_2019"),
  (CAR.MAZDA_3_2023, MazdaFlags.GEN3, "mazda_2023"),
])
@pytest.mark.parametrize("direction", [-1, 1])
def test_ti2_yields_to_opposing_driver_at_the_panda_rates(candidate, gen, dbc, direction):
  setup_mode(gen)
  libsafety.set_controls_allowed(True)
  packer = CANPackerSafety(dbc)
  cp = CarInterface.get_params(candidate, gen_empty_fingerprint(), [], False, False, False)
  ci = CarInterface(cp)
  ci.update([])  # Register the signals the Mazda state reader needs.
  cc = structs.CarControl(latActive=True)
  cc.actuators.torque = direction * 0.045  # 360 CAN units, well below the static torque cap.
  step = 0

  def update(driver):
    nonlocal step
    step += 1
    libsafety.set_timer(step * 10_000)
    feedback = packer.make_can_msg("TI_FEEDBACK", 1, {"STEER_TORQUE_SENSOR": driver})
    assert libsafety.safety_rx_hook(make_CANPacket(feedback[0], feedback[2], feedback[1]))
    now_ns = step * 10_000_000
    ci.update([(now_ns, [feedback])])
    actuators, messages = ci.CC.update(cc.as_reader(), ci.CS, now_ns)
    steer, = (make_CANPacket(addr, bus, data) for addr, data, bus in messages if addr == 0x249)
    assert libsafety.safety_tx_hook(steer)
    return direction * actuators.torqueOutputCan

  assert [update(0) for _ in range(8)] == list(range(45, 361, 45))
  assert update(-direction * 1400) == 360
  assert [update(-direction * 1600) for _ in range(6)] == [280, 200, 120, 40, 0, 0]
  assert update(0) == 45
  assert update(direction * 1600) == 90


TI1_FLAGS = MazdaFlags.GEN1 | MazdaFlags.TORQUE_INTERCEPTOR


class DualMotor:
  """Runs the Mazda host code against Panda, including the frames Panda rejects."""
  EPS, TI = 0x243, 0x249

  def __init__(self):
    setup_mode(TI1_FLAGS)
    libsafety.set_controls_allowed(True)
    self.packer = CANPackerSafety("mazda_interceptor_2017")
    with patch.object(Params, "get_bool", side_effect=lambda key: key == "TorqueInterceptorEnabled"):
      cp = CarInterface.get_params(CAR.MAZDA_6, gen_empty_fingerprint(), [], False, False, False)
    self.ci = CarInterface(cp)
    self.ci.update([])  # Register the signals the Mazda state reader needs.
    self.returned = []
    self.step = 0

  def update(self, torque, driver=0, blocked=False, state=3, active=True):
    """Returns (EPS torque, TI torque, rejected addresses)."""
    self.step += 1
    libsafety.set_timer(self.step * 10_000)
    feedback = self.packer.make_can_msg("TI_FEEDBACK", 1, {"STATE": state, "TI_TORQUE_SENSOR": driver})
    assert libsafety.safety_rx_hook(make_CANPacket(feedback[0], feedback[2], feedback[1]))
    now_ns = self.step * 10_000_000
    frames = [feedback, self.packer.make_can_msg("STEER_RATE", 0, {"LKAS_BLOCK": blocked}), *self.returned]
    self.ci.update([(now_ns, frames)])
    cc = structs.CarControl(latActive=active)
    cc.actuators.torque = float(torque)
    _, messages = self.ci.CC.update(cc.as_reader(), self.ci.CS, now_ns)
    self.returned = []
    output = {}
    for addr, data, bus in messages:
      if addr in (self.EPS, self.TI):
        output[addr] = ((data[0] & 0xF) << 8) + data[1] - 2048
        if not libsafety.safety_tx_hook(make_CANPacket(addr, bus, data)):
          self.returned.append((addr, data, bus + 192))
    return output[self.EPS], output[self.TI], {frame[0] for frame in self.returned}


@pytest.mark.parametrize("name,bus,step", [("CAM_LKAS", 0, 10), ("CAM_LKAS2", 1, 6)])
@pytest.mark.parametrize("direction", [-1, 1])
def test_original_ti_limits_each_motor_separately(name, bus, step, direction):
  setup_mode(TI1_FLAGS)
  packer = CANPackerSafety("mazda_interceptor_2017")
  other = ("CAM_LKAS2", 1, 6) if name == "CAM_LKAS" else ("CAM_LKAS", 0, 10)

  def send(torque, motor=(name, bus)):
    torque = int(torque) * direction
    values = {"LKAS_REQUEST": torque} | ({"CHKSUM": torque} if motor[0] == "CAM_LKAS2" else {})
    return bool(libsafety.safety_tx_hook(packer.make_can_msg_safety(motor[0], motor[1], values)))

  def feedback(**fields):
    for _ in range(6):  # Fill the driver torque history.
      assert libsafety.safety_rx_hook(packer.make_can_msg_safety("TI_FEEDBACK", 1, {"STATE": 3, "TI_TORQUE_SENSOR": 0} | fields))

  assert send(0)
  assert not send(1)
  libsafety.set_controls_allowed(True)
  assert not send(1)  # The TI has not reported that it is ready.
  feedback()
  assert not send(step + 1)

  # The other motor stays at zero and must not disturb this ramp.
  tick = 0
  for torque in range(step, 601, step):
    tick += 1
    libsafety.set_timer(tick * 10_000)
    assert send(torque) and send(0, other[:2])
  assert not send(601)
  assert not send(600)  # A violation restarts the ramp from zero.
  assert send(0, other[:2]) and send(other[2], other[:2])

  for torque in range(step, 601, step):
    tick += 1
    libsafety.set_timer(tick * 10_000)
    assert send(torque)
  feedback(TI_TORQUE_SENSOR=-30 * direction)
  assert not send(600)  # The driver opposes the motor, so holding torque is a violation.
  libsafety.set_controls_allowed(False)
  assert not send(1) and send(0)


@pytest.mark.parametrize("direction", [-1, 1])
def test_dual_motor_reaches_full_torque_and_yields_to_driver(direction):
  car = DualMotor()
  outputs = [car.update(direction) for _ in range(110)]
  assert outputs[0] == (10 * direction, 6 * direction, set())
  assert outputs[-1] == (600 * direction, 600 * direction, set())
  assert not any(rejected for _, _, rejected in outputs)
  outputs = [car.update(direction, driver=-30 * direction) for _ in range(50)]
  assert outputs[23][0] == 0 and outputs[39][1] == 0
  assert not any(rejected for _, _, rejected in outputs)
  assert car.update(direction, driver=30 * direction) == (10 * direction, 6 * direction, set())


def test_dual_motor_eps_waits_for_lkas_and_both_stop_without_ti():
  car = DualMotor()
  assert [car.update(1, blocked=True)[:2] for _ in range(3)] == [(0, 6), (0, 12), (0, 18)]
  assert [car.update(1)[:2] for _ in range(3)] == [(10, 24), (20, 30), (30, 36)]
  assert car.update(1, blocked=True) == (0, 42, set())
  car.update(1)
  assert car.update(1, state=2) == (0, 0, set())
  assert car.update(1, active=False) == (0, 0, set())


def test_dual_motor_commands_always_satisfy_panda():
  car = DualMotor()
  rng = np.random.default_rng(0)
  torque, driver, blocked, state, active = 0., 0., False, 3, True
  peak = 0
  for _ in range(20_000):
    torque = np.clip(torque + rng.normal(0, 0.08), -1, 1) if rng.random() > 0.002 else rng.choice([-1., 1.])
    driver = np.clip(driver * 0.98 + rng.normal(0, 3), -85, 85) if rng.random() > 0.002 else rng.choice([-60., 60.])
    blocked ^= rng.random() < 0.003
    active ^= rng.random() < 0.003
    state = 3 if rng.random() > 0.002 else 2
    eps, ti, rejected = car.update(torque, int(driver), blocked, state, active)
    assert not rejected
    assert not (eps and (blocked or not active or state != 3))
    peak = max(peak, abs(eps))
  assert peak == 600


@pytest.mark.parametrize("name,bus,addr", [("CAM_LKAS", 0, 0x243), ("CAM_LKAS2", 1, 0x249)])
def test_dual_motor_recovers_after_panda_rejects_a_command(name, bus, addr):
  car = DualMotor()
  for _ in range(110):
    car.update(1)
  # Clear one Panda rate history while the host still holds full torque.
  assert not libsafety.safety_tx_hook(car.packer.make_can_msg_safety(name, bus, {"LKAS_REQUEST": 601, "CHKSUM": 601 if bus else 0}))
  outputs = [car.update(1) for _ in range(110)]
  assert [rejected for _, _, rejected in outputs[:2]] == [{addr}, set()]
  assert not any(rejected for _, _, rejected in outputs[1:])
  assert outputs[-1][:2] == (600, 600)


def test_contradictory_generation_flags_fail_closed():
  setup_mode(MazdaFlags.GEN1 | MazdaFlags.GEN2)
  libsafety.set_controls_allowed(True)
  request = CANPackerSafety("mazda_2019").make_can_msg_safety("EPS_LKAS", 1, {"LKAS_REQUEST": 0})
  assert not libsafety.safety_tx_hook(request)


@pytest.mark.parametrize("gen,dbc,cruise_bus,off,ready,engaged", [
  (MazdaFlags.GEN2, "mazda_2019", 0, 0, 1, 2),
  (MazdaFlags.GEN3, "mazda_2023", 1, 1, 2, 3),
])
@pytest.mark.parametrize("manual", [False, True])
def test_ti2_aol_at_standstill(gen, dbc, cruise_bus, off, ready, engaged, manual):
  setup_mode(gen | (MazdaFlags.MANUAL_TRANSMISSION if manual else 0), experience=32)
  packer = CANPackerSafety(dbc)
  send = packer.make_can_msg_safety
  libsafety.set_aol_test_heartbeat(True)

  def receive(name, bus, **fields):
    assert libsafety.safety_rx_hook(send(name, bus, fields))

  receive("BRAKE_PEDAL_SLOW" if gen == MazdaFlags.GEN2 else "BRAKE_PEDAL", 0)
  receive("ENGINE_DATA", 2)
  if gen == MazdaFlags.GEN2:
    receive("SPEED", 2)
  else:
    receive("WHEEL_SPEEDS", 0)
  receive("TI_FEEDBACK", 1)
  gear_message = "MANUAL_GEAR" if manual else "GEAR"
  receive(gear_message, 2, GEAR=1)
  receive("CRUZE_STATE", cruise_bus, CRZ_STATE=off)
  libsafety.safety_tick()
  receive("CRUZE_STATE", cruise_bus, CRZ_STATE=off)
  libsafety.aol_set_host_request(3)
  steer = send("EPS_LKAS", 1, {"LKAS_REQUEST": 35})
  accel = send("ACC", 2, {"ACCEL_CMD": 2020})
  assert not libsafety.safety_tx_hook(steer)
  receive("CRUZE_STATE", 1 - cruise_bus, CRZ_STATE=ready)
  assert libsafety.aol_get_permission_mask() == 0

  receive("CRUZE_STATE", cruise_bus, CRZ_STATE=ready)
  assert not libsafety.get_controls_allowed()
  assert libsafety.aol_get_permission_mask() == 1
  assert libsafety.safety_tx_hook(steer)
  assert not libsafety.safety_tx_hook(accel)
  assert not libsafety.safety_tx_hook(send("EPS_LKAS", 1, {"LKAS_REQUEST": 8001}))
  receive("CRUZE_STATE", cruise_bus, CRZ_STATE=engaged)
  assert libsafety.get_controls_allowed()
  assert libsafety.aol_get_permission_mask() == (3 if gen == MazdaFlags.GEN2 else 1)
  assert bool(libsafety.safety_tx_hook(accel)) == (gen == MazdaFlags.GEN2)
  receive("CRUZE_STATE", cruise_bus, CRZ_STATE=ready)
  assert libsafety.aol_get_permission_mask() == 1
  assert not libsafety.safety_tx_hook(accel)
  receive(gear_message, 2, GEAR=2 if manual else 12)
  assert libsafety.aol_get_permission_mask() == 0
  assert not libsafety.safety_tx_hook(steer)
  receive(gear_message, 2, GEAR=1)
  assert libsafety.aol_get_permission_mask() == 1
  receive("CRUZE_STATE", cruise_bus, CRZ_STATE=off)
  assert not libsafety.safety_tx_hook(steer)


@pytest.mark.parametrize("flags", [
  MazdaFlags.GEN1 | MazdaFlags.TORQUE_INTERCEPTOR | MazdaFlags.NO_FSC,
  MazdaFlags.GEN1 | MazdaFlags.TORQUE_INTERCEPTOR | MazdaFlags.RADAR_INTERCEPTOR,
  MazdaFlags.GEN1 | MazdaFlags.RADAR_INTERCEPTOR,
  MazdaFlags.GEN1 | MazdaFlags.NO_MRCC,
])
def test_gen1_interceptor_aol_signal_sources(flags):
  setup_mode(flags, experience=32)
  packer = CANPackerSafety("mazda_interceptor_2017")
  send = packer.make_can_msg_safety
  libsafety.set_aol_test_heartbeat(True)
  has_ti = bool(flags & MazdaFlags.TORQUE_INTERCEPTOR)
  pedal_cruise = bool(flags & (MazdaFlags.RADAR_INTERCEPTOR | MazdaFlags.NO_MRCC))
  cruise = "PEDALS" if pedal_cruise else "CRZ_CTRL"

  def receive(name, bus=0, **fields):
    assert libsafety.safety_rx_hook(send(name, bus, fields))

  for name, fields in (("CRZ_BTNS", {}), ("ENGINE_DATA", {"SPEED": 60}),
                       ("STEER_TORQUE", {"STEER_TORQUE_SENSOR": 0}), ("PEDALS", {}),
                       ("GEAR", {"GEAR": 4}), ("STEER_RATE", {})):
    receive(name, **fields)
  if has_ti:
    receive("TI_FEEDBACK", 1, STATE=3)
  else:
    receive("CAM_LKAS", 2)
  receive(cruise)
  libsafety.safety_tick()
  receive(cruise)
  libsafety.aol_set_host_request(1)
  receive("CRZ_CTRL" if pedal_cruise else "PEDALS", 2 if pedal_cruise else 0, CRZ_AVAILABLE=1)
  assert libsafety.aol_get_permission_mask() == 0
  receive(cruise, CRZ_AVAILABLE=1)
  assert libsafety.aol_get_permission_mask() == 1
  steer = (send("CAM_LKAS2", 1, {"LKAS_REQUEST": 5, "CHKSUM": 5}) if has_ti else
           send("CAM_LKAS", 0, {"LKAS_REQUEST": 5}))
  assert libsafety.safety_tx_hook(steer)
  if has_ti:
    receive("TI_FEEDBACK", 1, STATE=3, ERROR=1)
  else:
    receive("STEER_RATE", LKAS_BLOCK=1)
  assert libsafety.aol_get_permission_mask() == 0
  assert not libsafety.safety_tx_hook(steer)


@pytest.mark.parametrize("gen,dbc,bus,off,available", [
  (MazdaFlags.GEN2, "mazda_2019", 0, 0, 1),
  (MazdaFlags.GEN3, "mazda_2023", 1, 1, 2),
])
def test_ti2_startup_can_grant_held_available_after_missing_gear(gen, dbc, bus, off, available):
  setup_mode(gen, experience=32)
  pack = CANPackerSafety(dbc).make_can_msg_safety

  def receive(name, src, **fields):
    assert libsafety.safety_rx_hook(pack(name, src, fields))

  receive("BRAKE_PEDAL_SLOW" if gen == MazdaFlags.GEN2 else "BRAKE_PEDAL", 0)
  receive("ENGINE_DATA", 2)
  if gen == MazdaFlags.GEN2:
    receive("SPEED", 2)
  else:
    receive("WHEEL_SPEEDS", 0)
  receive("TI_FEEDBACK", 1)
  receive("GEAR", 2, GEAR=1)
  receive("CRUZE_STATE", bus, CRZ_STATE=off)
  libsafety.safety_tick()
  receive("CRUZE_STATE", bus, CRZ_STATE=off)

  # The first AVAILABLE sample arrives before the gear receipt can authorize steering.
  libsafety.set_timer(310_000)
  receive("ENGINE_DATA", 2)
  receive("TI_FEEDBACK", 1)
  receive("CRUZE_STATE", bus, CRZ_STATE=available)
  assert libsafety.aol_get_permission_mask() == 0
  receive("GEAR", 2, GEAR=1)
  libsafety.set_aol_test_heartbeat(True)
  libsafety.aol_set_host_request(1)
  receive("CRUZE_STATE", bus, CRZ_STATE=available)
  assert libsafety.aol_get_permission_mask() == 0
  libsafety.set_timer(310_010)
  libsafety.aol_set_host_request(1)
  assert libsafety.aol_get_permission_mask() == 1
  assert not libsafety.get_controls_allowed()
