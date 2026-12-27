from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from opendbc.car import Bus, gen_empty_fingerprint, structs
from opendbc.car.mazda.interface import CarInterface
from opendbc.car.mazda.stock_aol import qualified
from opendbc.car.mazda.values import CAR
from openpilot.cereal import messaging
from openpilot.common.params import Params
from openpilot.starpilot.car.mazda import ti_startup


class Startup:
  """Drives the TI startup with a real SubMaster at the Card and pandad rates."""

  def __init__(self, monkeypatch, tmp_path, experience=0):
    with monkeypatch.context() as configure:
      configure.setattr(Params, "get_bool", lambda _, param: param == "TorqueInterceptorEnabled")
      self.cp = CarInterface.get_params(CAR.MAZDA_CX5, gen_empty_fingerprint(), [], False, False, False)
    self.cp.alternativeExperience = experience
    self.cp.fingerprintSource = "fixed"
    assert qualified(self.cp)
    self.ci = CarInterface(self.cp)
    self.ci.update([])  # Register the camera signals copied into the replacement frames.
    self.ci.init = Mock()
    self.ci.can_parsers = {bus: SimpleNamespace(can_valid=True, last_nonempty_nanos=0) for bus in Bus}
    self.params = Params(str(tmp_path))
    self.clock = 3_000_000_000
    monkeypatch.setattr(ti_startup.time, "clock_gettime_ns", lambda _: self.clock)
    self.panda = {"safetyModel": "elm327", "safetyParam": 1, "ignitionCan": True}
    self.sm = messaging.SubMaster(["pandaStates", "carControl"])  # Card also runs at the 100 Hz control rate.
    self.card = SimpleNamespace(CP=self.cp, CI=self.ci, sm=self.sm, params=self.params, can_callbacks=(None, None),
                                ci_initialized=False, publish_sendcan=Mock())
    self.state = structs.CarState(standstill=True, canValid=False)
    self.card.mazda_ti_startup_pending = ti_startup.request(self.card)
    self.publish_panda()

  def publish_panda(self, *, elapsed_ms=100, **fields):
    self.clock += elapsed_ms * 1_000_000
    self.panda |= fields
    message = messaging.new_message("pandaStates", 1, valid=True, logMonoTime=self.clock)
    for name, value in self.panda.items():
      setattr(message.pandaStates[0], name, value)
    self.sm.update_msgs(self.clock * 1e-9, [message.as_reader()])

  def configure_panda(self, elapsed_ms=100):
    self.publish_panda(elapsed_ms=elapsed_ms, safetyModel="mazda", safetyParam=self.cp.safetyConfigs[0].safetyParam,
                       alternativeExperience=self.cp.alternativeExperience)

  def advance(self, initialized=False):
    """Returns (startup owns the cycle, the frames it sent)."""
    self.card.publish_sendcan.reset_mock()
    owned = ti_startup.advance(self.card, self.state, initialized=initialized)
    if not self.card.publish_sendcan.called:
      return owned, None
    assert self.card.publish_sendcan.call_args.kwargs == {"valid": False}
    frames = {(addr, bus): data for addr, data, bus in self.card.publish_sendcan.call_args.args[0]}
    for key, start in (((0x243, 0), 0), ((0x249, 1), 0), ((0x249, 1), 2)):
      assert int.from_bytes(frames[key][start:start + 2], "big") & 0xFFF == 2048
    return owned, set(frames)


STEERING = {(0x243, 0), (0x249, 1)}
HUD = {(0x440, 0)}


@pytest.mark.parametrize("experience", (0, 32))
def test_ti_cold_start_uses_obd_and_sends_only_neutral_until_feedback(monkeypatch, tmp_path, experience):
  start = Startup(monkeypatch, tmp_path, experience)
  card, params, state = start.card, start.params, start.state
  assert card.mazda_ti_startup_pending and params.get_bool("ObdMultiplexingEnabled")
  assert start.advance() == (True, None)
  start.publish_panda(safetyParam=0)
  assert start.advance() == (True, None)
  start.ci.can_parsers[Bus.body].last_nonempty_nanos = start.clock
  state.standstill = False
  assert start.advance() == (True, None)
  assert not card.ci_initialized
  state.standstill = True
  assert start.advance() == (True, None)
  assert card.ci_initialized and params.get_bool("ControlsReady", block=True)

  # Panda cuts off the camera as soon as it switches, so replacement frames must already be
  # flowing, including after the driver pulls away or sets cruise before initialization ends.
  assert start.advance() == (True, STEERING)
  start.configure_panda()
  sent = set()
  for cycle in range(48):
    state.standstill, state.gasPressed = cycle < 16, cycle >= 32
    start.publish_panda(controlsAllowed=16 <= cycle < 32)
    owned, frames = start.advance()
    assert owned and STEERING <= frames
    sent |= frames
  assert sent == STEERING | HUD

  state.canValid = True
  assert start.advance() == (True, STEERING)
  assert start.advance(initialized=True) == (False, None)
  assert not card.mazda_ti_startup_pending


@pytest.mark.parametrize("stall_ms", (0, 150, 585))
def test_ti_startup_replaces_camera_frames_despite_a_card_stall(monkeypatch, tmp_path, stall_ms):
  # A 585 ms stall at the handover request once delayed the first frame until the EPS faulted.
  start = Startup(monkeypatch, tmp_path)
  switch_ns = None
  steering, hud = [], []
  for cycle in range(300):
    start.clock += 10_000_000
    if cycle == 51:  # The previous cycle requested the handover.
      assert start.card.ci_initialized
      start.clock += stall_ms * 1_000_000
      switch_ns = start.clock + 15_000_000
    if cycle % 10 == 0:
      if switch_ns is not None and start.clock >= switch_ns:
        start.configure_panda(elapsed_ms=0)
      else:
        start.publish_panda(elapsed_ms=0, safetyParam=0)
    else:
      start.sm.update_msgs(start.clock * 1e-9, [])
    if cycle == 50:
      start.ci.can_parsers[Bus.body].last_nonempty_nanos = start.clock
    owned, frames = start.advance()
    assert owned
    if switch_ns is not None and start.clock >= switch_ns and frames:  # Panda accepts frames from here on.
      steering.append((start.clock - switch_ns) / 1e6)
      if HUD <= frames:
        hud.append((start.clock - switch_ns) / 1e6)
  assert steering[0] <= 10 and max(np.diff(steering)) <= 10
  assert hud[0] <= 250 and max(np.diff(hud)) <= 500
