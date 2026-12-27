"""Route Gen 1 torque-interceptor feedback before Card requires valid CAN."""

import time

from opendbc.car import Bus, structs
from opendbc.car.mazda.values import MazdaFlags


def request(card):
  cp = card.CP
  ti_profile = MazdaFlags.GEN1 | MazdaFlags.TORQUE_INTERCEPTOR
  if (cp.brand != 'mazda' or cp.passive or cp.notCar or len(cp.safetyConfigs) != 1 or
      cp.flags & ti_profile != ti_profile):
    return False
  if not card.params.get_bool('ControlsReady'):
    card.params.put_bool('ObdMultiplexingEnabled', True, block=True)
  return True


def advance(card, state, *, initialized):
  """Return whether startup owns the send cycle while TI_FEEDBACK is missing."""
  sm = card.sm
  pandas = sm['pandaStates']
  boot_ns = time.clock_gettime_ns(time.CLOCK_BOOTTIME)
  # Check the age, not the rate. A Card stall lowers the measured rate for many cycles.
  current = (sm.alive['pandaStates'] and sm.valid['pandaStates'] and sm.seen['pandaStates'] and
             0 < sm.logMonoTime['pandaStates'] <= boot_ns and
             boot_ns - sm.logMonoTime['pandaStates'] <= 300_000_000 and len(pandas) == 1)
  if not current and not card.ci_initialized:
    return not state.canValid

  panda, config = pandas[0] if current else None, card.CP.safetyConfigs[0]
  configured = (current and panda.safetyModel == config.safetyModel and panda.safetyParam == config.safetyParam and
                panda.alternativeExperience == card.CP.alternativeExperience)
  ready = state.canValid and not state.canTimeout
  if configured:
    if card.params.get_bool('ObdMultiplexingEnabled'):
      card.params.put_bool('ObdMultiplexingEnabled', False)
    if initialized and ready:
      card.mazda_ti_startup_pending = False
      return False
  elif ready and (initialized or not card.ci_initialized):
    return False  # The ordinary startup path hands off to Mazda safety and sends from then on.

  parsers = card.CI.can_parsers
  if state.canTimeout or not all(parsers[bus].can_valid for bus in (Bus.pt, Bus.cam)):
    return True
  if current and (not (panda.ignitionLine or panda.ignitionCan) or panda.faults or panda.heartbeatLost):
    return True

  if configured or card.ci_initialized:
    # Panda blocks the camera's LKAS and HUD frames as soon as it hands over, and the EPS
    # latches a fault after about 0.5s without them. Send from the handover request on, moving
    # or not, so that Panda accepts the first frame after the switch and rejects the earlier ones.
    # The inactive command also carries the neutral frame that wakes a silent TI.
    if not configured:
      # Panda would reject a HUD frame now. Hold the frame count just below the next one, in
      # step with the 16-count LKAS counter, so that the HUD follows the switch closely.
      card.CI.CC.frame = 34 + (card.CI.CC.frame - 34) % 16
    inactive = structs.CarControl.new_message().as_reader()
    _, can_sends = card.CI.apply(inactive, boot_ns)
    card.publish_sendcan(can_sends, valid=False)
    return True

  # Hand over only at rest, with observable OBD traffic and no active controls.
  body = parsers[Bus.body]
  if (not state.standstill or state.gasPressed or panda.controlsAllowed or
      not 0 < body.last_nonempty_nanos <= boot_ns or boot_ns - body.last_nonempty_nanos > 300_000_000):
    return True

  if panda.safetyModel == 'elm327' and panda.safetyParam == 0:
    card.CI.init(card.CP, *card.can_callbacks)
    # Do not wait for the disk here. pandad can switch Panda while this write still blocks Card.
    card.params.put_bool('ControlsReady', True)
    card.ci_initialized = True
  return True
