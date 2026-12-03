"""
Copyright (c) 2021-, Haibin Wen, sunnypilot, and a number of other contributors.

This file is part of sunnypilot and is licensed under the MIT License.
See the LICENSE.md file in the root directory for more details.
"""

from openpilot.cereal import log, custom
from opendbc.car import structs
from opendbc.car.hyundai.values import HyundaiFlags
from opendbc.sunnypilot.car.hyundai.values import HyundaiFlagsSP
from openpilot.selfdrive.selfdrived.events import Events
from openpilot.sunnypilot.selfdrive.selfdrived.events import EventsSP
from openpilot.sunnypilot.mads.mads import ModularAssistiveDrivingSystem
from openpilot.common.test import OpenpilotTestCase

State = custom.ModularAssistiveDrivingSystem.ModularAssistiveDrivingSystemState
EventName = log.OnroadEvent.EventName
EventNameSP = custom.OnroadEventSP.EventName
ButtonType = structs.CarState.ButtonEvent.Type
SafetyModel = structs.CarParams.SafetyModel


def make_cs(available=True, enabled=False, v_ego=15.0, buttons=()):
  cs = structs.CarState()
  cs.vEgo = v_ego
  cs.cruiseState.available = available
  cs.cruiseState.enabled = enabled
  cs.buttonEvents = [structs.CarState.ButtonEvent(type=t, pressed=True) for t in buttons]
  return cs


def make_mads(mocker, non_scc=True, main_param=True):
  sd = mocker.MagicMock()
  sd.CP = structs.CarParams()
  sd.CP.brand = "hyundai"
  sd.CP.flags = (HyundaiFlags.CANFD | HyundaiFlags.CANFD_ALT_BUTTONS).value
  sd.CP_SP = structs.CarParamsSP()
  sd.CP_SP.flags = HyundaiFlagsSP.NON_SCC.value if non_scc else 0
  sd.params = mocker.MagicMock()
  sd.params.get_bool = mocker.MagicMock(side_effect=lambda k: {
    "Mads": True, "MadsMainCruiseAllowed": main_param,
    "DisengageOnAccelerator": False, "MadsUnifiedEngagementMode": True,
  }.get(k, False))
  sd.params.get = mocker.MagicMock(return_value=0)  # MadsSteeringMode: remain active
  sd.events = Events()
  sd.events_sp = EventsSP()
  sd.enabled = False
  sd.enabled_prev = False
  sd.initialized = True
  sd.CS_prev = make_cs()
  ps = mocker.MagicMock()
  ps.controlsAllowedLateral = True
  ps.safetyModel = SafetyModel.hyundaiCanfd
  sd.sm = {'pandaStates': [ps]}
  sd.state_machine = mocker.MagicMock()
  mads = ModularAssistiveDrivingSystem(sd)
  return mads, sd


def frame(mads, sd, cs):
  # car events as selfdrived/car_events.py produces them: main cruise off is a wrongCarMode user-disable
  if not cs.cruiseState.available:
    sd.events.add(EventName.wrongCarMode)
  mads.update(cs)
  sd.CS_prev = cs
  sd.events.clear()
  sd.events_sp.clear()
  return mads.state_machine.state


def press_lfa(mads, sd, available=True):
  return frame(mads, sd, make_cs(available=available, buttons=(ButtonType.lkas,)))


class TestMadsNonSccMainCruiseDecoupled(OpenpilotTestCase):
  def test_non_scc_flags(self, mocker):
    mads, _ = make_mads(mocker, non_scc=True, main_param=True)
    assert mads.no_main_cruise is True
    assert mads.main_enabled_toggle is False
    assert mads.allow_always is True  # LFA button works with main cruise off

  def test_main_toggle_param_ignored_on_read_params(self, mocker):
    mads, _ = make_mads(mocker, non_scc=True, main_param=True)
    mads.read_params()
    assert mads.main_enabled_toggle is False
    assert mads.no_main_cruise is True

  def test_other_hyundai_unchanged(self, mocker):
    mads, _ = make_mads(mocker, non_scc=False, main_param=True)
    assert mads.no_main_cruise is False
    assert mads.main_enabled_toggle is True
    mads.read_params()
    assert mads.main_enabled_toggle is True

  def test_other_brand_with_non_scc_flag_bit_unchanged(self, mocker):
    # the flag bit only means NON_SCC for hyundai
    mads, sd = make_mads(mocker, non_scc=False)
    sd.CP.brand = "toyota"
    sd.CP_SP.flags = HyundaiFlagsSP.NON_SCC.value
    mads = ModularAssistiveDrivingSystem(sd)
    assert mads.no_main_cruise is False
    assert mads.main_enabled_toggle is True

  def test_main_cruise_off_does_not_disengage_lateral(self, mocker):
    mads, sd = make_mads(mocker, non_scc=True)
    assert press_lfa(mads, sd) == State.enabled
    for _ in range(300):
      assert frame(mads, sd, make_cs(available=True)) == State.enabled
    # main cruise switched off (and stays off), then on again
    for _ in range(300):
      assert frame(mads, sd, make_cs(available=False)) == State.enabled
      assert mads.enabled and mads.active
    for _ in range(300):
      assert frame(mads, sd, make_cs(available=True)) == State.enabled

  def test_main_cruise_off_disengages_lateral_on_regular_hyundai(self, mocker):
    # sanity check that the test above is meaningful: regular cars still follow cruise main
    mads, sd = make_mads(mocker, non_scc=False)
    assert press_lfa(mads, sd) == State.enabled
    states = [frame(mads, sd, make_cs(available=False)) for _ in range(5)]
    assert states[-1] == State.disabled

  def test_main_cruise_on_does_not_engage_lateral(self, mocker):
    mads, sd = make_mads(mocker, non_scc=True, main_param=True)
    for _ in range(50):
      assert frame(mads, sd, make_cs(available=False)) == State.disabled
    for _ in range(300):  # rising edge of main cruise
      assert frame(mads, sd, make_cs(available=True)) == State.disabled
    assert not mads.enabled

  def test_main_cruise_on_engages_lateral_on_regular_hyundai(self, mocker):
    mads, sd = make_mads(mocker, non_scc=False, main_param=True)
    for _ in range(50):
      frame(mads, sd, make_cs(available=False))
    states = [frame(mads, sd, make_cs(available=True)) for _ in range(5)]
    assert states[-1] == State.enabled

  def test_lfa_button_engages_with_main_cruise_off(self, mocker):
    mads, sd = make_mads(mocker, non_scc=True)
    assert frame(mads, sd, make_cs(available=False)) == State.disabled
    assert press_lfa(mads, sd, available=False) == State.enabled
    assert frame(mads, sd, make_cs(available=False)) == State.enabled

  def test_lfa_button_toggles_lateral(self, mocker):
    mads, sd = make_mads(mocker, non_scc=True)
    for available in (True, False, True):
      assert press_lfa(mads, sd, available) == State.enabled
      for _ in range(10):
        assert frame(mads, sd, make_cs(available=available)) == State.enabled
      assert press_lfa(mads, sd, available) == State.disabled
      for _ in range(10):
        assert frame(mads, sd, make_cs(available=available)) == State.disabled

  def test_setting_cruise_engages_lateral(self, mocker):
    # engaging stock cruise (set button) raises pcmEnable. MADS unified engagement mode lets it enable lateral
    mads, sd = make_mads(mocker, non_scc=True)
    sd.events.add(EventName.pcmEnable)
    mads.update(make_cs(available=True, enabled=True, buttons=(ButtonType.setCruise,)))
    assert mads.state_machine.state == State.enabled

  def test_cruise_disengage_by_brake_or_gas_keeps_lateral(self, mocker):
    mads, sd = make_mads(mocker, non_scc=True)
    assert press_lfa(mads, sd) == State.enabled
    # stock cruise drops (enabled False) while main stays available, e.g. brake or gas override
    for _ in range(100):
      assert frame(mads, sd, make_cs(available=True, enabled=False)) == State.enabled

  def test_no_lateral_mismatch_with_main_cruise_toggling(self, mocker):
    # panda keeps lateral across cruise main changes on non-SCC, so sunnypilot must too
    mads, sd = make_mads(mocker, non_scc=True)
    press_lfa(mads, sd)
    for i in range(1000):
      frame(mads, sd, make_cs(available=(i // 50) % 2 == 0))
      assert mads.active
      assert mads.lateral_mismatch_counter == 0
    assert not sd.events_sp.has(EventNameSP.controlsMismatchLateral)
