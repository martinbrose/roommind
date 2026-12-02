"""A command that failed or does not show on the device is not sent again every cycle (#626).

Homematic IP valves behind a CCU: when the radio duty cycle (1 % on 868 MHz) is used up the
integration rolls a ``set_hvac_mode(off)`` back (setpoint 4.5 -> 5.0 °C, mode unchanged) or the
call times out. Sent again every 30 s cycle, each attempt uses more of the budget the CCU needs
to recover. The wait between attempts of the same command now doubles up to a cap.
"""

from __future__ import annotations

import logging
from unittest.mock import MagicMock

import pytest

from custom_components.roommind.const import COMMAND_RETRY_BASE_SECONDS, COMMAND_RETRY_MAX_SECONDS, TargetTemps
from custom_components.roommind.control.mpc_controller import (
    _CALL_HELD,
    _CALL_SENT,
    MPCController,
    _attempts,
    _signature,
    async_idle_device,
    async_turn_off_climate,
    clear_command_cache,
)
from custom_components.roommind.control.thermal_model import RoomModelManager

from .conftest import build_hass, make_room

EID = "climate.living_trv"
CYCLE = 30


def _valve(hass, *, state="heat", temperature=5.0, modes=("auto", "heat", "off")):
    """A Homematic-like TRV whose HA state the test controls."""
    valve = MagicMock()
    valve.state = state
    valve.attributes = {
        "hvac_modes": list(modes),
        "min_temp": 5.0,
        "max_temp": 30.5,
        "temperature": temperature,
        "hvac_action": "idle",
    }
    hass.states.get = MagicMock(side_effect=lambda eid: valve if eid == EID else None)
    return valve


def _sends(hass, service=None):
    return [
        (c[0][1], {k: v for k, v in c[0][2].items() if k != "entity_id"})
        for c in hass.services.async_call.call_args_list
        if service is None or c[0][1] == service
    ]


def _ctrl(hass):
    return MPCController(
        hass, make_room(), model_manager=RoomModelManager(), outdoor_temp=5.0, settings={}, has_external_sensor=True
    )


async def _cycles(hass, retry_clock, seconds, action):
    """Run *action* once per 30 s cycle for *seconds*; the times (from the start) of each off sent."""
    start = retry_clock["now"]
    times = []
    for _ in range(seconds // CYCLE):
        before = len(_sends(hass, "set_hvac_mode"))
        await action()
        if len(_sends(hass, "set_hvac_mode")) > before:
            times.append(retry_clock["now"] - start)
        retry_clock["now"] += CYCLE
    return times


@pytest.mark.asyncio
async def test_rolled_back_off_is_sent_with_growing_waits(retry_clock):
    """The integration takes the call but rolls it back: not 240 sends in two hours, but a handful."""
    hass = build_hass()
    _valve(hass)  # never shows "off": every off is rolled back to heat at 5.0 °C

    times = await _cycles(hass, retry_clock, 2 * 3600, lambda: async_turn_off_climate(hass, EID, area_id="living"))

    assert times == [0, 60, 180, 420, 900, 1860, 3660, 5460]
    gaps = [b - a for a, b in zip(times, times[1:], strict=False)]
    assert max(gaps) == COMMAND_RETRY_MAX_SECONDS


@pytest.mark.asyncio
async def test_failing_off_is_sent_with_growing_waits(retry_clock, caplog):
    """The call raises or times out (CCU out of duty cycle): same schedule, one warning per attempt."""
    hass = build_hass()
    _valve(hass)
    hass.services.async_call.side_effect = TimeoutError("no answer from the device within 30 s")

    with caplog.at_level(logging.WARNING):
        times = await _cycles(hass, retry_clock, 3600, lambda: async_turn_off_climate(hass, EID, area_id="living"))

    assert times == [0, 60, 180, 420, 900, 1860]
    assert caplog.text.count("climate.set_hvac_mode(off) failed") == len(times)


@pytest.mark.asyncio
async def test_off_that_shows_ends_the_wait(retry_clock, caplog):
    """Once the device shows off the retry is over: the next off after a heating run goes out at once."""
    hass = build_hass()
    valve = _valve(hass)
    await async_turn_off_climate(hass, EID, area_id="living")
    retry_clock["now"] += CYCLE
    await async_turn_off_climate(hass, EID, area_id="living")  # held: not shown yet
    retry_clock["now"] += CYCLE
    with caplog.at_level(logging.INFO):
        await async_turn_off_climate(hass, EID, area_id="living")  # second send
    assert "sent again (send 2" in caplog.text
    assert len(_sends(hass, "set_hvac_mode")) == 2

    valve.state = "off"
    retry_clock["now"] += CYCLE
    with caplog.at_level(logging.INFO):
        await async_turn_off_climate(hass, EID, area_id="living")
    assert "shows climate.set_hvac_mode(hvac_mode=off) after 2 sends" in caplog.text
    assert (EID, "set_hvac_mode") not in _attempts

    valve.state = "heat"  # a heating run
    retry_clock["now"] += CYCLE
    await async_turn_off_climate(hass, EID, area_id="living")
    assert len(_sends(hass, "set_hvac_mode")) == 3


@pytest.mark.asyncio
async def test_another_command_after_a_delivered_one_goes_out_at_once(retry_clock):
    hass = build_hass()
    _valve(hass, temperature=18.0)
    ctrl = _ctrl(hass)
    assert await ctrl._call("set_temperature", {"entity_id": EID, "temperature": 21.0}) == _CALL_SENT
    assert await ctrl._call("set_temperature", {"entity_id": EID, "temperature": 21.0}) == _CALL_HELD
    assert await ctrl._call("set_temperature", {"entity_id": EID, "temperature": 22.0}) == _CALL_SENT
    assert _attempts[(EID, "set_temperature")].strikes == 1


@pytest.mark.asyncio
async def test_after_a_failure_a_recomputed_setpoint_waits_too(retry_clock):
    """A proportional setpoint differs every cycle (#317): the device did not answer, so any value waits."""
    hass = build_hass()
    _valve(hass, temperature=18.0)
    ctrl = _ctrl(hass)
    hass.services.async_call.side_effect = TimeoutError
    await ctrl._call("set_temperature", {"entity_id": EID, "temperature": 21.0})
    retry_clock["now"] += CYCLE
    assert await ctrl._call("set_temperature", {"entity_id": EID, "temperature": 23.4}) == _CALL_HELD
    retry_clock["now"] += CYCLE
    await ctrl._call("set_temperature", {"entity_id": EID, "temperature": 19.2})
    assert hass.services.async_call.call_count == 2
    assert _attempts[(EID, "set_temperature")].strikes == 2

    # The device answers again with another value: a new start
    hass.services.async_call.side_effect = None
    retry_clock["now"] += 2 * COMMAND_RETRY_BASE_SECONDS
    await ctrl._call("set_temperature", {"entity_id": EID, "temperature": 20.0})
    assert _attempts[(EID, "set_temperature")].strikes == 1


@pytest.mark.asyncio
async def test_failure_after_a_delivered_other_command_is_a_first_strike(retry_clock):
    hass = build_hass()
    _valve(hass, temperature=18.0)
    ctrl = _ctrl(hass)
    await ctrl._call("set_temperature", {"entity_id": EID, "temperature": 21.0})
    hass.services.async_call.side_effect = TimeoutError
    await ctrl._call("set_temperature", {"entity_id": EID, "temperature": 22.0})
    attempt = _attempts[(EID, "set_temperature")]
    assert (attempt.strikes, attempt.failed) == (1, True)


@pytest.mark.asyncio
async def test_wait_is_capped(retry_clock):
    hass = build_hass()
    _valve(hass)
    hass.services.async_call.side_effect = TimeoutError
    for _ in range(12):
        retry_clock["now"] = _attempts[(EID, "set_hvac_mode")].retry_at if _attempts else retry_clock["now"]
        await async_turn_off_climate(hass, EID, area_id="living")
    attempt = _attempts[(EID, "set_hvac_mode")]
    assert attempt.strikes == 12
    assert attempt.retry_at - retry_clock["now"] == COMMAND_RETRY_MAX_SECONDS


@pytest.mark.asyncio
async def test_old_record_starts_over(retry_clock):
    """Long after its retry time a send is a new story, not strike n+1."""
    hass = build_hass()
    _valve(hass)
    await async_turn_off_climate(hass, EID, area_id="living")
    retry_clock["now"] += COMMAND_RETRY_BASE_SECONDS + COMMAND_RETRY_MAX_SECONDS
    await async_turn_off_climate(hass, EID, area_id="living")
    assert _attempts[(EID, "set_hvac_mode")].strikes == 1


@pytest.mark.asyncio
async def test_shown_other_value_ends_a_delivered_record_but_not_a_failed_one(retry_clock):
    hass = build_hass()
    valve = _valve(hass, temperature=18.0)
    ctrl = _ctrl(hass)
    await ctrl._call("set_temperature", {"entity_id": EID, "temperature": 21.0})
    valve.attributes["temperature"] = 19.0
    await ctrl._call("set_temperature", {"entity_id": EID, "temperature": 19.0})  # wanted and shown
    assert (EID, "set_temperature") not in _attempts

    hass.services.async_call.side_effect = TimeoutError
    await ctrl._call("set_temperature", {"entity_id": EID, "temperature": 21.0})
    await ctrl._call("set_temperature", {"entity_id": EID, "temperature": 19.0})  # an old value, shown
    assert _attempts[(EID, "set_temperature")].failed


@pytest.mark.asyncio
@pytest.mark.parametrize("state_name", ["unavailable", "unknown"])
async def test_device_without_state_keeps_the_cache_rules_but_failures_wait(retry_clock, state_name):
    """No usable state: a delivered send is never seen to take, so only failures are held (#416 cache)."""
    hass = build_hass()
    _valve(hass, state=state_name, temperature=None)
    await async_turn_off_climate(hass, EID, area_id="living")
    assert (EID, "set_hvac_mode") not in _attempts

    hass2 = build_hass()
    _valve(hass2, state=state_name, temperature=None)
    hass2.services.async_call.side_effect = TimeoutError
    clear_command_cache()
    await async_turn_off_climate(hass2, EID, area_id="living")
    retry_clock["now"] += CYCLE
    await async_turn_off_climate(hass2, EID, area_id="living")
    assert len(_sends(hass2, "set_hvac_mode")) == 1


@pytest.mark.asyncio
async def test_low_setpoint_idle_waits_after_a_failure(retry_clock):
    """The workaround from #626 ("When idle: Low setpoint") gets the same backoff."""
    hass = build_hass()
    _valve(hass, temperature=21.0)
    devices = [{"entity_id": EID, "type": "trv", "role": "auto", "idle_action": "low"}]
    hass.services.async_call.side_effect = TimeoutError
    for _ in range(4):
        await async_idle_device(hass, EID, devices, area_id="living")
        retry_clock["now"] += CYCLE
    assert _sends(hass) == [("set_temperature", {"temperature": 5.0})] * 2


@pytest.mark.asyncio
async def test_off_fallback_for_heat_only_devices_waits(retry_clock):
    """A TRV without "off" gets min_temp instead; a min_temp it does not show waits like an off."""
    hass = build_hass()
    _valve(hass, temperature=21.0, modes=("heat",))
    for _ in range(4):
        await async_turn_off_climate(hass, EID, area_id="living")
        retry_clock["now"] += CYCLE
    assert _sends(hass) == [("set_temperature", {"temperature": 5.0})] * 2

    hass.services.async_call.side_effect = TimeoutError
    retry_clock["now"] += COMMAND_RETRY_MAX_SECONDS
    await async_turn_off_climate(hass, EID, area_id="living")
    assert _attempts[(EID, "set_temperature")].failed


@pytest.mark.asyncio
async def test_heat_only_range_device_showing_the_fallback_ends_the_wait(retry_clock):
    hass = build_hass()
    valve = _valve(hass, temperature=None, modes=("heat",))
    valve.attributes.update(target_temp_low=21.0, target_temp_high=25.0)
    await async_turn_off_climate(hass, EID, area_id="living")
    assert (EID, "set_temperature") in _attempts
    valve.attributes.update(target_temp_low=5.0, target_temp_high=5.0)
    await async_turn_off_climate(hass, EID, area_id="living")
    assert (EID, "set_temperature") not in _attempts


@pytest.mark.asyncio
async def test_ac_setback_waits_and_ends_when_shown(retry_clock):
    hass = build_hass()
    ac = _valve(hass, temperature=21.0, modes=("off", "heat", "cool"))
    devices = [{"entity_id": EID, "type": "ac", "role": "auto", "idle_action": "setback"}]
    targets = TargetTemps(heat=21.0, cool=25.0)
    assert await async_idle_device(hass, EID, devices, area_id="living", targets=targets)
    retry_clock["now"] += CYCLE
    assert not await async_idle_device(hass, EID, devices, area_id="living", targets=targets)  # held
    assert len(_sends(hass)) == 1

    setback = _sends(hass)[0][1]["temperature"]
    ac.attributes["temperature"] = setback
    assert await async_idle_device(hass, EID, devices, area_id="living", targets=targets)
    assert (EID, "set_temperature") not in _attempts

    ac.attributes["temperature"] = 21.0
    hass.services.async_call.side_effect = TimeoutError
    assert not await async_idle_device(hass, EID, devices, area_id="living", targets=targets)
    assert _attempts[(EID, "set_temperature")].failed


@pytest.mark.asyncio
async def test_ac_fan_only_waits_and_ends_when_shown(retry_clock):
    hass = build_hass()
    ac = _valve(hass, state="cool", modes=("off", "cool", "fan_only"))
    devices = [{"entity_id": EID, "type": "ac", "role": "auto", "idle_action": "fan_only", "idle_fan_mode": ""}]
    await async_idle_device(hass, EID, devices, area_id="living")
    retry_clock["now"] += CYCLE
    await async_idle_device(hass, EID, devices, area_id="living")
    assert _sends(hass) == [("set_hvac_mode", {"hvac_mode": "fan_only"})]

    ac.state = "fan_only"
    await async_idle_device(hass, EID, devices, area_id="living")
    assert (EID, "set_hvac_mode") not in _attempts

    ac.state = "cool"
    hass.services.async_call.side_effect = TimeoutError
    await async_idle_device(hass, EID, devices, area_id="living")
    assert _attempts[(EID, "set_hvac_mode")].failed


def test_signature_ignores_the_entity_and_rounds_setpoints():
    assert _signature({"entity_id": "a", "temperature": 21.04}) == _signature({"entity_id": "b", "temperature": 21.0})
    assert _signature({"temperature": 21.0}) != _signature({"temperature": 21.1})
    assert _signature({"hvac_mode": "off", "flag": True, "x": None, "y": [1]}) == frozenset(
        {("hvac_mode", "off"), ("flag", True), ("x", None), ("y", "[1]")}
    )
