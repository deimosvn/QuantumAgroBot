"""
Tests del módulo de control de drones.
"""

import numpy as np
import pytest

from quantumagrobot.drone_control.flight_planner import FlightPlanner
from quantumagrobot.drone_control.mission_executor import MissionExecutor
from quantumagrobot.drone_control.safety_monitor import SafetyMonitor


class TestFlightPlanner:
    """Tests para FlightPlanner."""

    def test_initialization(self):
        planner = FlightPlanner()
        assert planner is not None

    def test_generate_survey_pattern(self, sample_field_polygon):
        planner = FlightPlanner()
        waypoints = planner.generate_survey_pattern(
            polygon=sample_field_polygon,
            altitude_m=30.0,
            overlap_pct=75,
        )
        assert isinstance(waypoints, list)
        assert len(waypoints) > 0
        for wp in waypoints:
            assert "lat" in wp
            assert "lon" in wp
            assert "alt" in wp
            assert wp["alt"] == 30.0

    def test_estimate_flight_time(self, sample_field_polygon):
        planner = FlightPlanner()
        waypoints = planner.generate_survey_pattern(
            polygon=sample_field_polygon,
            altitude_m=30.0,
        )
        time_min = planner.estimate_flight_time(waypoints, speed_ms=5.0)
        assert time_min > 0

    def test_battery_feasibility(self, sample_field_polygon):
        planner = FlightPlanner()
        waypoints = planner.generate_survey_pattern(
            polygon=sample_field_polygon,
            altitude_m=30.0,
        )
        feasible = planner.check_battery_feasibility(
            waypoints=waypoints,
            battery_capacity_wh=547,
            speed_ms=5.0,
        )
        assert isinstance(feasible, bool)

    def test_altitude_validation(self):
        planner = FlightPlanner()
        assert planner.validate_altitude(30.0)
        assert planner.validate_altitude(120.0)
        assert not planner.validate_altitude(500.0)  # Demasiado alto


class TestMissionExecutor:
    """Tests para MissionExecutor."""

    def test_initialization(self):
        executor = MissionExecutor(simulate=True)
        assert executor is not None
        assert executor.status == "idle"

    def test_preflight_check(self):
        executor = MissionExecutor(simulate=True)
        result = executor.preflight_check()
        assert isinstance(result, dict)
        assert "battery_ok" in result
        assert "gps_ok" in result
        assert "sensors_ok" in result

    def test_execute_scan(self, sample_field_polygon):
        executor = MissionExecutor(simulate=True)
        planner = FlightPlanner()
        waypoints = planner.generate_survey_pattern(
            polygon=sample_field_polygon,
            altitude_m=30.0,
        )
        result = executor.execute_scan(waypoints[:3])  # Solo 3 waypoints
        assert result["status"] in ("completed", "simulated")
        assert "captures" in result
        assert result["captures"] > 0

    def test_abort_mission(self):
        executor = MissionExecutor(simulate=True)
        executor.abort()
        assert executor.status == "aborted"


class TestSafetyMonitor:
    """Tests para SafetyMonitor."""

    def test_initialization(self):
        monitor = SafetyMonitor()
        assert monitor is not None

    def test_preflight_pass(self):
        monitor = SafetyMonitor()
        telemetry = {
            "battery_pct": 95,
            "gps_fix": True,
            "satellites": 12,
            "wind_speed_ms": 3.0,
            "temperature_c": 25.0,
        }
        result = monitor.preflight_check(telemetry)
        assert result["safe_to_fly"]

    def test_preflight_low_battery(self):
        monitor = SafetyMonitor()
        telemetry = {
            "battery_pct": 15,
            "gps_fix": True,
            "satellites": 12,
            "wind_speed_ms": 3.0,
            "temperature_c": 25.0,
        }
        result = monitor.preflight_check(telemetry)
        assert not result["safe_to_fly"]
        assert "battery" in str(result["warnings"]).lower()

    def test_preflight_high_wind(self):
        monitor = SafetyMonitor()
        telemetry = {
            "battery_pct": 90,
            "gps_fix": True,
            "satellites": 12,
            "wind_speed_ms": 15.0,
            "temperature_c": 25.0,
        }
        result = monitor.preflight_check(telemetry)
        assert not result["safe_to_fly"]

    def test_continuous_monitoring(self):
        monitor = SafetyMonitor()
        # Monitoreo continuo OK
        status = monitor.check_inflight(
            battery_pct=60,
            altitude_m=30.0,
            distance_home_m=200,
        )
        assert status["continue_mission"]

    def test_return_to_home_trigger(self):
        monitor = SafetyMonitor()
        status = monitor.check_inflight(
            battery_pct=18,
            altitude_m=30.0,
            distance_home_m=500,
        )
        assert not status["continue_mission"]
        assert status["action"] == "return_to_home"

    def test_geofence(self):
        monitor = SafetyMonitor(max_distance_m=1000)
        status = monitor.check_inflight(
            battery_pct=80,
            altitude_m=30.0,
            distance_home_m=1500,
        )
        assert not status["continue_mission"]
