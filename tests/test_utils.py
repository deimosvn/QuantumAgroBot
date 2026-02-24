"""
Tests del módulo de utilidades.
"""

import numpy as np
import pytest

from quantumagrobot.utils.validators import (
    validate_image,
    validate_coordinates,
    validate_battery,
    validate_altitude,
)
from quantumagrobot.utils.database import Database, ScanRecord, TreatmentRecord


class TestValidators:
    """Tests para validadores."""

    def test_validate_image_rgb(self, sample_rgb_image):
        assert validate_image(sample_rgb_image, channels=3)

    def test_validate_image_multispectral(self, sample_multispectral_image):
        assert validate_image(sample_multispectral_image, channels=5)

    def test_validate_image_thermal(self, sample_thermal_image):
        assert validate_image(sample_thermal_image, channels=1)

    def test_validate_image_none(self):
        assert not validate_image(None)

    def test_validate_image_empty(self):
        assert not validate_image(np.array([]))

    def test_validate_image_wrong_type(self):
        assert not validate_image("not_an_image")

    def test_validate_coordinates_valid(self):
        assert validate_coordinates(20.5, -103.3)
        assert validate_coordinates(0.0, 0.0)
        assert validate_coordinates(-90.0, 180.0)

    def test_validate_coordinates_invalid(self):
        assert not validate_coordinates(91.0, 0.0)
        assert not validate_coordinates(0.0, 181.0)
        assert not validate_coordinates(-91.0, -181.0)

    def test_validate_battery_ok(self):
        assert validate_battery(50)
        assert validate_battery(100)

    def test_validate_battery_low(self):
        assert not validate_battery(15)
        assert not validate_battery(0)

    def test_validate_battery_custom_threshold(self):
        assert validate_battery(25, min_pct=20)
        assert not validate_battery(15, min_pct=20)

    def test_validate_altitude_ok(self):
        assert validate_altitude(30.0)
        assert validate_altitude(100.0)

    def test_validate_altitude_too_high(self):
        assert not validate_altitude(200.0)

    def test_validate_altitude_negative(self):
        assert not validate_altitude(-5.0)


class TestDatabase:
    """Tests para la base de datos (SQLite en memoria)."""

    def test_initialization(self, tmp_path):
        db_path = tmp_path / "test.db"
        db = Database(f"sqlite:///{db_path}")
        assert db is not None

    def test_add_scan_record(self, tmp_path):
        db_path = tmp_path / "test.db"
        db = Database(f"sqlite:///{db_path}")
        record = db.add_scan(
            field_id="CAMPO-001",
            latitude=20.5,
            longitude=-103.3,
            risk_level="medio",
            ndvi_mean=0.65,
            disease_detected="tizón_tardío",
        )
        assert record.id is not None
        assert record.field_id == "CAMPO-001"

    def test_get_scans_by_field(self, tmp_path):
        db_path = tmp_path / "test.db"
        db = Database(f"sqlite:///{db_path}")
        db.add_scan("CAMPO-001", 20.5, -103.3, "bajo", 0.8, None)
        db.add_scan("CAMPO-001", 20.5, -103.3, "medio", 0.6, "roya")
        db.add_scan("CAMPO-002", 20.6, -103.4, "alto", 0.4, "tizón")
        scans = db.get_scans_by_field("CAMPO-001")
        assert len(scans) == 2

    def test_add_treatment(self, tmp_path):
        db_path = tmp_path / "test.db"
        db = Database(f"sqlite:///{db_path}")
        treatment = db.add_treatment(
            field_id="CAMPO-001",
            disease="tizón_tardío",
            product="Mancozeb 80WP",
            dosage_l_ha=2.5,
            area_ha=10.0,
        )
        assert treatment.id is not None
        assert treatment.product == "Mancozeb 80WP"

    def test_get_recent_scans(self, tmp_path):
        db_path = tmp_path / "test.db"
        db = Database(f"sqlite:///{db_path}")
        for i in range(5):
            db.add_scan(f"CAMPO-{i:03d}", 20.5, -103.3, "bajo", 0.8, None)
        recent = db.get_recent_scans(limit=3)
        assert len(recent) == 3
