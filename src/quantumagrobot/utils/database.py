"""
Base de datos con SQLAlchemy para persistencia de datos.

Autor: Diego Eduardo Martinez Cruz
"""

from __future__ import annotations

from datetime import datetime

from sqlalchemy import Column, DateTime, Float, Integer, String, Text, create_engine
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker
from loguru import logger


class Base(DeclarativeBase):
    pass


class ScanRecord(Base):
    """Registro de escaneo de campo."""
    __tablename__ = "scan_records"
    id = Column(Integer, primary_key=True, autoincrement=True)
    field_id = Column(String(100), nullable=False, index=True)
    timestamp = Column(DateTime, default=datetime.utcnow)
    altitude_m = Column(Float)
    captures_count = Column(Integer)
    ndvi_mean = Column(Float)
    health_score = Column(Float)
    disease_detected = Column(String(200))
    severity = Column(String(50))
    affected_area_pct = Column(Float)
    notes = Column(Text)


class TreatmentRecord(Base):
    """Registro de tratamiento aplicado."""
    __tablename__ = "treatment_records"
    id = Column(Integer, primary_key=True, autoincrement=True)
    field_id = Column(String(100), nullable=False, index=True)
    zone_id = Column(String(100))
    timestamp = Column(DateTime, default=datetime.utcnow)
    product = Column(String(200))
    dosage_l_ha = Column(Float)
    area_ha = Column(Float)
    cost_usd = Column(Float)
    efficacy_pct = Column(Float)


class Database:
    """
    Gestor de base de datos para QuantumAgroBot.

    Example:
        >>> db = Database("sqlite:///quantumagrobot.db")
        >>> db.create_tables()
        >>> db.add_scan_record(field_id="campo_01", health_score=85.0)
    """

    def __init__(self, url: str = "sqlite:///quantumagrobot.db") -> None:
        self._engine = create_engine(url, echo=False)
        self._session_factory = sessionmaker(bind=self._engine)
        logger.info("Database conectada: {}", url.split("@")[-1] if "@" in url else url)

    def create_tables(self) -> None:
        """Crea todas las tablas."""
        Base.metadata.create_all(self._engine)
        logger.info("Tablas creadas exitosamente")

    def get_session(self) -> Session:
        return self._session_factory()

    def add_scan_record(self, **kwargs) -> ScanRecord:
        """Agrega registro de escaneo."""
        record = ScanRecord(**kwargs)
        with self.get_session() as session:
            session.add(record)
            session.commit()
            session.refresh(record)
        return record
