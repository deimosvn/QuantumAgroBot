"""
Configuración centralizada de logging con Loguru.

Autor: Diego Eduardo Martinez Cruz
"""

from __future__ import annotations

import sys
from pathlib import Path

from loguru import logger


def setup_logger(
    level: str = "INFO",
    log_dir: str = "logs",
    rotation: str = "10 MB",
    retention: str = "30 days",
) -> None:
    """
    Configura el sistema de logging de QuantumAgroBot.

    Args:
        level: Nivel mínimo de log.
        log_dir: Directorio de archivos de log.
        rotation: Política de rotación.
        retention: Política de retención.
    """
    # Remover handlers por defecto
    logger.remove()

    # Formato
    fmt = (
        "<green>{time:YYYY-MM-DD HH:mm:ss.SSS}</green> | "
        "<level>{level: <8}</level> | "
        "<cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - "
        "<level>{message}</level>"
    )

    # Console handler
    logger.add(sys.stderr, format=fmt, level=level, colorize=True)

    # File handler
    log_path = Path(log_dir)
    log_path.mkdir(parents=True, exist_ok=True)

    logger.add(
        str(log_path / "quantumagrobot_{time:YYYY-MM-DD}.log"),
        format=fmt,
        level=level,
        rotation=rotation,
        retention=retention,
        compression="zip",
        enqueue=True,
    )

    # Error-only file
    logger.add(
        str(log_path / "errors_{time:YYYY-MM-DD}.log"),
        format=fmt,
        level="ERROR",
        rotation=rotation,
        retention=retention,
    )

    logger.info("Logger configurado: level={} dir={}", level, log_dir)
