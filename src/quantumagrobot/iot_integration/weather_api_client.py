"""
Cliente API del clima para pronóstico meteorológico.

Integra OpenWeatherMap para obtener pronósticos que influyen en
la predicción de propagación y programación de tratamientos.

Autor: Diego Eduardo Martinez Cruz
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import datetime

import numpy as np
from numpy.typing import NDArray
from loguru import logger


@dataclass
class WeatherForecast:
    """Pronóstico meteorológico."""
    date: datetime
    temp_max_c: float
    temp_min_c: float
    humidity_pct: float
    precipitation_mm: float
    wind_speed_ms: float
    cloud_cover_pct: float
    uv_index: float
    disease_risk_factor: float   # 0-1 (basado en humedad+temp)


class WeatherAPIClient:
    """
    Cliente de API meteorológica para decisiones agrícolas.

    Las condiciones climáticas influyen directamente en la propagación:
    - Alta humedad + temperatura moderada → alto riesgo fúngico
    - Lluvia → dispersión de esporas
    - Viento → propagación aérea

    Example:
        >>> client = WeatherAPIClient()
        >>> forecast = client.get_forecast(lat=20.5, lon=-103.3, days=7)
        >>> for day in forecast:
        ...     print(f"{day.date}: riesgo={day.disease_risk_factor:.2f}")
    """

    def __init__(self, api_key: str | None = None) -> None:
        self._api_key = api_key or os.getenv("OPENWEATHER_API_KEY", "")
        logger.info("WeatherAPIClient inicializado")

    def get_forecast(
        self, lat: float, lon: float, days: int = 7
    ) -> list[WeatherForecast]:
        """
        Obtiene pronóstico para los próximos días.

        En producción llama a la API real; en desarrollo genera datos sintéticos.
        """
        if self._api_key:
            return self._fetch_real(lat, lon, days)
        return self._generate_synthetic(days)

    def _fetch_real(self, lat: float, lon: float, days: int) -> list[WeatherForecast]:
        """Fetch desde OpenWeatherMap API."""
        try:
            import httpx
            url = f"https://api.openweathermap.org/data/2.5/forecast"
            params = {"lat": lat, "lon": lon, "appid": self._api_key, "units": "metric"}
            resp = httpx.get(url, params=params, timeout=10)
            resp.raise_for_status()
            data = resp.json()
            return self._parse_response(data, days)
        except Exception as exc:
            logger.warning("API clima falló: {}. Usando datos sintéticos.", exc)
            return self._generate_synthetic(days)

    def _parse_response(self, data: dict, days: int) -> list[WeatherForecast]:
        """Parsea respuesta de OpenWeatherMap."""
        forecasts = []
        for item in data.get("list", [])[:days * 8:8]:
            temp = item.get("main", {})
            wind = item.get("wind", {})
            clouds = item.get("clouds", {})
            rain = item.get("rain", {}).get("3h", 0)
            humidity = temp.get("humidity", 50)
            temp_c = temp.get("temp", 25)
            risk = self._calculate_disease_risk(temp_c, humidity, rain)
            forecasts.append(WeatherForecast(
                date=datetime.fromtimestamp(item["dt"]),
                temp_max_c=temp.get("temp_max", 30),
                temp_min_c=temp.get("temp_min", 18),
                humidity_pct=humidity,
                precipitation_mm=rain,
                wind_speed_ms=wind.get("speed", 3),
                cloud_cover_pct=clouds.get("all", 50),
                uv_index=5.0,
                disease_risk_factor=risk,
            ))
        return forecasts

    def _generate_synthetic(self, days: int) -> list[WeatherForecast]:
        """Genera pronóstico sintético para desarrollo."""
        rng = np.random.default_rng(42)
        forecasts = []
        base_date = datetime.now()
        for d in range(days):
            temp_max = float(rng.uniform(25, 35))
            temp_min = float(rng.uniform(15, 22))
            humidity = float(rng.uniform(40, 90))
            precip = float(rng.exponential(2.0))
            wind = float(rng.uniform(1, 10))
            risk = self._calculate_disease_risk((temp_max + temp_min) / 2, humidity, precip)
            forecasts.append(WeatherForecast(
                date=datetime(base_date.year, base_date.month, base_date.day + d) if d == 0 else base_date,
                temp_max_c=temp_max,
                temp_min_c=temp_min,
                humidity_pct=humidity,
                precipitation_mm=precip,
                wind_speed_ms=wind,
                cloud_cover_pct=float(rng.uniform(10, 80)),
                uv_index=float(rng.uniform(3, 11)),
                disease_risk_factor=risk,
            ))
        return forecasts

    @staticmethod
    def _calculate_disease_risk(temp_c: float, humidity: float, precip: float) -> float:
        """Calcula factor de riesgo de enfermedad basado en clima."""
        # Riesgo fúngico: alta humedad (>70%) + temp 20-30°C + lluvia
        temp_factor = 1.0 - abs(temp_c - 25) / 15  # Óptimo en 25°C
        humidity_factor = max(0, (humidity - 50)) / 50
        rain_factor = min(1, precip / 10)
        risk = 0.4 * temp_factor + 0.4 * humidity_factor + 0.2 * rain_factor
        return float(np.clip(risk, 0, 1))

    def get_risk_array(self, lat: float, lon: float, days: int = 14) -> NDArray[np.float32]:
        """Retorna array de riesgo diario para módulo de predicción."""
        forecast = self.get_forecast(lat, lon, days)
        return np.array([f.disease_risk_factor for f in forecast], dtype=np.float32)
