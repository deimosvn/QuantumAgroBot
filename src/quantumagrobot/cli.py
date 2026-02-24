"""CLI principal de QuantumAgroBot."""

from __future__ import annotations

import click
from rich.console import Console

console = Console()


@click.group()
@click.version_option(package_name="quantumagrobot")
def main() -> None:
    """QuantumAgroBot — Detección predictiva de enfermedades en cultivos."""


@main.command()
@click.option("--field-id", required=True, help="Identificador del campo agrícola.")
@click.option("--altitude", default=30.0, help="Altitud de vuelo en metros.")
def scan(field_id: str, altitude: float) -> None:
    """Inicia un escaneo completo del campo."""
    console.print(f"[bold green]Iniciando escaneo del campo:[/] {field_id} a {altitude}m")
    console.print("[yellow]Preparando sensores multispectrales...[/]")
    # Orquestación completa se delega a MissionExecutor
    from quantumagrobot.drone_control.mission_executor import MissionExecutor

    executor = MissionExecutor()
    executor.execute_scan(field_id=field_id, altitude_m=altitude)


@main.command()
@click.option("--field-id", required=True)
def analyze(field_id: str) -> None:
    """Analiza imágenes capturadas y genera diagnóstico."""
    console.print(f"[bold cyan]Analizando campo:[/] {field_id}")
    from quantumagrobot.analytics.prediction_engine import PredictionEngine

    engine = PredictionEngine()
    report = engine.generate_report(field_id)
    console.print(report)


@main.command()
@click.option("--field-id", required=True)
def optimize(field_id: str) -> None:
    """Optimiza rutas de tratamiento con QAOA."""
    console.print(f"[bold magenta]Optimizando rutas cuánticas para:[/] {field_id}")
    from quantumagrobot.quantum.qaoa_routing import QAOARouter

    router = QAOARouter()
    result = router.optimize_route(field_id)
    console.print(f"[green]Mejora en ruta: {result.improvement_pct:.1f}%[/]")


@main.command()
def dashboard() -> None:
    """Lanza el dashboard web interactivo."""
    console.print("[bold blue]Iniciando dashboard en http://localhost:8050[/]")
    from quantumagrobot.ui.dashboard import launch_dashboard

    launch_dashboard()


if __name__ == "__main__":
    main()
