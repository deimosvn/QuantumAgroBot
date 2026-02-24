#!/usr/bin/env python3
"""
Script de despliegue para QuantumAgroBot.

Configura el entorno, valida dependencias y prepara el sistema
para operación en campo con dron DJI Matrice 300 RTK.

Autor: Diego Eduardo Martinez Cruz
Proyecto: InnovatecNMT 2026
"""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def check_python_version():
    """Verificar versión de Python >= 3.10."""
    v = sys.version_info
    if v.major < 3 or (v.major == 3 and v.minor < 10):
        print(f"❌ Python 3.10+ requerido. Actual: {v.major}.{v.minor}.{v.micro}")
        sys.exit(1)
    print(f"✅ Python {v.major}.{v.minor}.{v.micro}")


def check_dependencies():
    """Verificar dependencias críticas."""
    deps = [
        ("numpy", "numpy"),
        ("cv2", "opencv-python"),
        ("torch", "torch"),
        ("qiskit", "qiskit"),
        ("dash", "dash"),
        ("sqlalchemy", "sqlalchemy"),
        ("loguru", "loguru"),
        ("click", "click"),
    ]
    missing = []
    for module, package in deps:
        try:
            __import__(module)
            print(f"  ✅ {package}")
        except ImportError:
            print(f"  ❌ {package} — no instalado")
            missing.append(package)
    return missing


def check_gpu():
    """Verificar disponibilidad de GPU."""
    try:
        import torch
        if torch.cuda.is_available():
            name = torch.cuda.get_device_name(0)
            print(f"✅ GPU disponible: {name}")
            return True
        print("⚠️  Sin GPU CUDA — se usará CPU")
        return False
    except ImportError:
        print("⚠️  PyTorch no instalado — no se puede verificar GPU")
        return False


def create_directories():
    """Crear directorios necesarios."""
    dirs = [
        ROOT / "models",
        ROOT / "data" / "captures",
        ROOT / "data" / "reports",
        ROOT / "logs",
        ROOT / "output" / "maps",
    ]
    for d in dirs:
        d.mkdir(parents=True, exist_ok=True)
        print(f"  📁 {d.relative_to(ROOT)}")


def setup_database():
    """Inicializar base de datos."""
    try:
        from quantumagrobot.utils.database import Database
        db_path = ROOT / "data" / "quantumagrobot.db"
        db = Database(f"sqlite:///{db_path}")
        print(f"✅ Base de datos inicializada: {db_path.name}")
    except Exception as e:
        print(f"⚠️  Error al inicializar BD: {e}")


def main():
    print("=" * 60)
    print("  🌾 QuantumAgroBot — Script de Despliegue")
    print("  Autor: Diego Eduardo Martinez Cruz")
    print("  InnovatecNMT 2026")
    print("=" * 60)

    print("\n📋 1. Verificando Python...")
    check_python_version()

    print("\n📋 2. Verificando dependencias...")
    missing = check_dependencies()
    if missing:
        print(f"\n⚠️  Instalar dependencias faltantes:")
        print(f"   pip install {' '.join(missing)}")

    print("\n📋 3. Verificando GPU...")
    check_gpu()

    print("\n📋 4. Creando directorios...")
    create_directories()

    print("\n📋 5. Inicializando base de datos...")
    setup_database()

    print("\n" + "=" * 60)
    print("  ✅ Despliegue completado")
    print("  Ejecutar: quantumagrobot --help")
    print("=" * 60)


if __name__ == "__main__":
    main()
