"""
Segmentación semántica de cultivos con U-Net.

Genera máscaras pixel-level: sano/estresado/enfermo/suelo/maleza.
Resolución: 512×512 → máscara con 5 clases.

Autor: Diego Eduardo Martinez Cruz
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from loguru import logger


SEGMENTATION_CLASSES = {
    0: "fondo",
    1: "cultivo_sano",
    2: "cultivo_estresado",
    3: "cultivo_enfermo",
    4: "maleza",
}


@dataclass
class SegmentationResult:
    """Resultado de segmentación."""
    mask: NDArray[np.int32]             # (H, W) con class IDs
    probabilities: NDArray[np.float32]  # (H, W, C) probabilidades por clase
    class_areas_pct: dict[str, float]   # % de área por clase
    iou_scores: dict[str, float] | None = None


class SegmentationModel:
    """
    Segmentación semántica U-Net para mapeo de salud de cultivos.

    Genera máscaras detalladas que identifican la extensión exacta
    de zonas sanas, estresadas y enfermas a nivel de píxel.

    Example:
        >>> model = SegmentationModel()
        >>> image = np.random.rand(512, 512, 3).astype(np.float32)
        >>> result = model.segment(image)
        >>> print(result.class_areas_pct)
    """

    def __init__(
        self,
        model_path: str | Path = "models/unet_segmentation.pth",
        num_classes: int = 5,
        input_size: int = 512,
        device: str = "cuda:0",
    ) -> None:
        self._model_path = Path(model_path)
        self._num_classes = num_classes
        self._input_size = input_size
        self._device = device
        self._model = None
        self._is_loaded = False
        logger.info(
            "SegmentationModel U-Net | classes={} size={}",
            num_classes, input_size,
        )

    def load_model(self) -> None:
        """Carga modelo U-Net."""
        try:
            import torch
            model = self._build_unet()
            if self._model_path.exists():
                state_dict = torch.load(str(self._model_path), map_location=self._device, weights_only=True)
                model.load_state_dict(state_dict)
            model.to(self._device)
            model.eval()
            self._model = model
            self._is_loaded = True
        except Exception as exc:
            logger.warning("U-Net no cargado: {}. Modo simulación.", exc)

    def _build_unet(self) -> "torch.nn.Module":
        """Construye arquitectura U-Net."""
        import torch
        import torch.nn as nn

        class DoubleConv(nn.Module):
            def __init__(self, in_ch: int, out_ch: int):
                super().__init__()
                self.conv = nn.Sequential(
                    nn.Conv2d(in_ch, out_ch, 3, padding=1),
                    nn.BatchNorm2d(out_ch),
                    nn.ReLU(inplace=True),
                    nn.Conv2d(out_ch, out_ch, 3, padding=1),
                    nn.BatchNorm2d(out_ch),
                    nn.ReLU(inplace=True),
                )
            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return self.conv(x)

        class UNet(nn.Module):
            def __init__(self, in_channels: int = 3, num_classes: int = 5):
                super().__init__()
                self.enc1 = DoubleConv(in_channels, 64)
                self.enc2 = DoubleConv(64, 128)
                self.enc3 = DoubleConv(128, 256)
                self.enc4 = DoubleConv(256, 512)
                self.pool = nn.MaxPool2d(2)
                self.bottleneck = DoubleConv(512, 1024)
                self.up4 = nn.ConvTranspose2d(1024, 512, 2, stride=2)
                self.dec4 = DoubleConv(1024, 512)
                self.up3 = nn.ConvTranspose2d(512, 256, 2, stride=2)
                self.dec3 = DoubleConv(512, 256)
                self.up2 = nn.ConvTranspose2d(256, 128, 2, stride=2)
                self.dec2 = DoubleConv(256, 128)
                self.up1 = nn.ConvTranspose2d(128, 64, 2, stride=2)
                self.dec1 = DoubleConv(128, 64)
                self.out_conv = nn.Conv2d(64, num_classes, 1)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                e1 = self.enc1(x)
                e2 = self.enc2(self.pool(e1))
                e3 = self.enc3(self.pool(e2))
                e4 = self.enc4(self.pool(e3))
                b = self.bottleneck(self.pool(e4))
                d4 = self.dec4(torch.cat([self.up4(b), e4], dim=1))
                d3 = self.dec3(torch.cat([self.up3(d4), e3], dim=1))
                d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
                d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
                return self.out_conv(d1)

        return UNet(in_channels=3, num_classes=self._num_classes)

    def segment(self, image: NDArray[np.float32]) -> SegmentationResult:
        """
        Segmenta imagen en clases de salud de cultivo.

        Args:
            image: Imagen RGB float32 (H, W, 3).

        Returns:
            SegmentationResult con máscara y probabilidades.
        """
        import cv2
        resized = cv2.resize(image, (self._input_size, self._input_size))
        if resized.max() > 1.0:
            resized = resized / 255.0

        if self._is_loaded and self._model is not None:
            probs = self._infer_pytorch(resized)
        else:
            probs = self._simulate_segmentation(resized)

        mask = np.argmax(probs, axis=2).astype(np.int32)

        # Calcular áreas
        total = mask.size
        class_areas = {}
        for cls_id, cls_name in SEGMENTATION_CLASSES.items():
            class_areas[cls_name] = float(np.sum(mask == cls_id) / total * 100)

        result = SegmentationResult(
            mask=mask,
            probabilities=probs.astype(np.float32),
            class_areas_pct=class_areas,
        )
        logger.info("Segmentación: {}", {k: f"{v:.1f}%" for k, v in class_areas.items()})
        return result

    def _infer_pytorch(self, image: NDArray[np.float32]) -> NDArray[np.float32]:
        """Inferencia real."""
        import torch
        tensor = torch.from_numpy(image).permute(2, 0, 1).unsqueeze(0).to(self._device)
        with torch.no_grad():
            logits = self._model(tensor)
            probs = torch.softmax(logits, dim=1).cpu().numpy()[0]
        return probs.transpose(1, 2, 0)

    def _simulate_segmentation(self, image: NDArray[np.float32]) -> NDArray[np.float32]:
        """Simulación basada en características de la imagen."""
        h, w = self._input_size, self._input_size
        rng = np.random.default_rng(42)

        # Generar mapa base usando intensidad de la imagen
        brightness = np.mean(image, axis=2) if image.ndim == 3 else image
        probs = np.zeros((h, w, self._num_classes), dtype=np.float32)

        # Asignar probabilidades heurísticas
        probs[:, :, 0] = 0.1 + rng.random((h, w)).astype(np.float32) * 0.1  # fondo
        probs[:, :, 1] = brightness * 0.6 + 0.2  # sano ∝ brillo
        probs[:, :, 2] = (1.0 - brightness) * 0.3  # estresado
        probs[:, :, 3] = rng.random((h, w)).astype(np.float32) * 0.15  # enfermo
        probs[:, :, 4] = rng.random((h, w)).astype(np.float32) * 0.1  # maleza

        # Normalizar
        total = probs.sum(axis=2, keepdims=True)
        probs = probs / (total + 1e-8)
        return probs
