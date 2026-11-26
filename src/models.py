"""
Arquitecturas:
  * PlantCNN: red convolucional propia, entrenada desde cero.
  * MobileNetV2 preentrenada en ImageNet con cabeza adaptada a 38 clases
    (transferencia de aprendizaje + fine-tuning).
"""
import torch
from torch import nn
from torchvision import models


# --------------------------------------------------------------------------
# CNN propia
# --------------------------------------------------------------------------
def conv_block(c_in: int, c_out: int) -> nn.Sequential:
    """[Conv3x3 -> BN -> ReLU] x2 -> MaxPool 2x2  (reduce la resolución a la mitad)."""
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(c_out),
        nn.ReLU(inplace=True),
        nn.Conv2d(c_out, c_out, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(c_out),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    )


class PlantCNN(nn.Module):
    """
    Entrada 3x128x128.
      bloque1  32 filtros  -> 32x64x64
      bloque2  64 filtros  -> 64x32x32
      bloque3 128 filtros  -> 128x16x16
      bloque4 256 filtros  -> 256x8x8
      GlobalAvgPool        -> 256
      Dropout + Linear(256,128) + ReLU + Dropout + Linear(128, n_clases)
    El pooling global en lugar de Flatten reduce ~16x los parámetros de la
    cabeza y con ello el riesgo de sobreajuste.
    """

    def __init__(self, num_classes: int, dropout: float = 0.4, widths=(32, 64, 128, 256)):
        super().__init__()
        layers, c_in = [], 3
        for w in widths:
            layers.append(conv_block(c_in, w))
            c_in = w
        self.features = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(c_in, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes),
        )
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.kaiming_uniform_(m.weight, nonlinearity="relu")
                nn.init.zeros_(m.bias)

    def forward(self, x):
        return self.classifier(self.pool(self.features(x)))


# --------------------------------------------------------------------------
# Transferencia de aprendizaje
# --------------------------------------------------------------------------
def build_mobilenet_v2(num_classes: int, dropout: float = 0.3, pretrained: bool = True) -> nn.Module:
    """MobileNetV2 (Sandler et al., 2018) con pesos IMAGENET1K_V2 de torchvision.
    Se reemplaza la última capa (1000 clases ImageNet) por una cabeza de 38 clases."""
    weights = models.MobileNet_V2_Weights.IMAGENET1K_V2 if pretrained else None
    model = models.mobilenet_v2(weights=weights)
    in_features = model.classifier[-1].in_features  # 1280
    model.classifier = nn.Sequential(
        nn.Dropout(dropout),
        nn.Linear(in_features, num_classes),
    )
    return model


def freeze_backbone(model: nn.Module) -> None:
    """Fase 1: congela todo el extractor de características."""
    for p in model.features.parameters():
        p.requires_grad = False
    for p in model.classifier.parameters():
        p.requires_grad = True


def unfreeze_from(model: nn.Module, block_idx: int) -> None:
    """Fase 2: descongela features[block_idx:] (los bloques más profundos, que
    codifican patrones más específicos de ImageNet y conviene re-adaptar)."""
    for i, block in enumerate(model.features):
        trainable = i >= block_idx
        for p in block.parameters():
            p.requires_grad = trainable


def set_frozen_bn_eval(model: nn.Module) -> None:
    """Mantiene en modo eval las BatchNorm de bloques congelados, para no
    alterar sus estadísticas de ImageNet durante el entrenamiento."""
    for block in model.features:
        if not any(p.requires_grad for p in block.parameters()):
            block.eval()


def count_params(model: nn.Module) -> dict:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total": total, "entrenables": trainable}


def architecture_table(model: nn.Module, input_size, device="cpu") -> list[dict]:
    """Resumen capa a capa (forma de salida y parámetros) mediante hooks,
    equivalente a model.summary() de Keras."""
    rows, hooks = [], []

    def hook(name):
        def fn(module, inp, out):
            rows.append({
                "capa": name,
                "tipo": module.__class__.__name__,
                "salida": tuple(out.shape[1:]),
                "parametros": sum(p.numel() for p in module.parameters(recurse=False)),
            })
        return fn

    for name, m in model.named_modules():
        if len(list(m.children())) == 0:  # solo capas hoja
            hooks.append(m.register_forward_hook(hook(name)))
    model.eval()
    with torch.no_grad():
        model(torch.zeros(1, *input_size, device=device))
    for h in hooks:
        h.remove()
    return rows
