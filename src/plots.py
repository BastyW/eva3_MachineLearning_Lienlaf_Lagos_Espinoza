"""Gráficos del proyecto (estilo común, colores fijos por entidad)."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

# Paleta: cada entidad conserva siempre el mismo color en todas las figuras.
INK, INK2, MUTED = "#0b0b0b", "#52514e", "#898781"
GRID, AXIS, SURFACE = "#e1e0d9", "#c3c2b7", "#fcfcfb"
C_TRAIN, C_VAL = "#2a78d6", "#eb6834"
C_CNN, C_TL = "#2a78d6", "#eb6834"
C_HEALTHY, C_DISEASE = "#1baf7a", "#eb6834"
C_OK, C_ERR = "#008300", "#d03b3b"
SEQ_BLUE = LinearSegmentedColormap.from_list(
    "seq_blue", ["#fcfcfb", "#cde2fb", "#86b6ef", "#3987e5", "#256abf", "#184f95", "#0d366b"])


def setup_style():
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "axes.titlecolor": INK,
        "axes.titlesize": 12, "axes.titleweight": "bold", "axes.labelsize": 10,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
        "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
        "legend.frameon": False, "legend.fontsize": 9, "font.size": 10,
        "lines.linewidth": 2, "savefig.dpi": 150, "savefig.bbox": "tight",
    })


setup_style()


def save(fig, path):
    fig.savefig(path)
    plt.close(fig)
    print(f"  figura -> {path.relative_to(path.parents[2])}")


def plot_history(history, title, path, phase_boundary=None):
    """Curvas de pérdida y accuracy de entrenamiento vs validación."""
    ep = [h["epoch"] for h in history]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, key, label in ((axes[0], "loss", "Pérdida (entropía cruzada)"), (axes[1], "acc", "Accuracy")):
        ax.plot(ep, [h[f"train_{key}"] for h in history], color=C_TRAIN, marker="o", ms=4, label="Entrenamiento")
        ax.plot(ep, [h[f"val_{key}"] for h in history], color=C_VAL, marker="o", ms=4, label="Validación")
        best = max(history, key=lambda h: h["val_f1_macro"])
        ax.axvline(best["epoch"], color=MUTED, ls=":", lw=1.2)
        ax.annotate("mejor época", (best["epoch"], ax.get_ylim()[1]), xytext=(3, -12),
                    textcoords="offset points", color=INK2, fontsize=8)
        if phase_boundary is not None:
            ax.axvline(phase_boundary + 0.5, color=INK2, ls="--", lw=1)
            ax.annotate("inicio fine-tuning", (phase_boundary + 0.5, ax.get_ylim()[0]), xytext=(3, 4),
                        textcoords="offset points", color=INK2, fontsize=8)
        ax.set_xlabel("Época")
        ax.set_title(label)
        ax.legend()
    fig.suptitle(title, fontweight="bold", color=INK)
    fig.tight_layout()
    save(fig, path)


def plot_confusion(cm, labels, title, path, normalize=True):
    """Matriz de confusión (normalizada por fila = recall por clase)."""
    m = cm.astype(float)
    if normalize:
        m = m / m.sum(axis=1, keepdims=True).clip(min=1)
    n = len(labels)
    size = max(6, n * 0.32)
    fig, ax = plt.subplots(figsize=(size + 2, size))
    im = ax.imshow(m, cmap=SEQ_BLUE, vmin=0, vmax=1 if normalize else None)
    ax.set_xticks(range(n), labels, rotation=90, fontsize=7 if n > 15 else 9)
    ax.set_yticks(range(n), labels, fontsize=7 if n > 15 else 9)
    ax.set_xlabel("Clase predicha")
    ax.set_ylabel("Clase real")
    ax.grid(False)
    ax.set_title(title)
    # Se anotan solo las celdas fuera de la diagonal con valor relevante (y la diagonal si < 0.95)
    for i in range(n):
        for j in range(n):
            v = m[i, j]
            if (i != j and v >= 0.01) or (i == j and v < 0.95) or n <= 10:
                ax.text(j, i, f"{v:.2f}" if normalize else int(cm[i, j]), ha="center", va="center",
                        fontsize=6 if n > 15 else 9, color="#ffffff" if v > 0.55 else INK)
    fig.colorbar(im, ax=ax, fraction=0.03, pad=0.01, label="Proporción de la clase real" if normalize else "Imágenes")
    fig.tight_layout()
    save(fig, path)


def denormalize(t, mean, std):
    """Tensor normalizado CxHxW -> array HxWxC en [0,1] para mostrar."""
    x = t.clone().cpu().numpy().transpose(1, 2, 0)
    x = x * np.array(std) + np.array(mean)
    return np.clip(x, 0, 1)
