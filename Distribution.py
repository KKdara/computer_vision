import argparse
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

IMAGE_EXTS = {".jpg", ".jpeg", ".png"}
PALETTE = ["#6C63FF", "#FF5A4E", "#2EC4A6", "#B36BFF", "#FFB020", "#3FA9F5"]

def collect_counts(root: Path) -> dict[str, int]:
    if not root.is_dir():
        raise NotADirectoryError(f"Не найден каталог: {root}")

    counts: dict[str, int] = {}

    subdirs = sorted(p for p in root.iterdir() if p.is_dir())

    if not subdirs:
        n = sum(1 for f in root.rglob("*")
                if f.is_file() and f.suffix.lower() in IMAGE_EXTS)
        if n == 0:
            raise ValueError(f"В каталоге {root} не найдено изображений.")
        return {root.name: n}

    for sub in subdirs:
        n = sum(1 for f in sub.rglob("*")
                if f.is_file() and f.suffix.lower() in IMAGE_EXTS)
        if n > 0:
            counts[sub.name] = n

    if not counts:
        raise ValueError(f"В подкаталогах {root} не найдено изображений.")

    return counts

def plot_distribution(counts: dict[str, int], catalog_name: str,
                      outdir: Path | None = None, show: bool = False) -> None:
    labels = list(counts.keys())
    values = list(counts.values())
    colors = [PALETTE[i % len(PALETTE)] for i in range(len(labels))]

    fig, (ax_pie, ax_bar) = plt.subplots(1, 2, figsize=(14, 6))

    def make_autopct(pcts):
        def autopct(pct):
            return f"{pct:.1f}%" if pct >= 3 else "" 
        return autopct

    wedges, _texts, autotexts = ax_pie.pie(
        values,
        colors=colors,
        autopct=make_autopct(None),
        startangle=90,
        counterclock=False,
    )
    for at in autotexts:
        at.set_fontsize(9)
        at.set_color("white")
        at.set_fontweight("bold")

    ax_pie.set_title(f"{catalog_name} class distribution (pie)", fontsize=12)
    ax_pie.axis("equal")

    bars = ax_bar.bar(labels, values, color=colors)
    ax_bar.set_title(f"{catalog_name} class distribution (bar)", fontsize=12)
    ax_bar.set_ylabel("Количество изображений")
    ax_bar.tick_params(axis="x", rotation=20)

    for b, v in zip(bars, values):
        ax_bar.annotate(str(v), (b.get_x() + b.get_width() / 2, v),
                        ha="center", va="bottom", fontsize=9)

    fig.suptitle(f"{catalog_name} class distribution", fontsize=14,
                 fontweight="bold")

    plt.tight_layout()

    if outdir is not None:
        outdir.mkdir(parents=True, exist_ok=True)
        out_path = outdir / f"{catalog_name}_class_distribution.png"
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
        print(f"[ok] Диаграмма сохранена: {out_path}")

    if show:
        plt.show()
    plt.close(fig)

def main():
    parser = argparse.ArgumentParser(
        description="Анализ распределения изображений по классам.")
    parser.add_argument("catalog", help="Путь к каталогу с подкаталогами-классами")
    parser.add_argument("--outdir", default=None,
                        help="Каталог для сохранения диаграмм (по умолчанию — рядом со скриптом)")
    parser.add_argument("--show", action="store_true",
                        help="Показать диаграммы на экране (по умолчанию только сохранить)")
    args = parser.parse_args()

    root = Path(args.catalog).expanduser().resolve()
    catalog_name = root.name

    try:
        counts = collect_counts(root)
    except (FileNotFoundError, NotADirectoryError, ValueError) as e:
        print(f"[error] {e}", file=sys.stderr)
        sys.exit(1)

    total = sum(counts.values())
    print(f"\nКаталог: {root}")
    print(f"Классов: {len(counts)}   Всего изображений: {total}\n")
    for name, n in sorted(counts.items(), key=lambda x: -x[1]):
        pct = 100.0 * n / total if total else 0
        print(f"  {name:40s} {n:6d}  ({pct:5.1f}%)")

    if args.outdir:
        outdir = Path(args.outdir).expanduser().resolve()
    else:
        outdir = Path(__file__).resolve().parent / "outputs" / "distribution"
    
    plot_distribution(counts, catalog_name, outdir=outdir, show=args.show)

if __name__ == "__main__":
    main()