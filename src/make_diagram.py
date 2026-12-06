"""Generate the pipeline diagram (required deliverable) -> outputs/pipeline_diagram.png"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "outputs")
os.makedirs(OUT, exist_ok=True)

stages = [
    ("1. DATA\nOokla mobile tiles (parquet)\n+ geoBoundaries + WorldPop\n+ OpenCellID", "#dbeafe"),
    ("2. CLEAN\nquadkey -> centroid\nclip to Tunisia\ndrop tiles <3 tests\nkbps -> Mbps (target)", "#dcfce7"),
    ("3. FEATURES\nlon/lat, governorate (1-hot)\npop. density, tower dist/density\nleak-safe neighbour speed\n(NO upload / latency)", "#fef9c3"),
    ("4. SPLIT\nspatial GroupKFold\n(blocks of 0.25 deg)\n-> no neighbour leakage", "#fae8ff"),
    ("5. MODELS\nbaseline (gov. mean)\nRidge, kNN, RandomForest\nXGBoost, LightGBM", "#ffedd5"),
    ("6. EVALUATE\nMAE / RMSE / R2 (Mbps)\nsame folds & metrics", "#e0f2fe"),
    ("7. INTERPRET\nfeature importance\nerror maps on 2 governorates\ncoverage vs performance gaps", "#fee2e2"),
]

fig, ax = plt.subplots(figsize=(15, 3.4))
ax.set_xlim(0, len(stages) * 2.15); ax.set_ylim(0, 3)
ax.axis("off")
w, h, y = 2.0, 2.0, 0.5
for i, (txt, col) in enumerate(stages):
    x = i * 2.15 + 0.07
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12",
                                linewidth=1.3, edgecolor="#334155", facecolor=col))
    ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=8.1)
    if i < len(stages) - 1:
        ax.add_patch(FancyArrowPatch((x + w, y + h / 2), (x + w + 0.15, y + h / 2),
                                     arrowstyle="-|>", mutation_scale=16, color="#334155"))
ax.text(len(stages) * 1.075, 2.85, "Pipeline - Predicting Mobile Download Speed (Mbps) in Tunisia",
        ha="center", fontsize=11, weight="bold")
plt.tight_layout()
plt.savefig(os.path.join(OUT, "pipeline_diagram.png"), dpi=150, bbox_inches="tight")
print("saved outputs/pipeline_diagram.png")
