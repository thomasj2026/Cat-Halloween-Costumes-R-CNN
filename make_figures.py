import json, os
import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = json.load(open("results/detections.json"))
os.makedirs("figures", exist_ok=True)
ORDER = ["CandyCatOriginal", "CandyCatBK", "CandyCatBC", "CandyCatBY",
         "CandyCatDG", "CandyCatRD", "CandyCatSK", "CandyCatWH"]
NICE = {"CandyCatOriginal": "Original", "CandyCatBK": "Real black cat", "CandyCatBC": "Black-cat costume",
        "CandyCatBY": "Bunny", "CandyCatDG": "Dog", "CandyCatRD": "Reindeer", "CandyCatSK": "Shark",
        "CandyCatWH": "Witch"}


def rgb(p):
    return cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB)


# Fig 1: all eight scenes at CL = 0.5
fig, ax = plt.subplots(2, 4, figsize=(16, 9.2))
for a, n in zip(ax.ravel(), ORDER):
    a.imshow(rgb(f"results/{n}_CL50.jpg")); a.axis("off")
    labs = ", ".join(f"{d['label']} {d['score']:.2f}" for d in R[n]["CL=0.5"]) or "none"
    a.set_title(f"{NICE[n]}\n{labs}", fontsize=9)
fig.suptitle("Mask R-CNN (Inception V2, COCO) detections at CL = 0.50", fontsize=14)
fig.tight_layout(); fig.savefig("figures/fig1_all_CL50.png", dpi=110); plt.close(fig)

# Fig 2 & 3: CL sweep for two selected images
for n in ["CandyCatOriginal", "CandyCatSK"]:
    cls = [0.9, 0.5, 0.3, 0.1]
    fig, ax = plt.subplots(1, 4, figsize=(18, 5.6))
    for a, cl in zip(ax, cls):
        a.imshow(rgb(f"results/{n}_CL{int(cl*100):02d}.jpg")); a.axis("off")
        a.set_title(f"CL = {cl:.2f}  ({len(R[n][f'CL={cl}'])} detections)", fontsize=11)
    fig.suptitle(f"{NICE[n]}: effect of lowering the confidence level", fontsize=13)
    fig.tight_layout(); fig.savefig(f"figures/fig_sweep_{NICE[n].lower()}.png", dpi=110); plt.close(fig)

# Fig 4: highest score per class for the competing animal/toy classes
classes = ["cat", "teddy bear", "dog", "sheep"]
colors = ["#4C72B0", "#DD8452", "#55A868", "#8172B3"]
M = np.array([[max([d["score"] for d in R[n]["raw"] if d["label"] == c] or [0]) for c in classes] for n in ORDER])
fig, a = plt.subplots(figsize=(12, 4.8))
x = np.arange(len(ORDER)); w = 0.2
for j, (c, col) in enumerate(zip(classes, colors)):
    a.bar(x + (j - 1.5) * w, M[:, j], w, label=c, color=col)
a.axhline(0.5, color="k", ls="--", lw=1); a.text(len(ORDER) - 0.5, 0.51, "CL = 0.5", ha="right", fontsize=9)
a.set_xticks(x, [NICE[n] for n in ORDER]); a.set_ylim(0, 1.05)
a.set_ylabel("Highest confidence for that class"); a.set_xlabel("Scene")
a.set_title("What did Mask R-CNN think Candy Cat was? (best score per class, any box)")
a.legend(title="COCO class", ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.16))
fig.tight_layout(); fig.savefig("figures/fig4_class_scores.png", dpi=120); plt.close(fig)

# Fig 5: number of detections vs CL
cls = [0.9, 0.7, 0.5, 0.3, 0.1, 0.05]
fig, a = plt.subplots(figsize=(9, 5))
for n in ORDER:
    a.plot(cls, [len(R[n][f"CL={c}"]) for c in cls], marker="o", label=NICE[n])
a.set_xlabel("Confidence level (CL) threshold"); a.set_ylabel("Number of detections kept")
a.invert_xaxis(); a.grid(alpha=0.3); a.legend(fontsize=9, ncol=2)
a.set_title("Detections kept vs. CL threshold (all eight scenes)")
fig.tight_layout(); fig.savefig("figures/fig5_count_vs_CL.png", dpi=120); plt.close(fig)
