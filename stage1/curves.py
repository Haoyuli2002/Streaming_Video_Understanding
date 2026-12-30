"""Render observed train/validation losses, plus a separate per-update series."""
import csv
import json
from pathlib import Path


def history(run):
    records = {}
    for line in (run / "metrics.jsonl").read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if "train_eval" in r and "validation" in r:
            records.setdefault(r["step"], {}).update(train=r["train_eval"], val=r["validation"])
        if "update" in r and "loss" in r:
            records.setdefault(r["update"], {})["batch"] = sum(r["loss"].values())
    return [(step, row) for step, row in sorted(records.items())]


def render(run):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    rows = history(run)
    if not rows:
        return
    plan = json.loads((run / "plan.json").read_text())
    train_only = plan.get("eval_every") == 0
    tmp = run / "loss.csv.tmp"
    with tmp.open("w", newline="") as f:
        out = csv.DictWriter(f, fieldnames=["step", "batch"] if train_only else ["step", "train", "val", "batch"])
        out.writeheader()
        for step, row in rows:
            out.writerow(dict(step=step, **row))
    tmp.replace(run / "loss.csv")
    if train_only:
        by_epoch = {}
        for line in (run / "metrics.jsonl").read_text().splitlines():
            record = json.loads(line)
            epoch = record["epoch"]
            n = len(record["events"])
            count, loss = by_epoch.get(epoch, (0, 0.0))
            by_epoch[epoch] = count+n, loss+n*record["loss"]["caption"]
        tmp = run / "epochs.csv.tmp"
        with tmp.open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["epoch", "events", "complete", "train_ntp_loss"])
            for epoch, (count, loss) in sorted(by_epoch.items()):
                writer.writerow([epoch, count, count == plan["events"]["train"], loss/count])
        tmp.replace(run / "epochs.csv")
    label = {"A": "Caption cross-entropy", "B": "Visual loss", "A+B": "Combined loss"}[plan["arm"]]
    colors = {"train": "#1561BC", "val": "#BF4B12", "batch": "#59677D"}
    last = max(1, rows[-1][0])
    if train_only:
        fig, ax = plt.subplots(figsize=(10.4, 4.1))
        axes = [ax]
        titles = ["Training loss per update"]
        for boundary in range(plan["updates_per_epoch"], last, plan["updates_per_epoch"]):
            ax.axvline(boundary + .5, color="#93ABBB", ls="--", lw=1)
    else:
        fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.1), gridspec_kw={"width_ratios": [1.32, 1]})
        titles = ["Fixed samples  ·  dropout off", "Training batch  ·  dropout on"]
    fig.subplots_adjust(left=.077, right=.97, top=.75, bottom=.22, wspace=.28)
    fig.text(.035, .915, f"Stage 1   /   {label}", size=16, color="#142637", weight="bold")
    device = str(plan["device"]).upper()
    if "vision_device" in plan:
        tower = plan["vision_device"]
        device += "   ·   ViT " + (tower.upper() if tower else "cached") + "   ·   LM " + plan["frozen_device"].upper()
        if plan.get("memory", {}).get("positions") == "none":
            device += "   ·   no temporal PE"
    elif "frozen_device" in plan:
        device += "   ·   frozen Qwen on " + plan["frozen_device"].upper()
    fig.text(.035, .84, "Q-Former   ·   32 queries     /     " + device
             + "     /     " + ("InternVideo2-Chat" if "internvideo2_sha256" in plan else "InstructBLIP"),
             size=10, color="#526073")
    for ax, title in zip(axes, titles):
        ax.set_title(title, fontsize=11, loc="left", weight="bold", color="#203749", pad=10)
        ax.set_xlabel("Optimizer update", fontsize=9, color="#526073")
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.set_xlim(-.055 * last, 1.055 * last)
        ax.tick_params(length=0, labelsize=9, colors="#526073", pad=7)
        ax.grid(axis="y", color="#DFE6EF", linewidth=.8)
        ax.set_axisbelow(True)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.margins(y=.28)
    for name in colors:
        points = [(step, row[name]) for step, row in rows if name in row]
        if not points:
            continue
        ax = axes[-1 if name == "batch" else 0]
        color = colors[name]
        x, y = zip(*points)
        ax.plot(x, y, color=color, lw=2, marker="o" if len(x) <= 35 else None,
                markersize=6.5, markeredgecolor="white", label=name.title())
        if len(x) <= 6:
            for a, b in points:
                dy = -16 if name == "batch" and b < (min(y) + max(y)) / 2 else 9
                if name != "batch":
                    other = dict(rows)[a]["train" if name == "val" else "val"]
                    if b < other or (b == other and name == "val"):
                        dy = -16
                ax.annotate(f"{b:.3f}", (a,b), xytext=(0,dy), textcoords="offset points",
                            ha="center", color=color, fontsize=9, weight="bold")
    if not train_only and axes[0].lines:
        axes[0].legend(frameon=False, loc="upper center", bbox_to_anchor=(.5,-.22),
                       ncol=2, fontsize=9)
    tmp = run / "loss.png.tmp"
    fig.savefig(tmp, format="png", dpi=155, facecolor="white")
    plt.close(fig)
    tmp.replace(run / "loss.png")


if __name__ == "__main__":
    import sys
    render(Path(sys.argv[1]))
