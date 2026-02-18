#!/usr/bin/env python3
"""Live training monitor for YOLO training runs.

Watches the results.csv file and displays live-updating plots of all
training metrics. Toggle between graph and console output with a button.

Usage:
    python scripts/training_monitor.py [results_csv_path]
    python scripts/training_monitor.py  # auto-finds latest results.csv
"""

import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.widgets import Button
import pandas as pd


def find_latest_results() -> Path:
    """Find the most recent results.csv in runs/."""
    candidates = sorted(
        Path("runs").rglob("results.csv"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if not candidates:
        print("No results.csv found in runs/. Pass the path explicitly.")
        sys.exit(1)
    return candidates[0]


class TrainingMonitor:
    def __init__(self, csv_path: Path):
        self.csv_path = csv_path
        self.show_graph = True
        self.last_mtime = 0.0

        # Loss columns and metric columns
        self.loss_cols = [
            ("train/box_loss", "box_loss"),
            ("train/pose_loss", "pose_loss"),
            ("train/kobj_loss", "kobj_loss"),
            ("train/cls_loss", "cls_loss"),
            ("train/dfl_loss", "dfl_loss"),
        ]
        self.val_loss_cols = [
            ("val/box_loss", "val_box"),
            ("val/pose_loss", "val_pose"),
            ("val/kobj_loss", "val_kobj"),
            ("val/cls_loss", "val_cls"),
            ("val/dfl_loss", "val_dfl"),
        ]
        self.metric_cols = [
            ("metrics/mAP50(B)", "mAP50 (box)"),
            ("metrics/mAP50-95(B)", "mAP50-95 (box)"),
            ("metrics/mAP50(P)", "mAP50 (pose)"),
            ("metrics/mAP50-95(P)", "mAP50-95 (pose)"),
        ]
        self.pr_cols = [
            ("metrics/precision(B)", "precision (box)"),
            ("metrics/recall(B)", "recall (box)"),
            ("metrics/precision(P)", "precision (pose)"),
            ("metrics/recall(P)", "recall (pose)"),
        ]
        self.lr_cols = [
            ("lr/pg0", "lr/pg0"),
            ("lr/pg1", "lr/pg1"),
            ("lr/pg2", "lr/pg2"),
        ]

        self._setup_figure()

    def _setup_figure(self):
        self.fig = plt.figure(figsize=(16, 10), facecolor="#1a1a2e")
        self.fig.canvas.manager.set_window_title("YOLO Training Monitor")

        # Main grid: plots area + button bar at bottom
        outer = gridspec.GridSpec(2, 1, height_ratios=[1, 0.03], hspace=0.08,
                                 top=0.95, bottom=0.03, left=0.06, right=0.97)

        # 3x2 grid for plots
        self.plot_gs = gridspec.GridSpecFromSubplotSpec(3, 2, subplot_spec=outer[0],
                                                        hspace=0.35, wspace=0.25)

        # Console text area (hidden initially)
        self.console_ax = self.fig.add_subplot(outer[0])
        self.console_ax.set_visible(False)
        self.console_ax.set_facecolor("#0f0f23")
        self.console_ax.set_xticks([])
        self.console_ax.set_yticks([])

        # Create subplot axes
        self.axes = {}
        positions = {
            "train_loss": (0, 0),
            "val_loss": (0, 1),
            "mAP": (1, 0),
            "pr": (1, 1),
            "lr": (2, 0),
            "pose_detail": (2, 1),
        }
        for name, (r, c) in positions.items():
            ax = self.fig.add_subplot(self.plot_gs[r, c])
            ax.set_facecolor("#0f0f23")
            ax.tick_params(colors="#cccccc", labelsize=8)
            ax.xaxis.label.set_color("#cccccc")
            ax.yaxis.label.set_color("#cccccc")
            for spine in ax.spines.values():
                spine.set_color("#333355")
            self.axes[name] = ax

        # Toggle button
        btn_ax = self.fig.add_axes([0.42, 0.005, 0.16, 0.025])
        self.btn = Button(btn_ax, "Show Console", color="#16213e", hovercolor="#1a1a2e")
        self.btn.label.set_color("#e94560")
        self.btn.label.set_fontsize(9)
        self.btn.on_clicked(self._toggle_view)

        self.fig.suptitle(f"Training: {self.csv_path.parent.name}",
                          color="#e94560", fontsize=13, fontweight="bold")

    def _toggle_view(self, event):
        self.show_graph = not self.show_graph
        if self.show_graph:
            self.btn.label.set_text("Show Console")
            self.console_ax.set_visible(False)
            for ax in self.axes.values():
                ax.set_visible(True)
        else:
            self.btn.label.set_text("Show Graph")
            for ax in self.axes.values():
                ax.set_visible(False)
            self.console_ax.set_visible(True)
        self._refresh()

    def _read_csv(self) -> pd.DataFrame | None:
        try:
            df = pd.read_csv(self.csv_path)
            df.columns = df.columns.str.strip()
            return df
        except Exception:
            return None

    def _plot_lines(self, ax, df, columns, title, ylabel, ylim=None):
        ax.clear()
        ax.set_facecolor("#0f0f23")
        colors = ["#e94560", "#0f3460", "#53d8fb", "#f8b500", "#6fea7e", "#c77dff", "#ff6b6b", "#48bfe3"]
        for i, (col, label) in enumerate(columns):
            if col in df.columns:
                vals = df[col].values
                ax.plot(df["epoch"], vals, color=colors[i % len(colors)],
                        linewidth=1.3, label=label, alpha=0.9)
        ax.set_title(title, color="#cccccc", fontsize=10, pad=6)
        ax.set_xlabel("epoch", fontsize=8)
        ax.set_ylabel(ylabel, fontsize=8)
        ax.legend(fontsize=7, facecolor="#16213e", edgecolor="#333355",
                  labelcolor="#cccccc", loc="best")
        ax.tick_params(colors="#cccccc", labelsize=7)
        for spine in ax.spines.values():
            spine.set_color("#333355")
        if ylim:
            ax.set_ylim(ylim)
        ax.grid(True, alpha=0.15, color="#555577")

    def _update_console(self, df):
        self.console_ax.clear()
        self.console_ax.set_facecolor("#0f0f23")
        self.console_ax.set_xticks([])
        self.console_ax.set_yticks([])
        for spine in self.console_ax.spines.values():
            spine.set_color("#333355")

        if df is None or df.empty:
            self.console_ax.text(0.5, 0.5, "Waiting for data...",
                                 transform=self.console_ax.transAxes,
                                 color="#e94560", fontsize=14, ha="center", va="center",
                                 fontfamily="monospace")
            return

        # Show last 30 rows as console text
        tail = df.tail(30)
        header_cols = ["epoch", "train/box_loss", "train/pose_loss", "train/cls_loss",
                       "metrics/mAP50(B)", "metrics/mAP50-95(B)",
                       "metrics/mAP50(P)", "metrics/mAP50-95(P)"]
        short_names = ["ep", "box", "pose", "cls", "mAP50", "mAP50-95", "pMaP50", "pMaP50-95"]
        available = [(c, s) for c, s in zip(header_cols, short_names) if c in tail.columns]
        cols_used = [c for c, _ in available]
        names_used = [s for _, s in available]

        header = "  ".join(f"{n:>9s}" for n in names_used)
        lines = [header, "-" * len(header)]

        for _, row in tail.iterrows():
            vals = []
            for col in cols_used:
                v = row[col]
                if col == "epoch":
                    vals.append(f"{int(v):>9d}")
                else:
                    vals.append(f"{v:>9.5f}")
            lines.append("  ".join(vals))

        text = "\n".join(lines)
        self.console_ax.text(0.02, 0.98, text,
                             transform=self.console_ax.transAxes,
                             color="#53d8fb", fontsize=7.5, ha="left", va="top",
                             fontfamily="monospace", linespacing=1.4)

    def _refresh(self):
        df = self._read_csv()

        if self.show_graph:
            if df is not None and not df.empty:
                self._plot_lines(self.axes["train_loss"], df, self.loss_cols,
                                 "Training Loss", "loss")
                self._plot_lines(self.axes["val_loss"], df, self.val_loss_cols,
                                 "Validation Loss", "loss")
                self._plot_lines(self.axes["mAP"], df, self.metric_cols,
                                 "mAP Metrics", "mAP", ylim=(0, 1))
                self._plot_lines(self.axes["pr"], df, self.pr_cols,
                                 "Precision / Recall", "score", ylim=(0, 1))
                self._plot_lines(self.axes["lr"], df, self.lr_cols,
                                 "Learning Rate", "lr")

                # Pose detail: train vs val pose loss side by side
                pose_compare = [
                    ("train/pose_loss", "train pose"),
                    ("val/pose_loss", "val pose"),
                ]
                self._plot_lines(self.axes["pose_detail"], df, pose_compare,
                                 "Pose Loss: Train vs Val", "loss")
        else:
            self._update_console(df)

        self.fig.canvas.draw_idle()

    def run(self):
        print(f"Monitoring: {self.csv_path}")
        print("Close the window to stop.")

        # Initial draw
        self._refresh()
        plt.show(block=False)

        try:
            while plt.fignum_exists(self.fig.number):
                # Check if file was modified
                try:
                    mtime = self.csv_path.stat().st_mtime
                except FileNotFoundError:
                    mtime = 0.0

                if mtime > self.last_mtime:
                    self.last_mtime = mtime
                    self._refresh()

                plt.pause(2.0)
        except KeyboardInterrupt:
            pass

        print("Monitor closed.")


def main():
    if len(sys.argv) > 1:
        csv_path = Path(sys.argv[1])
    else:
        csv_path = find_latest_results()

    if not csv_path.exists():
        print(f"File not found: {csv_path}")
        sys.exit(1)

    print(f"Found results: {csv_path}")
    monitor = TrainingMonitor(csv_path)
    monitor.run()


if __name__ == "__main__":
    main()
