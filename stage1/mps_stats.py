"""Sample the machine-wide Apple GPU counter during an optimizer update."""
import csv
import plistlib
import statistics
import subprocess
import threading
import time
import warnings


def utilization():
    out = subprocess.check_output(
        ["/usr/sbin/ioreg", "-r", "-c", "AGXAccelerator", "-d", "1", "-a"],
        timeout=3, stderr=subprocess.PIPE,
    )
    rows = plistlib.loads(out)
    if len(rows) != 1:
        raise ValueError(f"Expected one Apple GPU, found {len(rows)}")
    return float(rows[0]["PerformanceStatistics"]["Device Utilization %"])


class MPSStats:
    def __init__(self, path, step, period=0.5):
        self.path, self.step, self.period = path, step, period
        self.stop = threading.Event()
        self.rows = []
        self.worker = threading.Thread(target=self.sample, daemon=True)

    def sample(self):
        while not self.stop.is_set():
            t = time.monotonic()
            try:
                value = utilization()
            except (OSError, ValueError, IndexError, KeyError, subprocess.SubprocessError,
                    plistlib.InvalidFileException) as exc:
                warnings.warn(f"Apple GPU counter unavailable: {exc}")
                return
            self.rows.append((self.step, round(t - self.start, 4), value))
            self.stop.wait(max(0, self.period - (time.monotonic() - t)))

    def __enter__(self):
        self.start = time.monotonic()
        self.worker.start()
        return self

    def __exit__(self, *exc):
        self.seconds = time.monotonic() - self.start
        self.stop.set()
        self.worker.join()
        if self.rows:
            with self.path.open("a", newline="") as f:
                out = csv.writer(f)
                if f.tell() == 0:
                    out.writerow(["update", "seconds_in_update", "system_gpu_percent"])
                out.writerows(self.rows)

    def summary(self):
        values = [row[2] for row in self.rows]
        return dict(seconds=self.seconds, samples=len(values),
                    system_gpu_mean_pct=statistics.mean(values) if values else None,
                    system_gpu_max_pct=max(values, default=None))
