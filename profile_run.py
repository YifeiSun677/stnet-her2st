#!/usr/bin/env python3
"""
Measure wall time, peak host RAM, and peak GPU memory for any training or
inference command, so the numbers are comparable across all the models in the
benchmark.

Wraps the command as a subprocess and samples the whole process tree, so it
works unmodified on ST-Net, HisToGene, Hist2ST, DeepPT and anything else --
no need to instrument thirteen different training loops.

    python profile_run.py --tag stnet_train --units 13620 -- \
        python -m stnet run_spatial --gene ...

Everything after `--` is the command to run and profile.

Notes on what is measured:
  * host RAM is summed USS across the process tree, which counts dataloader
    workers -- for image models these often dominate, and per-process RSS
    would double-count shared pages.
  * GPU memory comes from nvidia-smi and therefore includes the CUDA context
    (~300-600 MB), which is what the model actually costs on a card.
  * units is whatever you want the per-unit cost expressed in (spots, patches,
    slides). Report the unit alongside the number or it means nothing.
"""
import argparse
import json
import os
import subprocess
import sys
import threading
import time

try:
    import psutil
except ImportError:
    sys.exit("pip install psutil")


def gpu_memory_for(pids):
    """MiB of GPU memory used by any pid in `pids`. 0 if no GPU / no nvidia-smi."""
    try:
        out = subprocess.check_output(
            ["nvidia-smi",
             "--query-compute-apps=pid,used_gpu_memory",
             "--format=csv,noheader,nounits"],
            stderr=subprocess.DEVNULL, timeout=5).decode()
    except Exception:
        return 0.0
    total = 0.0
    for line in out.strip().splitlines():
        if not line.strip():
            continue
        try:
            pid, mem = [p.strip() for p in line.split(",")]
            if int(pid) in pids:
                total += float(mem)
        except ValueError:
            continue
    return total


def gpu_utilization():
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=utilization.gpu",
             "--format=csv,noheader,nounits"],
            stderr=subprocess.DEVNULL, timeout=5).decode()
        return float(out.strip().splitlines()[0])
    except Exception:
        return None


class Sampler(threading.Thread):
    def __init__(self, proc, interval):
        super().__init__(daemon=True)
        self.proc = proc
        self.interval = interval
        self.stop_flag = threading.Event()
        self.peak_ram_mb = 0.0
        self.peak_gpu_mb = 0.0
        self.gpu_util = []
        self.n_samples = 0

    def run(self):
        try:
            root = psutil.Process(self.proc.pid)
        except psutil.NoSuchProcess:
            return

        while not self.stop_flag.is_set():
            try:
                procs = [root] + root.children(recursive=True)
                pids = set()
                ram = 0.0
                for p in procs:
                    try:
                        pids.add(p.pid)
                        # USS = memory that would be freed if this process died.
                        # Summing USS avoids counting shared pages (the parent's
                        # copy-on-write pages in every dataloader worker) N times.
                        try:
                            ram += p.memory_full_info().uss
                        except (psutil.AccessDenied, AttributeError):
                            ram += p.memory_info().rss
                    except (psutil.NoSuchProcess, psutil.ZombieProcess):
                        continue

                self.peak_ram_mb = max(self.peak_ram_mb, ram / 1024 ** 2)
                self.peak_gpu_mb = max(self.peak_gpu_mb, gpu_memory_for(pids))
                u = gpu_utilization()
                if u is not None:
                    self.gpu_util.append(u)
                self.n_samples += 1
            except psutil.NoSuchProcess:
                break
            self.stop_flag.wait(self.interval)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True,
                    help="name for this run, e.g. stnet_train_1epoch")
    ap.add_argument("--units", type=float, default=None,
                    help="number of items processed (e.g. spots), for per-unit cost")
    ap.add_argument("--unit-name", default="spot")
    ap.add_argument("--interval", type=float, default=0.5,
                    help="sampling interval in seconds")
    ap.add_argument("--out", default="efficiency.jsonl")
    ap.add_argument("cmd", nargs=argparse.REMAINDER)
    args = ap.parse_args()

    cmd = args.cmd[1:] if args.cmd and args.cmd[0] == "--" else args.cmd
    if not cmd:
        sys.exit("no command given -- put it after --")

    print(f"[profile] {args.tag}: {' '.join(cmd)}", flush=True)

    t0 = time.time()
    proc = subprocess.Popen(cmd)
    sampler = Sampler(proc, args.interval)
    sampler.start()
    returncode = proc.wait()
    sampler.stop_flag.set()
    sampler.join(timeout=5)
    elapsed = time.time() - t0

    util = sampler.gpu_util
    record = {
        "tag": args.tag,
        "cmd": cmd,
        "returncode": returncode,
        "wall_seconds": round(elapsed, 2),
        "peak_host_ram_mb": round(sampler.peak_ram_mb, 1),
        "peak_gpu_mem_mb": round(sampler.peak_gpu_mb, 1),
        "mean_gpu_util_pct": round(sum(util) / len(util), 1) if util else None,
        "median_gpu_util_pct": round(sorted(util)[len(util) // 2], 1) if util else None,
        "samples": sampler.n_samples,
        "sample_interval_s": args.interval,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    if args.units:
        record["units"] = args.units
        record["unit_name"] = args.unit_name
        record["ms_per_unit"] = round(1000 * elapsed / args.units, 3)
        record["units_per_second"] = round(args.units / elapsed, 2)

    with open(args.out, "a") as f:
        f.write(json.dumps(record) + "\n")

    print("\n" + "=" * 58)
    print(f"  {args.tag}")
    print("=" * 58)
    print(f"  wall time          {elapsed:10.1f} s")
    print(f"  peak host RAM      {record['peak_host_ram_mb']:10.1f} MB")
    print(f"  peak GPU memory    {record['peak_gpu_mem_mb']:10.1f} MB")
    if record["mean_gpu_util_pct"] is not None:
        print(f"  mean GPU util      {record['mean_gpu_util_pct']:10.1f} %")
    if args.units:
        print(f"  per {args.unit_name:<14} {record['ms_per_unit']:10.3f} ms")
        print(f"  throughput         {record['units_per_second']:10.2f} {args.unit_name}/s")
    print(f"  exit code          {returncode:10d}")
    print("=" * 58)
    print(f"  appended to {args.out}")

    sys.exit(returncode)


if __name__ == "__main__":
    main()
