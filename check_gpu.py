#!/usr/bin/env python3
"""
Monitor GPU usage - works in WSL2 when nvidia-smi process list doesn't
"""
import subprocess
import torch
import time
import sys

def get_nvidia_smi_stats():
    """Parse nvidia-smi for memory and utilization"""
    try:
        result = subprocess.run(
            ['nvidia-smi', '--query-gpu=memory.used,memory.total,utilization.gpu,utilization.memory,temperature.gpu,power.draw',
             '--format=csv,noheader,nounits'],
            capture_output=True, text=True, check=True
        )
        values = result.stdout.strip().split(', ')
        return {
            'memory_used_mb': float(values[0]),
            'memory_total_mb': float(values[1]),
            'gpu_util_pct': float(values[2]),
            'mem_util_pct': float(values[3]),
            'temp_c': float(values[4]),
            'power_w': float(values[5])
        }
    except Exception as e:
        return None

def get_torch_stats():
    """Get PyTorch memory stats"""
    if not torch.cuda.is_available():
        return None

    return {
        'allocated_gb': torch.cuda.memory_allocated() / 1024**3,
        'reserved_gb': torch.cuda.memory_reserved() / 1024**3,
        'max_allocated_gb': torch.cuda.max_memory_allocated() / 1024**3,
    }

def print_stats(watch=False):
    """Print GPU stats"""
    if watch:
        print("\033[2J\033[H")  # Clear screen

    print("=" * 70)
    print("GPU MONITORING (works in WSL2)")
    print("=" * 70)

    # nvidia-smi stats
    smi = get_nvidia_smi_stats()
    if smi:
        print(f"\n📊 nvidia-smi:")
        print(f"  VRAM:     {smi['memory_used_mb']:.0f} / {smi['memory_total_mb']:.0f} MB ({smi['memory_used_mb']/smi['memory_total_mb']*100:.1f}%)")
        print(f"  GPU Load: {smi['gpu_util_pct']:.0f}%")
        print(f"  Mem Load: {smi['mem_util_pct']:.0f}%")
        print(f"  Temp:     {smi['temp_c']:.0f}°C")
        print(f"  Power:    {smi['power_w']:.0f}W")

        # Activity indicator
        if smi['gpu_util_pct'] > 50:
            print(f"  Status:   🔥 TRAINING (high GPU load)")
        elif smi['gpu_util_pct'] > 10:
            print(f"  Status:   ⚡ ACTIVE (moderate GPU load)")
        elif smi['power_w'] > 50:
            print(f"  Status:   ⏳ BUSY (high power, loading data?)")
        else:
            print(f"  Status:   💤 IDLE")

    # PyTorch stats
    torch_stats = get_torch_stats()
    if torch_stats:
        print(f"\n🔥 PyTorch (this process only):")
        print(f"  Allocated: {torch_stats['allocated_gb']:.2f} GB")
        print(f"  Reserved:  {torch_stats['reserved_gb']:.2f} GB")
        print(f"  Peak:      {torch_stats['max_allocated_gb']:.2f} GB")

    print("\n" + "=" * 70)

    if watch:
        print("\nPress Ctrl+C to stop monitoring...")

if __name__ == '__main__':
    watch_mode = '--watch' in sys.argv or '-w' in sys.argv

    if watch_mode:
        try:
            while True:
                print_stats(watch=True)
                time.sleep(1)
        except KeyboardInterrupt:
            print("\n\nMonitoring stopped.")
    else:
        print_stats(watch=False)
        print("\nTip: Run with --watch to continuously monitor")
