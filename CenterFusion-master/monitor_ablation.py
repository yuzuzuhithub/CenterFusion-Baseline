import time
import os
import subprocess
import re
import sys

def get_pids(pattern):
    try:
        pids = subprocess.check_output(["pgrep", "-f", pattern]).decode().strip().split('\n')
        return [int(p) for p in pids if p]
    except subprocess.CalledProcessError:
        return []

def run_eval(exp_dir, output_file):
    json_path = os.path.join(exp_dir, "results_nuscenes_det_mini_val.json")
    if not os.path.exists(json_path):
        print(f"Error: {json_path} not found.")
        return

    cmd = f"python final_eval.py {json_path} > {output_file} 2>&1"
    print(f"Running eval for {exp_dir}...")
    subprocess.run(cmd, shell=True)
    print(f"Eval finished. Results saved to {output_file}")

def parse_metrics(output_file):
    metrics = {}
    if not os.path.exists(output_file):
        return metrics
    
    with open(output_file, 'r') as f:
        content = f.read()
        
    # Example parsing logic based on standard nuScenes output
    # mAP: 0.xxxx
    # NDS: 0.xxxx
    
    map_match = re.search(r'mAP:\s+([0-9.]+)', content)
    nds_match = re.search(r'NDS:\s+([0-9.]+)', content)
    
    if map_match:
        metrics['mAP'] = float(map_match.group(1))
    if nds_match:
        metrics['NDS'] = float(nds_match.group(1))
        
    return metrics

def check_process_running(pid):
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False

def get_pid_by_pattern(pattern):
    try:
        output = subprocess.check_output(["pgrep", "-f", pattern]).decode().strip()
        pids = output.split('\n')
        # Filter purely numeric PIDs and exclude the script itself if matched
        valid_pids = [int(p) for p in pids if p.isdigit()]
        # remove self pid if running
        my_pid = os.getpid()
        if my_pid in valid_pids:
            valid_pids.remove(my_pid)
        return valid_pids[0] if valid_pids else None
    except subprocess.CalledProcessError:
        return None

# PIDs from previous checks - Replaced with dynamic check
pid_b = get_pid_by_pattern("ablation_b_radar_1sweep")
pid_baseline = get_pid_by_pattern("baseline_fusion_6sweeps")
pid_eval_a = get_pid_by_pattern("final_eval.py.*ablation_a_vision_only")

print(f"Monitoring PIDs: A_eval={pid_eval_a}, B={pid_b}, Baseline={pid_baseline}", flush=True)

print("Starting monitoring script...", flush=True)

# 1. Wait for Ablation A eval to finish (if still running)
if pid_eval_a:
    while check_process_running(pid_eval_a):
        print(f"Waiting for Ablation A evaluation (PID {pid_eval_a}) to finish...", flush=True)
        time.sleep(30)
else:
    print("Ablation A evaluation process not found (maybe finished).", flush=True)
print("Ablation A evaluation finished.", flush=True)

# 2. Wait for Ablation B
if pid_b:
    while check_process_running(pid_b):
        print(f"Waiting for Ablation B inference (PID {pid_b}) to finish...", flush=True)
        time.sleep(60)
else:
    print("Ablation B process not found (maybe finished or failed). check output_b.log", flush=True)

print("Ablation B inference finished. Running evaluation...", flush=True)
run_eval("exp/ddd/ablation_b_radar_1sweep", "metrics_b.txt")

# 3. Wait for Baseline
if pid_baseline:
    while check_process_running(pid_baseline):
        print(f"Waiting for Baseline inference (PID {pid_baseline}) to finish...", flush=True)
        time.sleep(60)
else:
    print("Baseline process not found.", flush=True)

print("Baseline inference finished. Running evaluation...", flush=True)
run_eval("exp/ddd/baseline_fusion_6sweeps", "metrics_baseline.txt")

# 4. Summarize
print("\n--- Final Summary ---")
metrics_a = parse_metrics("metrics_a_final.txt")
metrics_b = parse_metrics("metrics_b.txt")
metrics_baseline = parse_metrics("metrics_baseline.txt")

print(f"{'Experiment':<25} | {'mAP':<10} | {'NDS':<10}")
print("-" * 50)
print(f"{'Ablation A (Vision)':<25} | {metrics_a.get('mAP', 'N/A'):<10} | {metrics_a.get('NDS', 'N/A'):<10}")
print(f"{'Ablation B (Radar 1)':<25} | {metrics_b.get('mAP', 'N/A'):<10} | {metrics_b.get('NDS', 'N/A'):<10}")
print(f"{'Baseline (Radar 6)':<25} | {metrics_baseline.get('mAP', 'N/A'):<10} | {metrics_baseline.get('NDS', 'N/A'):<10}")

with open("ablation_summary_final.txt", "w") as f:
    f.write(f"{'Experiment':<25} | {'mAP':<10} | {'NDS':<10}\n")
    f.write("-" * 50 + "\n")
    f.write(f"{'Ablation A (Vision)':<25} | {metrics_a.get('mAP', 'N/A'):<10} | {metrics_a.get('NDS', 'N/A'):<10}\n")
    f.write(f"{'Ablation B (Radar 1)':<25} | {metrics_b.get('mAP', 'N/A'):<10} | {metrics_b.get('NDS', 'N/A'):<10}\n")
    f.write(f"{'Baseline (Radar 6)':<25} | {metrics_baseline.get('mAP', 'N/A'):<10} | {metrics_baseline.get('NDS', 'N/A'):<10}\n")

print("Done.")
