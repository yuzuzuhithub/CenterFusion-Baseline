# Experiment Status Report

## Overview
Three experiments are being conducted to analyze the contribution of Radar in 3D Object Detection.
The experiments use the `mini_val` split (which appears to contain ~20k samples, likely the full validation set or a large subset).

### 1. Ablation A: Vision Only (Baseline)
- **Status:** Inference Complete. Evaluation Re-running.
- **Goal:** Establish performance baseline without Radar.
- **Expected Metrics:** Lower mAP and NDS specifically for velocity and distance estimation.
- **Results Location:** `metrics_a_final.txt` (pending).

### 2. Ablation B: Radar (1 Sweep)
- **Status:** Inference In-Progress (Started ~15:32).
- **Configuration:** Uses point clouds from the current frame only.
- **Goal:** Assess impact of sparse Radar data.
- **Progress:** Inference running for >45 mins. Nearing completion.
- **Results Location:** `metrics_b.txt` (will be generated).

### 3. Baseline: Radar (6 Sweeps)
- **Status:** Inference In-Progress (Started ~15:56).
- **Configuration:** Uses accumulated point clouds from 6 sweeps (richer density).
- **Goal:** Compare dense Radar integration (CenterFusion default).
- **Progress:** Inference running for ~20 mins. Expected to finish ~16:45.
- **Results Location:** `metrics_baseline.txt` (will be generated).

## Automated Monitoring
A monitoring script `monitor_ablation.py` is running in the background (PID checks).
It will:
1. Wait for experiments to finish.
2. Automatically run `final_eval.py` for each.
3. Parse the numeric results (mAP, NDS).
4. Save the final comparison to `ablation_summary_final.txt`.

## How to Check Progress
You can check the live status by running:
```bash
tail -f monitor_log.txt
```
To check experiment logs:
```bash
tail -n 20 output_b.log        # For Ablation B
tail -n 20 baseline_run_log.txt # For Baseline
```

## Results Table (Template)
Once finished, the results will fill this table:

| Experiment | mAP | NDS |
|------------|-----|-----|
| Ablation A (Vision) | *Pending* | *Pending* |
| Ablation B (Radar 1) |*Pending* | *Pending* |
| Baseline (Radar 6) | *Pending* | *Pending* |

**Note:** The process is computationally intensive due to the large validation set size (20k samples). Estimated completion time: ~17:00.
