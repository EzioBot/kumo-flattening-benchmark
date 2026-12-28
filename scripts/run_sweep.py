"""
scripts/run_sweep.py
Config-driven experiment orchestrator for conference submission.
Runs:
  1. Multi-dataset benchmark (rel-trial, rel-f1, rel-stack)
  2. Multi-seed runs (42, 43, 44) for mean +/- std reporting
  3. Matched estimator baselines (KumoTabular est=1 vs KumoRelational est=1) + full (est=8)
  4. Fan-out truncation sweep (max_neighbors in {4, 8, 16, 32})
"""
import argparse
import subprocess
import sys
import yaml


def run_cmd(cmd):
    print(f"\n>>> Running: {' '.join(cmd)}")
    subprocess.run(cmd, check=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/benchmark_config.yaml")
    parser.add_argument("--dry-run", action="store_true", help="Print commands without executing.")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    log_csv = cfg["logging"]["csv_path"]
    seeds = cfg.get("seeds", [42])

    for dataset, dcfg in cfg["datasets"].items():
        task = dcfg["task"]
        eval_split = dcfg.get("eval_split", "val")
        for seed in seeds:
            # 1. GBDT baselines (LightGBM + XGBoost)
            cmds = [
                [sys.executable, "src/run_gbdt.py", "--dataset", dataset, "--task", task, "--eval-split", eval_split, "--seed", str(seed), "--log-csv", log_csv],
                # 2. Matched KumoTabular (num_estimators=1)
                [sys.executable, "src/run_tabular.py", "--dataset", dataset, "--task", task, "--eval-split", eval_split, "--num-estimators", "1", "--seed", str(seed), "--log-csv", log_csv],
                # 3. Full KumoTabular (num_estimators=8)
                [sys.executable, "src/run_tabular.py", "--dataset", dataset, "--task", task, "--eval-split", eval_split, "--num-estimators", "8", "--seed", str(seed), "--log-csv", log_csv],
            ]
            # 4. KumoRelational fan-out sweep
            for k in dcfg.get("max_neighbors_sweep", [16]):
                cmds.append([
                    sys.executable, "src/run_relational.py",
                    "--dataset", dataset, "--task", task, "--eval-split", eval_split,
                    "--num-estimators", str(dcfg.get("num_estimators_relational", 1)),
                    "--max-neighbors", str(k),
                    "--seed", str(seed),
                    "--log-csv", log_csv,
                ])

            for cmd in cmds:
                if args.dry_run:
                    print("[DRY RUN]", " ".join(cmd))
                else:
                    run_cmd(cmd)


if __name__ == "__main__":
    main()
