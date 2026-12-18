
"""Run the deterministic MABA comparison locally, one batch at a time."""

import argparse
from datetime import datetime
from pathlib import Path
import subprocess
import sys


# Each entry is (simulations per alpha, simulations per subprocess).
EXPERIMENTS = {50: (100, 10)}
ALPHAS = ("1", "0.5", "0.1")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--agents", type=int, choices=EXPERIMENTS, nargs="+", default=[5, 10])
    parser.add_argument("--alpha", choices=ALPHAS, nargs="+", default=ALPHAS)
    parser.add_argument("--policy", choices=("SubsetTS", "TS", "both"), default="SubsetTS",
                        help="TS is the existing Count-TS policy. Default: SubsetTS.")
    parser.add_argument("--setting-5", default="MABA_5IncUni", help="Hydra setting for 5 agents.")
    parser.add_argument("--setting-10", default="MABA_10IncUni", help="Hydra setting for 10 agents.")
    parser.add_argument("--smoke-test", action="store_true",
                        help="Run one simulation of 100 rounds per selected configuration.")
    args = parser.parse_args()

    project = Path(__file__).resolve().parent
    if not (project / "run_linear_game.py").is_file():
        parser.error("Place this file next to run_linear_game.py in your project directory.")

    settings = {50: args.setting_50}
    policies = ("SubsetTS", "TS") if args.policy == "both" else (args.policy,)
    max_round = 100 if args.smoke_test else 10_000
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output_root = Path("outputs") / "local_maba" / run_id

    for num_agents in dict.fromkeys(args.agents):
        total_sims, batch_size = (1, 1) if args.smoke_test else EXPERIMENTS[num_agents]
        for alpha in dict.fromkeys(args.alpha):
            for policy in policies:
                for first_seed in range(0, total_sims, batch_size):
                    num_sim = min(batch_size, total_sims - first_seed)
                    batch_dir = (output_root / f"agents_{num_agents}" / f"alpha_{alpha}"
                                 / policy / f"seed_{first_seed:04d}")
                    command = [
                        sys.executable,
                        "run_linear_game.py",
                        f"setting={settings[num_agents]}",
                        f"setting.num_agent={num_agents}",
                        f"setting.init_seed_id={first_seed}",
                        f"num_sim={num_sim}",
                        f"max_round={max_round}",
                        "reward_generator=bernoulli_dir",
                        f"reward_generator.alpha={alpha}",
                        f"policy={policy}",
                        "wandb_mode=online",
                        f"hydra.run.dir={batch_dir.as_posix()}",
                    ]
                    print(f"{policy}, N={num_agents}, alpha={alpha}, seeds "
                          f"{first_seed}-{first_seed + num_sim - 1}", flush=True)
                    try:
                        subprocess.run(command, cwd=project, check=True)
                    except subprocess.CalledProcessError as error:
                        raise SystemExit(f"Batch failed with exit code {error.returncode}. "
                                         f"Hydra output directory: {batch_dir}") from None

    print(f"Finished. Hydra outputs: {output_root}")


if __name__ == "__main__":
    main()



