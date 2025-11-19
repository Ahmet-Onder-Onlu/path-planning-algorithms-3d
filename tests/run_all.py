import json
import itertools
import os
import shutil
import subprocess
from datetime import datetime


GLOBAL_ALGORITHMS = ["Dijkstra", "A*", "Theta*", "LazyTheta*", "D*Lite", "Dubins-A*"]
LOCAL_ALGORITHMS = ["PPF", "ImprovedDWA", "DubinsVFH", "None"]

TEMPLATE_PATH = os.path.join("tests", "params_template.json")
RESULTS_DIR = os.path.join("tests", "results")


def ensure_template():
    if os.path.exists(TEMPLATE_PATH):
        return
    os.makedirs(os.path.dirname(TEMPLATE_PATH), exist_ok=True)
    shutil.copy("examples/example_params.json", TEMPLATE_PATH)


def load_template():
    ensure_template()
    with open(TEMPLATE_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def main():
    template = load_template()
    os.makedirs(RESULTS_DIR, exist_ok=True)
    log_path = os.path.join(RESULTS_DIR, "run_log.txt")
    log = open(log_path, "a", encoding="utf-8")
    log.write(f"\n=== Batch run @ {datetime.now()} ===\n")

    for g, l in itertools.product(GLOBAL_ALGORITHMS, LOCAL_ALGORITHMS):
        cfg = json.loads(json.dumps(template))
        cfg["global_algorithm"] = g
        cfg["local_algorithm"] = "" if l == "None" else l
        cfg["show_plot"] = False
        cfg["visualization_mode"] = "simulation"
        cfg["dynamic_mode"] = "off"
        cfg_name = f"tmp_{g}_{l}".replace("*", "star").replace(" ", "")
        cfg_path = os.path.join("tests", f"{cfg_name}.json")
        with open(cfg_path, "w", encoding="utf-8") as f:
            json.dump(cfg, f, indent=2)

        tag = f"{g}_{l}".replace("*", "star").replace(" ", "")
        try:
            subprocess.run(
                ["python", "run.py", "--params", cfg_path, "--show_plot", "false"],
                check=True,
            )
            moved = False
            if os.path.exists("simulation.mp4"):
                shutil.move("simulation.mp4", os.path.join(RESULTS_DIR, f"{tag}.mp4"))
                moved = True
            if os.path.exists("simulation.gif"):
                shutil.move("simulation.gif", os.path.join(RESULTS_DIR, f"{tag}.gif"))
                moved = True
            log.write(f"[OK] {tag}{' (no animation)' if not moved else ''}\n")
        except subprocess.CalledProcessError as exc:
            log.write(f"[FAIL] {tag}: {exc}\n")
        finally:
            if os.path.exists(cfg_path):
                os.remove(cfg_path)

    log.close()
    print(f"Done. Check {RESULTS_DIR} and run_log.txt for details.")


if __name__ == "__main__":
    main()
