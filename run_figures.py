from pathlib import Path
import os, subprocess, sys

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
WAVE = SRC / "planetary_waves"
REGION = WAVE / "two_region_mechanism_profiles_20261021"
ERA = SRC / "era5"
SCRIPTS = {
    "2": REGION / "plot_fig2_daily_points_centered.py",
    "3": WAVE / "plot_figure3_two_storms_20261203.py",
    "4": ERA / "plot_figure4_two_storms_20261203.py",
    "5": ERA / "plot_figure5_windkey_20261205.py",
}
if len(sys.argv) != 2 or sys.argv[1] not in (*SCRIPTS, "all"):
    raise SystemExit("Usage: python run_figures.py 2|3|4|5|all")
env = os.environ.copy()
paths = [str(WAVE), str(REGION), str(ERA)]
if env.get("PYTHONPATH"):
    paths.append(env["PYTHONPATH"])
env["PYTHONPATH"] = os.pathsep.join(paths)
choices = SCRIPTS if sys.argv[1] == "all" else [sys.argv[1]]
for number in choices:
    print(f"Running Figure {number}...", flush=True)
    subprocess.run([sys.executable, str(SCRIPTS[number])], cwd=SRC, env=env, check=True)
