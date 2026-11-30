"""Run gate_check.py and eval_in_main_env.py for one checkpoint and write a UTF-8 log."""
import subprocess, sys, os
from pathlib import Path

run = sys.argv[1]            # e.g. childstart_A_0_best
tutor_root = sys.argv[2]
episodes = sys.argv[3] if len(sys.argv) > 3 else "200"

checkpoint = f"exports/{run}.pt"
log_path = f"outputs/step8_{run}.log"

# Set PYTHONPATH for the subprocess
env = os.environ.copy()
env["PYTHONPATH"] = f"{tutor_root}/source/dysgraphia_rl;{tutor_root}/source/backend;" + env.get("PYTHONPATH", "")

lines = [f"=== {run} ===", ""]

# Run gate_check.py
result = subprocess.run(
    [sys.executable, "tutor_integration/gate_check.py",
     "--checkpoint", checkpoint, "--tutor_root", tutor_root],
    capture_output=True, text=True, encoding="utf-8", errors="replace", env=env
)
lines.append(result.stdout)
if result.stderr:
    lines.append("")
    lines.append("--- gate_check stderr ---")
    lines.append(result.stderr)

lines.append("")

# Run eval_in_main_env.py
result = subprocess.run(
    [sys.executable, "tutor_integration/eval_in_main_env.py",
     "--checkpoint", checkpoint, "--tutor_root", tutor_root,
     "--episodes", episodes],
    capture_output=True, text=True, encoding="utf-8", errors="replace", env=env
)
lines.append(result.stdout)
if result.stderr:
    lines.append("")
    lines.append("--- eval_in_main_env stderr ---")
    lines.append(result.stderr)

# Write the log as UTF-8 (no BOM, no PowerShell interference)
with open(log_path, "w", encoding="utf-8", newline="\n") as f:
    f.write("\n".join(lines))

print(f"done: {run}")
