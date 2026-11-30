import os, re, glob

def read_text(path):
    """Read a file, detecting encoding from BOM. Handles UTF-8, UTF-16 LE/BE,
    and falls back to latin-1 (which never fails)."""
    with open(path, "rb") as f:
        raw = f.read()
    if raw[:3] == b'\xef\xbb\xbf':
        return raw[3:].decode('utf-8', errors='replace')
    if raw[:2] == b'\xff\xfe':
        return raw[2:].decode('utf-16-le', errors='replace')
    if raw[:2] == b'\xfe\xff':
        return raw[2:].decode('utf-16-be', errors='replace')
    for enc in ('utf-8', 'utf-16', 'latin-1'):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode('utf-8', errors='replace')

logs = sorted(glob.glob("outputs/step8_*.log"))
print(f"Found {len(logs)} log files")
print()

# Deduplicate by run name (in case there are 34 files from two loop runs)
seen = {}
for path in logs:
    run = os.path.basename(path).replace("step8_", "").replace("childstart_", "").replace("_best", "").replace(".log", "")
    # Keep only the first occurrence per run name; if files differ in size, keep the larger one
    if run in seen:
        if os.path.getsize(path) > os.path.getsize(seen[run]):
            seen[run] = path
    else:
        seen[run] = path

print(f"{'Run':<12} {'V_Gate':<8} {'B_Gate':<8} {'Eval':<10} {'ckpt_QG':>10} {'ckpt_Ret':>10} {'rule_QG':>10} {'rule_Ret':>10}")
print("-" * 90)

for run in sorted(seen.keys()):
    path = seen[run]
    text = read_text(path)

    # Gate check verdicts — substring search (handles whitespace variations)
    v_gate = "V_?"
    if re.search(r'"vendored_gate_passed"\s*:\s*true', text):
        v_gate = "V_PASS"
    elif re.search(r'"vendored_gate_passed"\s*:\s*false', text):
        v_gate = "V_FAIL"

    b_gate = "B_?"
    if re.search(r'"behavioral_gate_passed"\s*:\s*true', text):
        b_gate = "B_PASS"
    elif re.search(r'"behavioral_gate_passed"\s*:\s*false', text):
        b_gate = "B_FAIL"

    # Eval status + numbers
    eval_status = "no_eval"
    ckpt_qg = ckpt_ret = rule_qg = rule_ret = "n/a"

    if "Traceback" in text or "ModuleNotFoundError" in text:
        eval_status = "EVAL_ERR"
    elif '"quality_gain_mean"' in text:
        eval_status = "EVAL_OK"
        m = re.search(r'"checkpoint":\s*\{[^}]*?"quality_gain_mean":\s*([-\d.eE]+)', text, re.DOTALL)
        if m: ckpt_qg = f"{float(m.group(1)):.4f}"
        m = re.search(r'"checkpoint":\s*\{[^}]*?"return_mean":\s*([-\d.eE]+)', text, re.DOTALL)
        if m: ckpt_ret = f"{float(m.group(1)):.4f}"
        m = re.search(r'"rule_based":\s*\{[^}]*?"quality_gain_mean":\s*([-\d.eE]+)', text, re.DOTALL)
        if m: rule_qg = f"{float(m.group(1)):.4f}"
        m = re.search(r'"rule_based":\s*\{[^}]*?"return_mean":\s*([-\d.eE]+)', text, re.DOTALL)
        if m: rule_ret = f"{float(m.group(1)):.4f}"

    print(f"{run:<12} {v_gate:<8} {b_gate:<8} {eval_status:<10} {ckpt_qg:>10} {ckpt_ret:>10} {rule_qg:>10} {rule_ret:>10}")
