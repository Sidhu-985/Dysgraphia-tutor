import os
path = "outputs/step8_childstart_A_0_best.log"
print(f"File exists: {os.path.exists(path)}")
print(f"File size: {os.path.getsize(path)} bytes")
with open(path, "rb") as f:
    raw = f.read()
print(f"First 50 bytes (hex): {raw[:50].hex()}")
print(f"First 200 chars (decoded as utf-8 with errors=replace): {raw[:200].decode('utf-8', errors='replace')!r}")
