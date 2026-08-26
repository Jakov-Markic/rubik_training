from pathlib import Path

root = Path(r"C:\Users\User\Desktop\SolveMeCube\rubik_training\detect_dataset_final\pseudo_labels\labels\train")
files = sorted(root.glob("real_cube_*.txt"))

bad = []
for p in files:
    parts = p.read_text(encoding="utf-8").strip().split()
    if len(parts) < 5 + 8 * 3:
        bad.append((p.name, "short", 0))
        continue
    vals = [float(v) for v in parts]
    visible = 0
    for i in range(5, len(vals), 3):
        if int(vals[i + 2]) > 0:
            visible += 1
    if visible < 4:
        bad.append((p.name, visible, 0))

print(f"total_labels={len(files)}")
print(f"needs_cleanup={len(bad)}")
for item in bad[:100]:
    print(item[0], item[1])
