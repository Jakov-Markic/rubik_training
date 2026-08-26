from pathlib import Path
from collections import Counter

root = Path('obb_dataset/labels/train')
files = sorted(root.glob('*.txt'))
print('files', len(files))
line_counts = []
classes = set()
for p in files[:50]:
    lines = [l.strip() for l in p.read_text().splitlines() if l.strip()]
    line_counts.append(len(lines))
    for line in lines:
        parts = line.split()
        classes.add(parts[0])
print('sample line counts', Counter(line_counts).most_common(20))
print('classes', sorted(classes))
if files:
    sample = files[0]
    print('sample file', sample)
    lines = [l for l in sample.read_text().splitlines() if l.strip()]
    print('first 12 lines:')
    for i, line in enumerate(lines[:12]):
        print(i+1, line)
