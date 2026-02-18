#!/usr/bin/env python3
from PIL import Image
import numpy as np

img010 = Image.open("/home/livia/idlefishing/training_data/images/train/skillbar_010_f001.png")
arr010 = np.array(img010)

def is_gauge_pixel(r, g, b):
    if b > 120 and b > r+20 and b > g+10: return True
    if b > 100 and r > 40 and b > g+50: return True
    if r > 180 and g > 170 and b > 180: return True
    return False

def is_pb_pixel(r, g, b):
    diff = max(abs(int(r)-int(g)), abs(int(g)-int(b)), abs(int(r)-int(b)))
    if diff < 30 and r > 50 and r < 220: return True
    if g > r+20 and g > b+10 and g > 60: return True
    return False

# Check skillbar top (y=340-350)
print("=== Skillbar 010 top check (y=340-352) ===")
for y in range(340, 353):
    found = []
    for x in range(770, 820):
        r, g, b = arr010[y, x, :3]
        if is_gauge_pixel(r, g, b):
            found.append(x)
    if found:
        print(f"  y={y}: x={found[0]}-{found[-1]} (n={len(found)})")
    else:
        print(f"  y={y}: none")

print()
print("=== Skillbar 010 bottom check (y=750-770) ===")
for y in range(750, 772):
    found = []
    for x in range(760, 810):
        r, g, b = arr010[y, x, :3]
        if is_gauge_pixel(r, g, b):
            found.append(x)
    if found:
        print(f"  y={y}: x={found[0]}-{found[-1]} (n={len(found)})")
    else:
        print(f"  y={y}: none")

print()
print("=== Progressbar 010 analysis ===")
# JSON progressbar: x~716-752, y~432-680
# Expected center: x~734 at y~432, x~731 at y~679

pb_edges = []
for y in range(425, 690):
    center_x = 733
    search_min = max(0, center_x - 30)
    search_max = min(1392, center_x + 30)

    found = []
    for x in range(search_min, search_max):
        r, g, b = arr010[y, x, :3]
        if is_pb_pixel(r, g, b):
            found.append(x)

    if len(found) >= 2:
        pb_edges.append((y, found[0], found[-1]))

if pb_edges:
    print(f"First: y={pb_edges[0][0]}, left={pb_edges[0][1]}, right={pb_edges[0][2]}")
    print(f"Last:  y={pb_edges[-1][0]}, left={pb_edges[-1][1]}, right={pb_edges[-1][2]}")

    ly = np.array([e[0] for e in pb_edges])
    lx = np.array([e[1] for e in pb_edges])
    rx = np.array([e[2] for e in pb_edges])

    left_fit = np.polyfit(ly, lx, 1)
    right_fit = np.polyfit(ly, rx, 1)

    print(f"Left fit: x = {left_fit[0]:.4f}*y + {left_fit[1]:.2f}")
    print(f"Right fit: x = {right_fit[0]:.4f}*y + {right_fit[1]:.2f}")
    print(f"Avg width: {np.mean(rx-lx):.1f}px")

    print("\nSample every 20 rows:")
    for y, le, re in pb_edges[::20]:
        print(f"  y={y}: left={le}, right={re}, width={re-le}")

    y_top = pb_edges[0][0]
    y_bot = pb_edges[-1][0]
    tl = np.polyval(left_fit, y_top)
    tr = np.polyval(right_fit, y_top)
    bl = np.polyval(left_fit, y_bot)
    br = np.polyval(right_fit, y_bot)
    print(f"\nCorners from fit:")
    print(f"TL: ({tl:.1f}, {y_top})")
    print(f"TR: ({tr:.1f}, {y_top})")
    print(f"BR: ({br:.1f}, {y_bot})")
    print(f"BL: ({bl:.1f}, {y_bot})")
