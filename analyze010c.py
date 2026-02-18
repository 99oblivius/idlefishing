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

# Summary of findings so far for image 010:
# SKILLBAR:
# - First gauge pixels at y=345: x=787-800 (13px wide at top)
# - At y=344: no gauge pixels (just faint blue glow R~29,G~24,B~66)
# - Last gauge pixels at y=754: x=775-785 (11px wide at bottom)
# - y=755: no gauge pixels (transition to background at R=29,G=23,B=64)
#
# PROGRESSBAR:
# - First grey at y=435: x=735-741 (6px, fading in)
# - Strong grey from y=436+: x=730-744
# - Last grey at y=675: x=731-737 (6px, fading)
# - y=676: no grey
#
# But wait - I need to check if the progressbar top really starts at y=435
# The original JSON had y=432 as top. Let me check y=432-435 more carefully
# and also check for any glow/border at y=432-434

print("=== Progressbar 010 top detailed (y=430-440) ===")
for y in range(430, 442):
    print(f"y={y}:")
    for x in range(720, 755):
        r, g, b = arr010[y, x, :3]
        if r + g + b > 60:
            diff = max(abs(int(r)-int(g)), abs(int(g)-int(b)), abs(int(r)-int(b)))
            print(f"  x={x}: R={r} G={g} B={b} pb={is_pb_pixel(r,g,b)}")

print()
print("=== Progressbar 010 bottom detailed (y=671-677) ===")
for y in range(671, 678):
    print(f"y={y}:")
    for x in range(720, 750):
        r, g, b = arr010[y, x, :3]
        if r + g + b > 60:
            diff = max(abs(int(r)-int(g)), abs(int(g)-int(b)), abs(int(r)-int(b)))
            print(f"  x={x}: R={r} G={g} B={b} pb={is_pb_pixel(r,g,b)}")

print()
print("=== Progressbar 010 green area check ===")
# The progressbar should have green fill at the bottom
# From the crop image, green was visible at the bottom of the progressbar
# Let me check for green pixels in a wide range
for y in range(630, 680):
    for x in range(720, 755):
        r, g, b = arr010[y, x, :3]
        if g > r+20 and g > b+10 and g > 60:
            print(f"y={y}, x={x}: R={r} G={g} B={b} (GREEN)")
            break

print()
print("=== Skillbar 010 full edge trace ===")
skill_edges = []
for y in range(344, 756):
    # Expected center based on fit: x = -0.035*y + 800
    center_x = -0.035*y + 800
    search_min = max(0, int(center_x) - 35)
    search_max = min(1392, int(center_x) + 35)

    found = []
    for x in range(search_min, search_max):
        r, g, b = arr010[y, x, :3]
        if is_gauge_pixel(r, g, b):
            found.append(x)

    if len(found) >= 3:
        skill_edges.append((y, found[0], found[-1]))

if skill_edges:
    ly = np.array([e[0] for e in skill_edges])
    lx = np.array([e[1] for e in skill_edges])
    rx = np.array([e[2] for e in skill_edges])

    left_fit = np.polyfit(ly, lx, 1)
    right_fit = np.polyfit(ly, rx, 1)

    print(f"Left fit: x = {left_fit[0]:.4f}*y + {left_fit[1]:.2f}")
    print(f"Right fit: x = {right_fit[0]:.4f}*y + {right_fit[1]:.2f}")
    print(f"Avg width: {np.mean(rx-lx):.1f}px")

    y_top = skill_edges[0][0]
    y_bot = skill_edges[-1][0]

    tl = np.polyval(left_fit, y_top)
    tr = np.polyval(right_fit, y_top)
    bl = np.polyval(left_fit, y_bot)
    br = np.polyval(right_fit, y_bot)

    print(f"\nCorners:")
    print(f"TL (from fit): ({tl:.1f}, {y_top})")
    print(f"TR (from fit): ({tr:.1f}, {y_top})")
    print(f"BR (from fit): ({br:.1f}, {y_bot})")
    print(f"BL (from fit): ({bl:.1f}, {y_bot})")
    print(f"\nActual observed at top row y={y_top}:")
    print(f"  left={skill_edges[0][1]}, right={skill_edges[0][2]}")
    print(f"Actual observed at bottom row y={y_bot}:")
    print(f"  left={skill_edges[-1][1]}, right={skill_edges[-1][2]}")

    print("\nSample every 30:")
    for y, le, re in skill_edges[::30]:
        print(f"  y={y}: {le}-{re} (w={re-le})")
