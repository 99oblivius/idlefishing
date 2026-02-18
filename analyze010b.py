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

# Detailed checks for skillbar 010 at top and bottom
print("=== Skillbar 010 at y=344-348 (top) detailed ===")
for y in range(344, 350):
    print(f"y={y}:")
    for x in range(780, 810):
        r, g, b = arr010[y, x, :3]
        if r + g + b > 30:
            print(f"  x={x}: R={r} G={g} B={b} gauge={is_gauge_pixel(r,g,b)}")

print()
print("=== Checking for any gauge pixels at y=343 ===")
y = 343
for x in range(770, 820):
    r, g, b = arr010[y, x, :3]
    if r + g + b > 60:
        print(f"  x={x}: R={r} G={g} B={b}")

print()
print("=== Skillbar 010 at y=752-756 (bottom) detailed ===")
for y in range(751, 758):
    print(f"y={y}:")
    for x in range(768, 796):
        r, g, b = arr010[y, x, :3]
        if r + g + b > 30:
            print(f"  x={x}: R={r} G={g} B={b} gauge={is_gauge_pixel(r,g,b)}")

print()
print("=== Progressbar 010 top check (y=428-438) ===")
for y in range(428, 440):
    found = []
    for x in range(720, 755):
        r, g, b = arr010[y, x, :3]
        if is_pb_pixel(r, g, b):
            found.append(x)
    if found:
        print(f"  y={y}: grey x={found[0]}-{found[-1]}")
    else:
        print(f"  y={y}: none")

print()
print("=== Progressbar 010 bottom check (y=672-682) ===")
for y in range(672, 682):
    found = []
    for x in range(720, 752):
        r, g, b = arr010[y, x, :3]
        if is_pb_pixel(r, g, b):
            found.append(x)
    if found:
        print(f"  y={y}: grey x={found[0]}-{found[-1]}")
    else:
        print(f"  y={y}: none")

print()
print("=== Progressbar 010 top - raw pixels at y=432 ===")
y = 432
for x in range(710, 760):
    r, g, b = arr010[y, x, :3]
    if r + g + b > 60:
        diff = max(abs(int(r)-int(g)), abs(int(g)-int(b)), abs(int(r)-int(b)))
        print(f"  x={x}: R={r} G={g} B={b} pb={is_pb_pixel(r,g,b)}")
