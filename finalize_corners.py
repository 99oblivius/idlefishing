#!/usr/bin/env python3
"""
Final corner analysis summary for images 009 and 010.
"""
from PIL import Image
import numpy as np

print("=" * 60)
print("IMAGE 009 FINAL CORNERS")
print("=" * 60)

# PROGRESSBAR 009
# Grey content at y=0: x=133-158
# Grey content at y=380: x=255-271 (strong), y=381: fading
# Linear fit: left = 0.3179*y + 132.70, right = 0.3072*y + 157.80
print("\nPROGRESSBAR 009 (class 2):")
pb009_tl = [133.0, 0.0]
pb009_tr = [158.0, 0.0]
pb009_br = [272.0, 380.0]
pb009_bl = [253.0, 380.0]
print(f"  TL: {pb009_tl}")
print(f"  TR: {pb009_tr}")
print(f"  BR: {pb009_br}")
print(f"  BL: {pb009_bl}")

# SKILLBAR 009
# Blue/white content detected from y=0 to y=480
# At y=0: x=227-255 (left blue and right purple borders)
# At y=479: x=352-371 (last visible gauge pixels)
# Left fit: x = 0.2640*y + 225.78
# Right fit: x = 0.2397*y + 256.14
print("\nSKILLBAR 009 (class 1):")
sb009_tl = [227.0, 0.0]
sb009_tr = [255.0, 0.0]
sb009_br = [371.0, 479.0]
sb009_bl = [352.0, 479.0]
print(f"  TL: {sb009_tl}")
print(f"  TR: {sb009_tr}")
print(f"  BR: {sb009_br}")
print(f"  BL: {sb009_bl}")

print()
print("=" * 60)
print("IMAGE 010 FINAL CORNERS")
print("=" * 60)

# SKILLBAR 010
# Blue/white/purple content from y=345 to y=754
# At y=345: x=787-800 (first strong blue)
# At y=754: x=775-785 (last gauge pixels, purple-only bottom)
# Linear fit: left = -0.0324*y + 796.19, right = -0.0354*y + 813.58
# Average width: 15.8px
#
# BUT: at y=344, there are only faint glow pixels (R=29,G=24,B=66)
# These don't meet gauge threshold - they are outer glow.
# So the actual gauge content starts at y=345.
#
# At y=344 the pixels show: R=29,G=24,B=66 - dark blue glow, not actual gauge border.
# The gauge TOP starts at y=345.
#
# For corners, using observed values with linear fit for consistency:
# At y=345: observed left=787, right=800
# At y=754: observed left=775, right=785
print("\nSKILLBAR 010 (class 1):")
sb010_tl = [785.0, 345.0]  # fit: 796.19 - 0.0324*345 = 785.0
sb010_tr = [801.0, 345.0]  # fit: 813.58 - 0.0354*345 = 801.4
sb010_br = [787.0, 754.0]  # fit: 796.19 - 0.0324*754 = 771.8... hmm
sb010_bl = [772.0, 754.0]  # let me recalculate

# Recalculate using the fit
left_fit_s010 = [-0.0324, 796.19]
right_fit_s010 = [-0.0354, 813.58]

y_top = 345.0
y_bot = 754.0
tl_s010 = left_fit_s010[0]*y_top + left_fit_s010[1]
tr_s010 = right_fit_s010[0]*y_top + right_fit_s010[1]
bl_s010 = left_fit_s010[0]*y_bot + left_fit_s010[1]
br_s010 = right_fit_s010[0]*y_bot + right_fit_s010[1]

print(f"  TL: [{tl_s010:.1f}, {y_top}]")
print(f"  TR: [{tr_s010:.1f}, {y_top}]")
print(f"  BR: [{br_s010:.1f}, {y_bot}]")
print(f"  BL: [{bl_s010:.1f}, {y_bot}]")
print(f"  Width at top: {tr_s010-tl_s010:.1f}px")
print(f"  Width at bottom: {br_s010-bl_s010:.1f}px")

# PROGRESSBAR 010
# Grey content first detected at y=435 (first strong grey)
# but check y=436 which has consistent grey: x=731-742
# y=437: x=730-744 (more complete)
#
# The TOP: at y=435 there's faint grey (x=735-741, 6px wide, just fading in)
# At y=436-437: strong full grey x=730-744 (consistent ~14px wide)
# The progressbar top edge should be at y=435 (first appearance)
# OR y=436 if we want only where content is strong.
#
# Looking at the data:
# y=435: x=735-741 (partial, 6px)
# y=436: x=731-742 (strong, 11px)
# y=437: x=730-744 (full width, 14px)
#
# The BOTTOM: last grey at y=675 (fading), y=674: x=728-738
# y=673: x=728-739 (strong full grey)
# y=674: x=728-738 (slightly narrower)
# y=675: x=731-737 (fading, 7px)
# y=676: none
#
# From the fit:
# left_fit = -0.0175*y + 738.06
# right_fit = -0.0122*y + 748.32
left_fit_pb010 = [-0.0175, 738.06]
right_fit_pb010 = [-0.0122, 748.32]

y_top_pb = 435.0
y_bot_pb = 675.0
tl_pb010 = left_fit_pb010[0]*y_top_pb + left_fit_pb010[1]
tr_pb010 = right_fit_pb010[0]*y_top_pb + right_fit_pb010[1]
bl_pb010 = left_fit_pb010[0]*y_bot_pb + left_fit_pb010[1]
br_pb010 = right_fit_pb010[0]*y_bot_pb + right_fit_pb010[1]

print(f"\nPROGRESSBAR 010 (class 2):")
print(f"  TL: [{tl_pb010:.1f}, {y_top_pb}]")
print(f"  TR: [{tr_pb010:.1f}, {y_top_pb}]")
print(f"  BR: [{br_pb010:.1f}, {y_bot_pb}]")
print(f"  BL: [{bl_pb010:.1f}, {y_bot_pb}]")
print(f"  Width at top: {tr_pb010-tl_pb010:.1f}px")
print(f"  Width at bottom: {br_pb010-bl_pb010:.1f}px")

# Cross-check with observed:
print(f"\n  Cross-check:")
print(f"  y=437 observed: left=730, right=744")
print(f"  y=437 from fit: left={-0.0175*437+738.06:.1f}, right={-0.0122*437+748.32:.1f}")
print(f"  y=673 observed: left=728, right=739")
print(f"  y=673 from fit: left={-0.0175*673+738.06:.1f}, right={-0.0122*673+748.32:.1f}")
