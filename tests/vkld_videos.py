#!/usr/bin/env python3
"""Twelve generated clips and their questions, for g9-vkld: tests/vkld_videos.py DIR

Writes DIR/vid/*.mp4 and DIR/vcases.txt ("VIDEO<TAB>PROMPT" a line). A ball crossing the frame, a counter, three slides of
text, a bar that grows on a larger frame, then eight short ones (shapes that move, colours, a word, a countdown,
lights). 4 to 8 seconds at 10 fps. Needs Pillow, the DejaVu fonts and ffmpeg."""
import os, subprocess, sys
from PIL import Image, ImageDraw, ImageFont

out = sys.argv[1] if len(sys.argv) > 1 else "."
os.makedirs(os.path.join(out, "vid"), exist_ok=True)
D = "/usr/share/fonts/truetype/dejavu/"
F = ImageFont.truetype
cases = []


def clip(name, w, h, seconds, draw, prompt):
    p = subprocess.Popen(["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "%dx%d" % (w, h), "-r", "10",
                          "-i", "-", "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p", "-threads", "1",
                          "-bitexact", os.path.join(out, "vid", name)], stdin=subprocess.PIPE)
    n = seconds * 10
    for i in range(n):
        im = Image.new("RGB", (w, h), "white")
        draw(ImageDraw.Draw(im), i, n)
        p.stdin.write(im.tobytes())
    p.stdin.close()
    if p.wait() != 0:
        sys.exit("ffmpeg failed on " + name)
    cases.append(("vid/" + name, prompt))


def ball(d, i, n):
    x = 40 + (560 * i) // (n - 1)
    d.rectangle([0, 300, 640, 360], fill=(90, 160, 90))
    d.ellipse([x - 30, 240, x + 30, 300], fill=(220, 40, 40))


def counter(d, i, n):
    d.rectangle([0, 0, 640, 360], fill=(20, 30, 60))
    d.text((250, 110), str(1 + i // 10), font=F(D + "DejaVuSans-Bold.ttf", 140), fill="white")


def slides(d, i, n):
    t = ["First: switch the pump off.", "Second: close the blue valve.", "Third: open the drain slowly."][min(2, i * 3 // n)]
    d.rectangle([0, 0, 640, 70], fill=(40, 50, 70))
    d.text((20, 18), "Procedure", font=F(D + "DejaVuSans-Bold.ttf", 30), fill="white")
    d.text((30, 160), t, font=F(D + "DejaVuSans.ttf", 34), fill="black")


def bar(d, i, n):
    d.text((60, 40), "Download", font=F(D + "DejaVuSans-Bold.ttf", 64), fill="black")
    d.rectangle([60, 300, 1220, 420], outline="black", width=6)
    d.rectangle([66, 306, 66 + (1148 * i) // (n - 1), 414], fill=(40, 120, 220))
    d.text((560, 470), "%d %%" % ((100 * i) // (n - 1)), font=F(D + "DejaVuSans-Bold.ttf", 72), fill="black")


def square(d, i, n):
    y = 20 + (260 * i) // (n - 1)
    d.rectangle([290, y, 350, y + 60], fill=(40, 90, 220))


def two(d, i, n):
    x = 40 + (560 * i) // (n - 1)
    d.ellipse([x - 25, 90, x + 25, 140], fill=(220, 40, 40))
    d.ellipse([640 - x - 25, 220, 640 - x + 25, 270], fill=(40, 160, 70))


def colours(d, i, n):
    d.rectangle([0, 0, 640, 360], fill=[(210, 40, 40), (40, 170, 70), (40, 80, 210)][min(2, i * 3 // n)])


def word(d, i, n):
    d.text((120, 120), "WELCOME"[:1 + (7 * i) // n], font=F(D + "DejaVuSans-Bold.ttf", 80), fill="black")


def hand(d, i, n):
    import math
    d.ellipse([170, 30, 470, 330], outline="black", width=6)
    a = math.radians(360 * i / n - 90)
    d.line([320, 180, 320 + 130 * math.cos(a), 180 + 130 * math.sin(a)], fill=(200, 30, 30), width=8)


def grow(d, i, n):
    r = 10 + (150 * i) // (n - 1)
    d.ellipse([320 - r, 180 - r, 320 + r, 180 + r], fill=(240, 180, 30))


def countdown(d, i, n):
    d.rectangle([0, 0, 640, 360], fill=(250, 240, 200))
    d.text((270, 100), str(9 - i // 10), font=F(D + "DejaVuSans-Bold.ttf", 150), fill=(20, 20, 20))


def lights(d, i, n):
    d.rectangle([260, 20, 380, 340], fill=(40, 40, 40))
    on = min(2, i * 3 // n)
    for k, c in enumerate([(220, 40, 40), (240, 180, 30), (40, 180, 70)]):
        d.ellipse([285, 40 + k * 100, 355, 110 + k * 100], fill=c if k == on else (90, 90, 90))


clip("01-ball-640x360.mp4", 640, 360, 4, ball, "What moves in this video, and in which direction?")
clip("02-counter-640x360.mp4", 640, 360, 6, counter, "Which numbers appear in this video, in order?")
clip("03-slides-640x360.mp4", 640, 360, 6, slides, "What are the three steps shown in this video?")
clip("04-bar-1280x720.mp4", 1280, 720, 8, bar, "What happens to the bar, and what does it reach at the end?")
clip("05-square-640x360.mp4", 640, 360, 4, square, "What shape is shown, and how does it move?")
clip("06-two-640x360.mp4", 640, 360, 4, two, "Describe how the two circles move.")
clip("07-colours-640x360.mp4", 640, 360, 6, colours, "Which colours does the screen show, in order?")
clip("08-word-640x360.mp4", 640, 360, 4, word, "Which word is spelled out in this video?")
clip("09-hand-640x360.mp4", 640, 360, 4, hand, "What does the red line do in this video?")
clip("10-grow-640x360.mp4", 640, 360, 4, grow, "What happens to the circle?")
clip("11-countdown-640x360.mp4", 640, 360, 6, countdown, "Which numbers are shown, in order?")
clip("12-lights-640x360.mp4", 640, 360, 6, lights, "Which light is on first, then second, then last?")
with open(os.path.join(out, "vcases.txt"), "w") as f:
    f.write("".join("%s\t%s\n" % c for c in cases))
print("%d clips, %s" % (len(cases), os.path.join(out, "vcases.txt")))
