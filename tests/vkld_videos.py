#!/usr/bin/env python3
"""Four generated clips and their questions, for g9-vkld: tests/vkld_videos.py DIR

Writes DIR/vid/*.mp4 and DIR/vcases.txt ("VIDEO<TAB>PROMPT" a line). A ball crossing the frame, a counter, three slides of
text, a bar that grows on a larger frame. 4 to 8 seconds at 10 fps. Needs Pillow, the DejaVu fonts and ffmpeg."""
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


clip("01-ball-640x360.mp4", 640, 360, 4, ball, "What moves in this video, and in which direction?")
clip("02-counter-640x360.mp4", 640, 360, 6, counter, "Which numbers appear in this video, in order?")
clip("03-slides-640x360.mp4", 640, 360, 6, slides, "What are the three steps shown in this video?")
clip("04-bar-1280x720.mp4", 1280, 720, 8, bar, "What happens to the bar, and what does it reach at the end?")
with open(os.path.join(out, "vcases.txt"), "w") as f:
    f.write("".join("%s\t%s\n" % c for c in cases))
print("%d clips, %s" % (len(cases), os.path.join(out, "vcases.txt")))
