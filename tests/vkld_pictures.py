#!/usr/bin/env python3
"""Twelve generated pictures and their questions, for g9-vkld: tests/vkld_pictures.py DIR

Writes DIR/img/*.png|jpg and DIR/cases.txt ("IMG<TAB>PROMPT" a line). 224x224 to 1920x1080: shapes, a number, a bar
chart, a table, code, a clock, a blurred scene with a sign, a page of text, a grid, a line chart, a screen, a tall page.
The same seed gives the same files. Needs Pillow and the DejaVu fonts (fonts-dejavu-core)."""
import math, os, random, sys
from PIL import Image, ImageDraw, ImageFilter, ImageFont

out = sys.argv[1] if len(sys.argv) > 1 else "."
os.makedirs(os.path.join(out, "img"), exist_ok=True)
random.seed(7)
D = "/usr/share/fonts/truetype/dejavu/"
B, R, M = D + "DejaVuSans-Bold.ttf", D + "DejaVuSans.ttf", D + "DejaVuSansMono.ttf"
F = ImageFont.truetype
cases = []


def save(im, name, prompt):
    im.save(os.path.join(out, "img", name), quality=90)
    cases.append(("img/" + name, prompt))


im = Image.new("RGB", (224, 224), "white")
d = ImageDraw.Draw(im)
d.ellipse([20, 20, 100, 100], fill=(220, 30, 30))
d.rectangle([124, 30, 204, 110], fill=(30, 90, 220))
d.polygon([(112, 210), (40, 130), (184, 130)], fill=(30, 170, 70))
save(im, "01-shapes-224.png", "Name each shape and its colour.")

im = Image.new("RGB", (336, 336), (250, 240, 200))
ImageDraw.Draw(im).text((40, 110), "7294", font=F(B, 110), fill=(20, 20, 20))
save(im, "02-number-336.png", "Which number is written in the picture?")

im = Image.new("RGB", (448, 448), "white")
d = ImageDraw.Draw(im)
bars = [("Mon", 120, (60, 120, 200)), ("Tue", 260, (200, 80, 60)), ("Wed", 180, (60, 170, 90)), ("Thu", 320, (230, 170, 30)),
        ("Fri", 90, (140, 80, 180))]
for i, (l, v, c) in enumerate(bars):
    x = 40 + i * 80
    d.rectangle([x, 400 - v, x + 50, 400], fill=c)
    d.text((x + 6, 408), l, font=F(R, 18), fill="black")
    d.text((x + 4, 378 - v), str(v), font=F(R, 18), fill="black")
d.text((120, 8), "Orders a day", font=F(B, 26), fill="black")
save(im, "03-bars-448.png", "What is the title of the chart, and which day has the highest bar?")

im = Image.new("RGB", (640, 480), "white")
d = ImageDraw.Draw(im)
rows = [("Item", "Qty", "Price"), ("Bolt M6", "40", "3.20"), ("Washer", "120", "1.05"), ("Nut M6", "40", "2.10"),
        ("Bracket", "6", "14.50"), ("Total", "206", "20.85")]
for r, row in enumerate(rows):
    for c, t in enumerate(row):
        x, y = 30 + c * 200, 30 + r * 70
        d.rectangle([x, y, x + 200, y + 70], outline="black", width=2, fill=(225, 235, 250) if r == 0 else None)
        d.text((x + 14, y + 20), t, font=F(B if r in (0, 5) else R, 26), fill="black")
save(im, "04-table-640x480.jpg", "Read the table. What is the price of the bracket, and the total quantity?")

im = Image.new("RGB", (800, 600), (30, 30, 36))
d = ImageDraw.Draw(im)
code = ("def mean(values):\n    if not values:\n        return 0.0\n    total = 0\n    for v in values:\n        total += v\n"
        "    return total / len(values)\n\nprint(mean([3, 5, 10]))")
for i, l in enumerate(code.split("\n")):
    d.text((30, 30 + i * 44), l, font=F(M, 30), fill=(210, 230, 200))
save(im, "05-code-800x600.png", "What does this code print?")

im = Image.new("RGB", (512, 512), (240, 240, 245))
d = ImageDraw.Draw(im)
d.ellipse([36, 36, 476, 476], outline="black", width=8, fill="white")
for h in range(12):
    a = math.radians(h * 30 - 90)
    d.text((256 + 180 * math.cos(a) - 12, 256 + 180 * math.sin(a) - 18), str(h or 12), font=F(B, 32), fill="black")
for ang, l, w in [(math.radians(10 * 30 + 15 - 90), 110, 12), (math.radians(30 * 6 - 90), 170, 6)]:
    d.line([256, 256, 256 + l * math.cos(ang), 256 + l * math.sin(ang)], fill="black", width=w)
save(im, "06-clock-512.png", "What time does the clock show?")

im = Image.new("RGB", (1024, 768))
px = im.load()
for y in range(768):
    for x in range(1024):
        px[x, y] = (int(40 + 180 * x / 1024), int(90 + 120 * y / 768), int(200 - 150 * x / 1024))
d = ImageDraw.Draw(im)
for _ in range(40):
    x, y, r = random.randint(0, 1024), random.randint(0, 768), random.randint(10, 70)
    d.ellipse([x - r, y - r, x + r, y + r], fill=tuple(random.randint(0, 255) for _ in range(3)))
im = im.filter(ImageFilter.GaussianBlur(3))
d = ImageDraw.Draw(im)
d.rectangle([362, 304, 662, 464], fill="white")
d.text((392, 344), "EXIT 12", font=F(B, 64), fill=(200, 20, 20))
save(im, "07-blur-sign-1024x768.jpg", "What is written on the white sign?")

im = Image.new("RGB", (1280, 720), "white")
d = ImageDraw.Draw(im)
txt = ["Notice to visitors", "The workshop opens at 8:30 and closes at 17:45.", "Safety shoes are required past the yellow line.",
       "Ask for Dana at the front desk to get a badge.", "Parking B is reserved for deliveries until noon.",
       "In case of alarm, meet at point C near the gate."]
d.text((60, 40), txt[0], font=F(B, 64), fill="black")
for i, l in enumerate(txt[1:]):
    d.text((60, 170 + i * 100), l, font=F(R, 42), fill=(20, 20, 20))
save(im, "08-text-1280x720.png", "At what time does the workshop close, and who gives the badges?")

im = Image.new("RGB", (768, 768), "white")
d = ImageDraw.Draw(im)
cols = [(220, 40, 40), (40, 160, 70), (40, 90, 220), (240, 200, 40)]
for r in range(4):
    for c in range(4):
        d.rectangle([c * 192 + 6, r * 192 + 6, c * 192 + 186, r * 192 + 186], fill=cols[(r * 3 + c * 5 + r * c) % 4])
        d.text((c * 192 + 70, r * 192 + 60), chr(65 + r) + str(c + 1), font=F(B, 48), fill="white")
save(im, "09-grid-768.png", "What colour is cell B3, and what colour is cell D1?")

im = Image.new("RGB", (1600, 900), "white")
d = ImageDraw.Draw(im)
d.line([120, 80, 120, 780, 1500, 780], fill="black", width=4)
d.line([(120 + i * 115, 780 - int(60 + i * 45 + 70 * math.sin(i * 1.3))) for i in range(13)], fill=(30, 100, 210), width=8)
d.line([(120 + i * 115, 780 - int(520 - i * 30 + 40 * math.cos(i))) for i in range(13)], fill=(220, 60, 40), width=8)
d.text((520, 20), "Temperature and pressure", font=F(B, 48), fill="black")
d.text((1250, 120), "blue: temperature", font=F(R, 30), fill=(30, 100, 210))
d.text((1250, 165), "red: pressure", font=F(R, 30), fill=(220, 60, 40))
save(im, "10-lines-1600x900.jpg", "Which curve goes up over time, and which one goes down?")

im = Image.new("RGB", (1920, 1080), (245, 246, 248))
d = ImageDraw.Draw(im)
d.rectangle([0, 0, 1920, 70], fill=(40, 50, 70))
d.text((30, 16), "Inventory - Warehouse 3", font=F(B, 34), fill="white")
d.rectangle([0, 70, 320, 1080], fill=(225, 228, 235))
for i, l in enumerate(["Dashboard", "Stock", "Orders", "Suppliers", "Reports", "Settings"]):
    d.text((40, 110 + i * 70), l, font=F(B if i == 1 else R, 32), fill=(30, 30, 60))
stock = [("SKU", "Name", "In stock"), ("A-1043", "Copper pipe 22 mm", "318"), ("A-2210", 'Ball valve 1/2"', "54"),
         ("B-0077", "Teflon tape", "1 240"), ("C-5190", "Pressure gauge", "7"), ("C-5191", "Pressure switch", "0")]
for i, (a, b, c) in enumerate(stock):
    y = 120 + i * 90
    d.rectangle([360, y, 1880, y + 80], fill="white" if i else (210, 220, 240), outline=(180, 180, 190))
    d.text((380, y + 20), a, font=F(M, 34), fill="black")
    d.text((700, y + 20), b, font=F(R, 34), fill="black")
    d.text((1600, y + 20), c, font=F(B, 34), fill=(200, 30, 30) if c in ("0", "7") else "black")
d.rectangle([1560, 960, 1880, 1040], fill=(40, 120, 220))
d.text((1600, 978), "Reorder (2)", font=F(B, 36), fill="white")
save(im, "11-screen-1920x1080.png", "Which items are low or out of stock, and what does the blue button say?")

im = Image.new("RGB", (600, 1200), (252, 252, 246))
d = ImageDraw.Draw(im)
d.text((40, 30), "Recipe: lemon cake", font=F(B, 44), fill="black")
steps = ["200 g flour", "150 g sugar", "3 eggs", "100 g butter", "1 lemon, zest and juice", "1 sachet baking powder",
         "Bake 35 min at 180 C"]
for i, l in enumerate(steps):
    d.text((50, 140 + i * 130), "%d. %s" % (i + 1, l), font=F(R, 38), fill=(30, 30, 30))
    d.line([40, 220 + i * 130, 560, 220 + i * 130], fill=(200, 200, 190), width=2)
save(im, "12-tall-600x1200.png", "How many eggs are needed, and how long does it bake?")

with open(os.path.join(out, "cases.txt"), "w") as f:
    f.write("".join("%s\t%s\n" % c for c in cases))
print("%d pictures, %s" % (len(cases), os.path.join(out, "cases.txt")))
