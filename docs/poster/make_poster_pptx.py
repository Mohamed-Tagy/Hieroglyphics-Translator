"""Build docs/poster/poster.pptx from the course poster template.

The template (36 x 48 in, portrait) gives the size and the five sections in fixed places:
title and authors, Goal, Approach (left), Results (right), Conclusions/Discussion.
The look follows docs/slides/index.html ("Rosetta"): granodiorite grey, incised chalk text,
cut lines between registers, turquoise section labels, gold frames and gold for the best result.
Behind it, at low opacity: Nile waves along the bottom, sun rays from the top right and a soft
turquoise glow, drawn once into docs/poster/background.png by make_background().

Every number is copied from the slides, which take them from results/figures/all_tracks_table.md,
docs/decisions.md and docs/report/report.tex.

Run from the repository root:  python docs/poster/make_poster_pptx.py
The template is docs/poster/template.pptx, the course's PosterTemplateECE5554ECE4984.pptx unchanged.
To make the PDF, open poster.pptx in PowerPoint and save as PDF.
Fonts: Bahnschrift, Consolas and Segoe UI Historic, all shipped with Windows 10 and 11.
"""
import sys
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "docs" / "poster" / "poster.pptx"
FIG = ROOT / "results" / "figures" / "d_examples_linear.png"

# Rosetta: granodiorite, incised chalk, weathered grey, one oxide red
PAPER, RAISED, SUNK = "2B2D2F", "36393C", "1B1C1D"
INK, INK2, MUTED = "E8E6E1", "CFCDC7", "A3A6A9"
RED, GOLD, DOUBT, RULE, TRACK = "2FB3A8", "E3A82B", "7C7F82", "1B1C1D", "4A4D50"  # RED is now the turquoise label colour
BG = ROOT / "docs" / "poster" / "background.png"
HI = "4F5255"  # the light edge under a cut line
SERIF, MONO, GLYPH = "Bahnschrift", "Consolas", "Segoe UI Historic"
HEAD, LIGHT = "Bahnschrift SemiBold Condensed", "Bahnschrift Light"


def rgb(h):
    return RGBColor.from_string(h)


def alpha(color_format, pct):
    """Make a solid fill or line colour see-through: pct is the opacity, 0 to 100."""
    from pptx.oxml.ns import qn
    el = color_format._color._xClr
    el.append(el.makeelement(qn("a:alpha"), {"val": str(int(pct * 1000))}))


def make_background():
    """Waves, rays and glow at low opacity, 100 dpi for a 36 x 48 in page."""
    import math
    from PIL import Image, ImageDraw, ImageFilter
    W, H = 3600, 4800
    base = Image.new("RGB", (W, H), "#" + PAPER)
    layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    sx, sy = W + 150, -250  # the sun, just off the top right corner
    for k in range(46):
        a = math.radians(92 + k * 2.0)
        x2, y2 = sx + math.cos(a) * 6500, sy + math.sin(a) * 6500
        d.polygon([(sx, sy), (x2, y2), (sx + math.cos(a + 0.006) * 6500, sy + math.sin(a + 0.006) * 6500)], fill=(227, 168, 43, 22))
    fade = Image.new("L", (W, H), 0)
    fd = ImageDraw.Draw(fade)
    for r in range(4200, 0, -60):  # rays fade with distance from the sun
        fd.ellipse([sx - r, sy - r, sx + r, sy + r], fill=int(255 * max(0, 1 - r / 4200) ** 1.3))
    rays = Image.composite(layer, Image.new("RGBA", (W, H), (0, 0, 0, 0)), fade)
    glow = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    gd = ImageDraw.Draw(glow)
    gd.ellipse([sx - 900, sy - 900, sx + 900, sy + 900], fill=(227, 168, 43, 40))
    gd.ellipse([-1400, H - 1300, 1400, H + 1300], fill=(47, 179, 168, 26))
    glow = glow.filter(ImageFilter.GaussianBlur(320))
    waves = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    wd = ImageDraw.Draw(waves)
    for i, (y, amp, per, ph, op) in enumerate([(4380, 26, 1100, 0, 30), (4460, 32, 1400, 1.2, 26), (4540, 22, 950, 2.1, 22),
                                               (4610, 36, 1700, .6, 20), (4680, 18, 820, 2.8, 16), (4740, 28, 1250, 1.7, 14)]):
        pts = [(x, y + amp * math.sin(2 * math.pi * x / per + ph)) for x in range(0, W + 20, 20)]
        wd.line(pts, fill=(47, 179, 168, op + 20), width=5)
    out = Image.alpha_composite(base.convert("RGBA"), glow)
    out = Image.alpha_composite(out, rays)
    out = Image.alpha_composite(out, waves)
    out.convert("RGB").save(BG, quality=92)


def box(sl, x, y, w, h, fill=None, line=None, lw=1.5):
    s = sl.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    s.shadow.inherit = False
    if fill:
        s.fill.solid()
        s.fill.fore_color.rgb = rgb(fill)
    else:
        s.fill.background()
    if line:
        s.line.color.rgb = rgb(line)
        s.line.width = Pt(lw)
    else:
        s.line.fill.background()
    return s


def text(sl, x, y, w, h, paras, size=28, color=INK2, font=SERIF, align=PP_ALIGN.LEFT,
         anchor=MSO_ANCHOR.TOP, spacing=1.18, after=0):
    """paras: list of paragraphs; a paragraph is a str or a list of (text, style) runs.
    style keys: size, color, font, bold, italic, spc (letter spacing in pt)."""
    tb = sl.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    for side in ("margin_left", "margin_right", "margin_top", "margin_bottom"):
        setattr(tf, side, 0)
    for i, para in enumerate(paras):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        p.line_spacing = spacing
        p.space_after = Pt(after)
        runs = [(para, {})] if isinstance(para, str) else para
        for t, st in runs:
            r = p.add_run()
            r.text = t
            f = r.font
            f.size = Pt(st.get("size", size))
            f.color.rgb = rgb(st.get("color", color))
            f.name = st.get("font", font)
            f.bold = st.get("bold", False)
            f.italic = False  # Bahnschrift has no italic; notes use the light weight instead
            if st.get("italic"):
                f.name = st.get("font", LIGHT)
            if "spc" in st:
                r._r.get_or_add_rPr().set("spc", str(int(st["spc"] * 100)))
    return tb


def kicker(sl, x, y, w, s, size=22):
    text(sl, x, y, w, 0.5, [[(s.upper(), {"size": size, "color": RED, "spc": 5, "font": "Bahnschrift SemiBold"})]])


def heading(sl, x, y, w, plain, italic="", size=60):
    runs = [(plain.upper(), {"size": size, "color": INK, "font": HEAD, "spc": 3})]
    if italic:
        runs.append((italic.upper(), {"size": size, "color": MUTED, "font": HEAD, "spc": 3}))
    text(sl, x, y, w, 1.1, [runs], spacing=1.0)


def note(sl, x, y, w, h, s, size=20):
    return text(sl, x, y, w, h, [[(s, {"italic": True, "color": MUTED, "size": size})]])


def bars(sl, x, y, w, rows, label_w=5.2, val_w=1.6, row_h=0.56, bar_h=0.3, size=22, scale=1.0):
    """rows: (label, value 0..1, colour, shown text). Draws label | bar | value on one line."""
    track_w = w - label_w - val_w - 0.3
    for i, (label, v, col, shown) in enumerate(rows):
        yy = y + i * row_h
        text(sl, x, yy, label_w, row_h, [label], size=size, color=INK2, anchor=MSO_ANCHOR.MIDDLE)
        by = yy + (row_h - bar_h) / 2
        box(sl, x + label_w, by, track_w, bar_h, fill=TRACK)
        if v > 0:
            box(sl, x + label_w, by, track_w * v / scale, bar_h, fill=col)
        text(sl, x + label_w + track_w + 0.2, yy, val_w, row_h, [[(shown, {"font": MONO, "color": INK, "size": size})]],
             align=PP_ALIGN.RIGHT, anchor=MSO_ANCHOR.MIDDLE)
    return y + len(rows) * row_h


def stat(sl, x, y, w, num, label, color=INK, size=64):
    text(sl, x, y, w, 1.0, [[(num, {"font": MONO, "size": size, "color": color, "bold": True})]], spacing=1.0)
    note(sl, x, y + 1.0, w, 0.5, label, size=20)


def section(sl, x, y, w, h):
    """A section panel: raised paper, thin ink border, offset shadow like the slides' boxes."""
    b = box(sl, x, y, w, h, fill=RAISED, line=GOLD, lw=2)
    alpha(b.fill.fore_color, 70)
    alpha(b.line.color, 45)
    cut(sl, x, y, w)
    cut(sl, x, y + h - 0.07, w)


def cut(sl, x, y, w):
    """An incised line: a dark groove with a light edge under it."""
    box(sl, x, y, w, 0.05, fill=SUNK)
    box(sl, x, y + 0.05, w, 0.025, fill=HI)


def build(template):
    prs = Presentation(template)
    sl = prs.slides[0]
    for shp in list(sl.shapes):  # keep the template's size, master and theme; replace its shapes
        shp._element.getparent().remove(shp._element)

    box(sl, 0, 0, 36, 48, fill=PAPER)
    make_background()
    sl.shapes.add_picture(str(BG), 0, 0, Inches(36), Inches(48))
    fr = box(sl, 0.45, 0.25, 35.1, 47.5, line=GOLD, lw=3)  # gold frame round the whole poster
    alpha(fr.line.color, 40)

    # ---- title and authors (template: 0 to 6 in) ----
    kicker(sl, 1.3, 0.55, 24, "CSE 429 · Computer Vision and Pattern Recognition · Fall 2026", size=24)
    text(sl, 1.3, 1.05, 22, 2.2, [[("THE SIGN FINDER", {"size": 140, "color": INK, "font": HEAD, "spc": 8})]], spacing=0.9)
    text(sl, 1.3, 3.15, 23.5, 1.2, [[("Finding Egyptian hieroglyphs in a picture and naming each one by its Gardiner code. ", {"size": 30}),
                                     ("It identifies signs. It does not translate them.", {"size": 30, "color": GOLD})]], spacing=1.15)
    text(sl, 1.3, 4.45, 24, 1.2, ["S. E. Elsayed (A) · H. Mohamed (B) · K. I. Shaheen (C) · M. Tagy (D) · Y. Sanafawy (E)",
                                  [("Instructor: Dr. Ahmed Gomaa", {"italic": True, "color": MUTED, "size": 24})]], size=28, color=INK2)
    text(sl, 25.2, 1.0, 9.5, 2.6, [[("𓅓𓇋𓈖𓋴", {"font": GLYPH, "size": 150, "color": INK}), ("𓂋", {"font": GLYPH, "size": 150, "color": GOLD})]],
         align=PP_ALIGN.RIGHT, spacing=1.0)
    note(sl, 25.2, 3.85, 9.5, 0.5, "G17 · M17 · N35 · S29 · D21").text_frame.paragraphs[0].alignment = PP_ALIGN.RIGHT
    cut(sl, 1.3, 5.62, 33.4)

    # ---- Goal (template: x 1.3, y 6.0, w 33.8, h 5.0) ----
    section(sl, 1.3, 6.0, 33.4, 5.0)
    kicker(sl, 1.8, 6.4, 8, "I · Goal")
    heading(sl, 1.8, 6.85, 9.5, "Name every ", "sign", size=54)
    text(sl, 1.8, 7.95, 8.6, 3.0, ["Five model families on one dataset. Which holds up when a sign is rare, or written in a new style?"], size=26)
    steps = [("1", "Picture", "A photo of a page or a wall, carved or painted."),
             ("2", "Find the signs", "A detector puts a box around every sign: contours (A) or YOLO (E)."),
             ("3", "Name each sign", "A classifier gives each box a Gardiner code, for example G17."),
             ("4", "Look it up", "𓅓 G17 · An owl. · sound m. Unicode Unikemet 16.0.0, unchanged.")]
    sx, sw, gap = 11.0, 5.3, 0.55
    for i, (n, h, d) in enumerate(steps):
        x = sx + i * (sw + gap)
        st = box(sl, x, 6.5, sw, 4.0, fill=PAPER, line=GOLD, lw=2.5)
        alpha(st.fill.fore_color, 75)
        text(sl, x + 0.3, 6.75, sw - 0.6, 0.5, [[(n, {"font": MONO, "color": MUTED, "size": 22})]])
        text(sl, x + 0.3, 7.25, sw - 0.6, 0.8, [[(h, {"size": 36, "color": INK, "font": HEAD})]])
        runs = [(d, {"size": 23})]
        if n == "4":
            runs = [("𓅓 ", {"font": GLYPH, "size": 30, "color": INK}), ("G17 · An owl. · sound m", {"size": 23}),
                    (" Unicode Unikemet 16.0.0, unchanged", {"size": 19, "italic": True, "color": MUTED})]
        text(sl, x + 0.3, 8.15, sw - 0.6, 2.3, [runs], spacing=1.2)
        if i < 3:
            text(sl, x + sw, 8.0, gap, 0.8, [[("→", {"size": 34, "color": RED})]], align=PP_ALIGN.CENTER)

    # ---- Approach (template: x 1.2, y 11.5, w 16.6, h 29.1) ----
    AX, AW = 1.3, 16.5
    section(sl, AX, 11.5, AW, 29.1)
    ix, iw = AX + 0.55, AW - 1.1
    kicker(sl, ix, 11.95, iw, "II · Approach")
    heading(sl, ix, 12.4, iw, "One dataset, ", "five tracks")

    kicker(sl, ix, 13.85, iw, "The data · data-v1", size=20)
    for i, (n, l) in enumerate([("36,245", "signs"), ("817", "classes"), ("66", "full pages")]):
        stat(sl, ix + i * 4.6, 14.3, 4.4, n, l)
    text(sl, ix, 15.95, iw, 1.4, ["Pyramid of Unas [5] 4,210 · MMM, many writing styles [6] 11,985 · MEH [2] 20,050 signs. "
                                  "Split by whole document, never by single sign. 414 UNKNOWN signs are never scored."], size=25)

    kicker(sl, ix, 17.45, iw, "How we score · three questions", size=20)
    qs = [("P1 · standard  ", "How well does it name signs from documents it has never seen? 7,224 test signs."),
          ("P3 · new style  ", "Trained on drawn and printed signs, can it read carved stone? 1,214 test signs."),
          ("Rare signs  ", "What about a sign seen only once in training? 32 test signs.")]
    text(sl, ix, 17.95, iw, 2.7, [[(a.upper(), {"size": 19, "color": RED, "spc": 2, "bold": True}), (b, {"size": 25})] for a, b in qs], after=8)
    note(sl, ix, 20.55, iw, 0.7, "Top-1: share of signs named right. Macro-F1 averages over classes, so rare signs count as much as common ones. Every setting chosen on the validation split.", size=19)

    kicker(sl, ix, 21.75, iw, "One model family per track", size=20)
    tracks = [("A · Classical", "HOG + SVM", "Count edge directions in 8 × 8 cells of a 64 × 64 crop, then a linear SVM, one class against the rest.", "0.747", "0.603", "top-1 · macro-F1, P1"),
              ("B · CNN", "ResNet-50, fine-tuned", "Start from ImageNet weights, replace the last layer and train all 25 million weights on our crops.", "0.815", "0.669", "top-1 · macro-F1, P1"),
              ("C · Metric learning", "Siamese MobileNetV2", "Pairs of crops pull the same sign together; a crop is named by its nearest class average.", "0.686", "0.415", "top-1 · macro-F1, P1"),
              ("D · Transformer", "DINOv2 ViT-S/14", "Pretrained without labels. Used frozen with a trained layer, then fully fine-tuned.", "0.863", "0.738", "top-1 · macro-F1, P1"),
              ("E · Detector", "YOLO26s, one class", "Trained on 41 pages to put a box around every sign; pages read whole at size 768.", "0.561", "0.706", "AP50 test · validation")]
    ty = 22.3
    for t, m, d, a, b, lab in tracks:
        box(sl, ix, ty, iw, 0.03, fill=RULE)
        text(sl, ix, ty + 0.15, 5.6, 0.45, [[(t.upper(), {"size": 17, "color": RED, "spc": 2})]])
        text(sl, ix, ty + 0.6, 5.6, 0.7, [[(m, {"size": 34, "color": INK, "font": HEAD})]])
        text(sl, ix, ty + 1.3, 5.6, 0.6, [[(a + "  " + b, {"font": MONO, "size": 34, "color": INK, "bold": True})]])
        note(sl, ix, ty + 1.95, 5.6, 0.4, lab, size=18)
        text(sl, ix + 6.0, ty + 0.25, iw - 6.0, 2.2, [d], size=27)
        ty += 2.75

    kicker(sl, ix, ty + 0.15, iw, "The demo", size=20)
    text(sl, ix, ty + 0.65, iw, 2.6, ["Kemet: a phone app sends a photo over Wi-Fi to a laptop server, which finds the signs, names each one "
                                      "and returns the boxes with their Unicode description. HOG + SVM (A) and fine-tuned DINOv2 (D) are served.",
                                      [("Server, glossary and the app's first screen: A · pipeline and classifier integration: E · screen design: C · demo model: D",
                                        {"italic": True, "color": MUTED, "size": 21})]], size=26, after=8)

    # ---- Results (template: x 18.1, y 11.5, w 16.9, h 29.1) ----
    RX, RW = 18.2, 16.5
    section(sl, RX, 11.5, RW, 29.1)
    rx, rw = RX + 0.55, RW - 1.1
    kicker(sl, rx, 11.95, rw, "III · Results")
    heading(sl, rx, 12.4, rw, "Fine-tuning ", "wins")

    kicker(sl, rx, 13.85, rw, "P1 · top-1 on 7,224 test signs", size=20)
    y = bars(sl, rx, 14.3, rw, [("DINOv2, fine-tuned (D)", .863, GOLD, "0.863"), ("ResNet-50, fine-tuned (B)", .815, INK, "0.815"),
                                ("HOG + SVM (A)", .747, INK, "0.747"), ("DINOv2 frozen + layer (D)", .743, INK, "0.743"),
                                ("Siamese MobileNetV2 (C)", .686, INK, "0.686"), ("Most frequent class", .085, DOUBT, "0.085")])
    note(sl, rx, y + 0.05, rw, 0.4, "Mean of 3 seeds where trained. Macro-F1 in the same order: 0.738, 0.669, 0.603, 0.572, 0.415, 0.000.", size=19)

    kicker(sl, rx, 18.35, rw, "P3 · trained on drawn signs, tested on carved stone", size=20)
    slope = [("DINOv2, fine-tuned (D)", .863, .588), ("ResNet-50, fine-tuned (B)", .815, .368), ("DINOv2 frozen + layer (D)", .743, .303),
             ("HOG + SVM (A)", .747, .290), ("Siamese MobileNetV2 (C)", .686, .220)]
    y = 18.85
    lw_, vw, tw = 5.2, 1.6, rw - 5.2 - 1.6 - 0.3
    for i, (n, a, b) in enumerate(slope):
        text(sl, rx, y, lw_, 0.7, [n], size=22, anchor=MSO_ANCHOR.MIDDLE)
        for j, (v, col) in enumerate([(a, DOUBT), (b, GOLD if i == 0 else INK)]):
            by = y + 0.06 + j * 0.32
            box(sl, rx + lw_, by, tw, 0.22, fill=TRACK)
            box(sl, rx + lw_, by, tw * v, 0.22, fill=col)
            text(sl, rx + lw_ + tw + 0.2, by - 0.06, vw, 0.34, [[(f"{v:.3f}", {"font": MONO, "size": 19, "color": INK})]], align=PP_ALIGN.RIGHT)
        y += 0.78
    box(sl, rx, y + 0.1, 0.4, 0.22, fill=DOUBT)
    note(sl, rx + 0.5, y + 0.02, 2.6, 0.4, "P1, standard", size=19)
    box(sl, rx + 3.0, y + 0.1, 0.4, 0.22, fill=INK)
    note(sl, rx + 3.5, y + 0.02, 3.0, 0.4, "P3, carved stone", size=19)
    note(sl, rx + 6.6, y + 0.02, rw - 6.6, 0.8, "Best model 0.863 → 0.588. Every other model keeps less than half its P1 accuracy.", size=19)

    half = (rw - 0.6) / 2
    kicker(sl, rx, 23.75, half, "Rare signs · one training example", size=20)
    bars(sl, rx, 24.25, half, [("Siamese models (C)", .167, INK, "0.115–0.167"), ("ResNet-50 (B)", .083, INK, "0.083"),
                               ("DINOv2, fine-tuned (D)", .083, INK, "0.083")], label_w=3.1, val_w=1.9, size=19, row_h=0.5)
    note(sl, rx, 25.85, half, 1.0, "Top-1 on 32 test signs. Metric learning leads only here, and only a little.", size=18)
    kicker(sl, rx + half + 0.6, 23.75, half, "HOG + SVM (A) by training examples", size=20)
    bars(sl, rx + half + 0.6, 24.25, half, [("more than 20", .78, INK, "0.78"), ("6 to 20", .53, INK, "0.53"), ("2 to 5", .535, INK, "0.535"),
                                            ("one", .031, INK, "0.031"), ("none", 0, INK, "0.000")], label_w=2.4, val_w=1.2, size=19, row_h=0.5)

    kicker(sl, rx, 27.2, half, "Finding the signs · AP50", size=20)
    bars(sl, rx, 27.7, half, [("YOLO26s (E)", .561, GOLD, "0.561"), ("Contours (A)", .215, INK, "0.215")], label_w=2.9, val_w=1.2, size=19, row_h=0.5)
    note(sl, rx, 28.8, half, 1.4, "15 test pages. At its working threshold YOLO has precision 0.779 and recall 0.449: what it marks is usually a sign, but it misses more than half.", size=18)
    kicker(sl, rx + half + 0.6, 27.2, half, "YOLO AP50 by sign size", size=20)
    bars(sl, rx + half + 0.6, 27.7, half, [("smallest third", .333, INK, "0.333"), ("middle third", .682, INK, "0.682"),
                                           ("largest third", .729, INK, "0.729")], label_w=2.6, val_w=1.2, size=19, row_h=0.5)

    kicker(sl, rx, 30.45, rw, "The whole chain · contour boxes named by DINOv2", size=20)
    cy = 30.95
    for x, num, lab, col in [(0, "28%", "of true signs are found", INK), (4.6, "75%", "of found signs are named right", INK), (9.6, "21%", "recall of the whole chain", GOLD)]:
        stat(sl, rx + x, cy, 4.2, num, lab, color=col, size=60)
    text(sl, rx + 3.55, cy + 0.05, 0.9, 0.9, [[("×", {"size": 44, "color": MUTED})]], align=PP_ALIGN.CENTER)
    text(sl, rx + 8.55, cy + 0.05, 0.9, 0.9, [[("=", {"size": 44, "color": MUTED})]], align=PP_ALIGN.CENTER)
    note(sl, rx, cy + 1.6, rw, 0.5, "End-to-end F1 0.261 (Unas 0.491, MEH 0.216), 15 test pages. A chain with YOLO and a fine-tuned classifier was not scored in time.", size=18)

    kicker(sl, rx, 33.25, rw, "Successes and failures · real test signs", size=20)
    fw = 8.7
    fh = fw * 1168 / 1622
    pic = sl.shapes.add_picture(str(FIG), Inches(rx + rw - fw), Inches(33.8), Inches(fw), Inches(fh))
    pic.line.color.rgb = rgb(RULE)
    pic.line.width = Pt(1.5)
    text(sl, rx, 33.8, rw - fw - 0.5, 6.3, [
        "Top two rows: the standard split, right and wrong. Bottom row: carved stone, four right and four wrong.",
        "Of the fine-tuned model's 979 mistakes on P1, 298 still name a sign of the right Gardiner category. Most frequent: N35 read as N17 (23×), N5 as Aa1 (20×).",
        [("Figure: DINOv2 frozen + linear layer (D), seed 0, examples drawn at random. results/figures/d_examples_linear.png", {"italic": True, "color": MUTED, "size": 17})]],
        size=21, after=10)

    # ---- Conclusions / Discussion (template: x 1.3, y 41.2, w 33.7, h 6.1) ----
    section(sl, 1.3, 41.2, 33.4, 6.1)
    kicker(sl, 1.85, 41.6, 14, "IV · Conclusions and discussion")
    finds = ["Adapting the network matters more than the network: frozen DINOv2 equals HOG (0.743, 0.747); fine-tuned, it is the best model (0.863).",
             "Rare signs and a new writing style are not solved by any model.",
             "Finding the signs, not naming them, limits the whole system."]
    text(sl, 1.85, 42.15, 14.6, 5.0, [[(f"{i}  ", {"font": MONO, "size": 34, "color": GOLD, "bold": True}), (s, {"size": 28, "color": INK2})]
                                      for i, s in enumerate(finds, 1)], after=10, spacing=1.12)
    text(sl, 16.9, 42.15, 6.6, 5.0, [[("LIMITS", {"size": 19, "color": MUTED, "spc": 2})],
                                     [("Glyphnet not built; one chain scored end to end; settings chosen with one seed; detection rests on 15 test pages.", {"size": 23})],
                                     [("CODE, SPLITS, EVERY PREDICTION", {"size": 19, "color": MUTED, "spc": 2})],
                                     [("github.com/Mohamed-Tagy/Hieroglyphics-Translator", {"font": MONO, "size": 19, "color": INK})]], after=12)
    refs = [("[1]", "D. Fuentes-Jimenez et al., OCR-PT-CT: recognition of Egyptian hieroglyphs with metric learning, arXiv:2512.24197, 2025."),
            ("[2]", "M. Golyadkin et al., MEH: a multi-style dataset and toolkit for hieroglyph recognition, ICCV 2025."),
            ("[5]", "M. Franken and J. C. van Gemert, Automatic Egyptian hieroglyph recognition by retrieving images as texts, ACM MM 2013."),
            ("[6]", "M. Golyadkin et al., Egyptian hieroglyph classification across diverse writing styles, ACM MM 2025."),
            ("[7]", "M. Oquab et al., DINOv2: learning robust visual features without supervision, TMLR 2024."),
            ("[8]", "A. Barucci et al., A deep learning approach to ancient Egyptian hieroglyphs classification, IEEE Access 9, 2021.")]
    text(sl, 24.0, 41.65, 10.3, 5.5, [[("REFERENCES", {"size": 19, "color": MUTED, "spc": 2})]] +
         [[(n + " ", {"font": MONO, "size": 19, "color": RED}), (t, {"size": 19})] for n, t in refs], after=5, spacing=1.08)

    prs.save(OUT)
    print("saved", OUT)


if __name__ == "__main__":
    build(sys.argv[1] if len(sys.argv) > 1 else ROOT / "docs" / "poster" / "template.pptx")
