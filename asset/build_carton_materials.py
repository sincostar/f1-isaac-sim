"""Rebuild carton materials, contact and packing variants without Kit.

python.bat asset/build_carton_materials.py
python.bat asset/build_carton_materials.py --custom --length-mm 320 --width-mm 240 \
    --height-mm 180 --appearance random --contact tabs_and_warp --seed 42 --output demo/carton.usd

Geometry and recipes use mm. Only USD points, mass properties and poses use SI.
The rigid links own all geometry. Contact variants supply bowed skins and tabs,
appearance variants supply the flat skins and inherited material bindings.
"""
import argparse
from dataclasses import dataclass
from functools import lru_cache
import json
import math
import os
from pathlib import Path
import random
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import gaussian_filter

if __package__:
    from . import build_cartons as base
else:
    import build_cartons as base

if os.name == "nt" and "ISAAC_PATH" in os.environ:
    ext = max((Path(os.environ["ISAAC_PATH"]) / "extscache").glob("omni.usd.libs-*.cp312"))
    sys.path.insert(0, str(ext))
    _dlls = os.add_dll_directory(str(ext / "bin"))
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade, Vt

APPEARANCES = (
    "legacy_plain",
    "kraft_clean",
    "kraft_tape_slit",
    "clear_tape_glare",
    "heavy_stickers",
    "dusty_worn",
    "stress_adversarial",
)
CONTENTS = ("empty", "foam_and_wrap", "kraft_insert")
CONTACTS = ("legacy_contact", "tape_tabs", "warped_flaps", "tabs_and_warp")
SHADES = {
    "kraft": (196, 149, 98),
    "dark": (151, 108, 74),
    "grey": (162, 158, 146),
    "white": (225, 223, 214),
}
# Right-handed local axes: across the print, up the print, towards the viewer.
AXES = {
    "FrontWall": (1, 3, -2),
    "BackWall": (-1, 3, 2),
    "LeftWall": (-2, 3, -1),
    "RightWall": (2, 3, 1),
    "BottomPanel": (1, -2, -3),
    "OuterFrontFlap": (1, 2, 3),
    "OuterBackFlap": (-1, -2, 3),
    "InnerLeftFlap": (-2, 1, 3),
    "InnerRightFlap": (2, -1, 3),
}
LOOKS = "/Carton/Looks/"
T = Sdf.ValueTypeNames


@dataclass
class Panel:
    name: str
    owner: str
    path: str
    basis: np.ndarray
    center: np.ndarray
    w: float
    h: float
    t: float

    @property
    def flap(self):
        return self.name.endswith("Flap")

    def point(self, u, v, z):
        return self.center + np.array((u - self.w / 2, v - self.h / 2, z - self.t / 2)) @ self.basis


def panels(stage):
    for name, axes in AXES.items():
        flap = name.endswith("Flap")
        owner = "/Carton/" + (name if flap else "CartonBody")
        path = owner + "/" + name + ("Panel" if flap else "")
        mesh = UsdGeom.Mesh.Get(stage, path)
        points = np.array(mesh.GetPointsAttr().Get(), dtype=float)
        if points.shape != (8, 3):
            raise ValueError(f"Expected an eight-point legacy panel at {path}")
        offset = np.array(mesh.GetLocalTransformation().ExtractTranslation())
        basis = np.array([np.eye(3)[abs(i) - 1] * np.sign(i) for i in axes])
        w, h, t = np.round(np.ptp(points @ basis.T, axis=0) * 1000, 4)
        center = np.round((points.mean(0) + offset) * 1000, 4)
        # The physical boxes overlap at the lower corners. Butt the render
        # skins together there to avoid coplanar interior and exterior faces.
        if name in ("LeftWall", "RightWall"):
            w -= 2 * t
        if name == "BottomPanel":
            w, h = w - 2 * t, h - 2 * t
        yield Panel(name, owner, path, basis, center, float(w), float(h), float(t))


@lru_cache(None)
def font(size):
    for face in ("arialbd.ttf", "DejaVuSans-Bold.ttf"):
        try:
            return ImageFont.truetype(face, size)
        except OSError:
            pass
    return ImageFont.load_default(size=size)


def decal(kind, serial):
    """Draw in a consistent 480-unit design space before resampling to the liner."""
    height = {
        "handling": 128,
        "fragile": 126,
        "warning": 156,
        "dry": 190,
        "arrow": 224,
        "priority": 232,
        "truck": 250,
    }.get(kind, 318)
    colors = {
        "fragile": "#d92029",
        "warning": "#c91d26",
        "dry": "#087bce",
        "priority": "#e55c99",
        "arrow": "#278553",
        "truck": "#6c419d",
        "green": "#b4eaac",
        "thermal": "#fffef4",
    }
    im = Image.new("RGBA", (480, height))
    d = ImageDraw.Draw(im)
    ink, white = "#211d18", "#fffdf3"
    if kind != "handling":
        d.rounded_rectangle((3, 3, 476, height - 4), 15, fill=colors[kind], outline=white, width=7)

    def label(x, y, value, size, color=white):
        d.text((x, y), value, font=font(size), anchor="lm", fill=color)

    def glass(x, y, c):
        d.polygon([(x - 27, y), (x + 27, y), (x + 22, y + 43), (x, y + 55), (x - 22, y + 43)], c)
        d.line((x, y + 48, x, y + 82), c, 7)
        d.line((x - 21, y + 82, x + 21, y + 82), c, 6)

    def arrow(x, y):
        d.polygon(
            [
                (x, y),
                (x - 18, y + 32),
                (x - 6, y + 32),
                (x - 6, y + 72),
                (x + 6, y + 72),
                (x + 6, y + 32),
                (x + 18, y + 32),
            ],
            ink,
        )

    if kind == "handling":
        for x in range(60, 480, 120):
            d.rectangle((x - 56, 5, x + 56, 122), outline=ink, width=5)
        glass(60, 22, ink)
        for x in (158, 202):
            arrow(x, 20)
        d.line((138, 100, 222, 100), ink, 6)
        d.pieslice((254, 38, 346, 104), 180, 360, ink)
        d.line((300, 64, 300, 96), ink, 6)
        d.arc((277, 83, 302, 108), 0, 180, ink, 6)
        for x in range(270, 343, 20):
            d.line((x, 17, x - 6, 33), ink, 4)
        d.ellipse((390, 24, 421, 55), fill=ink)
        for a in np.arange(0, 6.28, 0.785):
            dx, dy = math.cos(a), math.sin(a)
            d.line((405 + 18 * dx, 40 + 18 * dy, 405 + 26 * dx, 40 + 26 * dy), ink, 4)
        d.line([(379, 80), (464, 61), (464, 104), (379, 104), (379, 80)], ink, 6)
    elif kind in ("fragile", "warning"):
        label(23, 63, "FRAGILE", 79)
        glass(420, 20, white)
        if kind == "warning":
            label(27, 124, "HANDLE WITH CARE    /    DO NOT CUT", 21)
    elif kind == "dry":
        label(22, 95, "KEEP DRY", 66)
        for x, y in [(402, 54), (444, 99), (390, 124)]:
            d.polygon([(x, y - 36), (x - 15, y), (x + 15, y)], white)
            d.ellipse((x - 15, y - 12, x + 15, y + 17), white)
    elif kind == "arrow":
        d.polygon([(40, 78), (294, 78), (294, 27), (444, 112), (294, 199), (294, 146), (40, 146)], white)
    elif kind == "priority":
        label(31, 80, "PRIORITY", 85)
        label(35, 169, "AIR   /   ROUTE  07", 44)
    elif kind == "truck":
        d.rectangle((31, 30, 288, 184), white)
        d.polygon([(300, 72), (387, 72), (447, 135), (447, 184), (300, 184)], "#ffcf30")
        d.polygon([(316, 86), (379, 86), (410, 128), (316, 128)], ink)
        label(53, 111, "24H", 91, colors[kind])
        for x in (103, 367):
            d.ellipse((x - 38, 147, x + 38, 223), white, ink, 16)
    else:
        d.rectangle((15, 15, 466, 302), outline=ink, width=4)
        label(28, 55, "NORTH    /    GROUND", 35, ink)
        d.line((18, 87, 463, 87), ink, 4)
        label(29, 125, f"DEN  {serial%100:02}   B", 50, ink)
        label(312, 125, "1 OF 1", 33, ink)
        rng = random.Random(serial)
        x = 33
        while x < 439:
            w = rng.choice([2, 3, 4, 7, 9])
            d.rectangle((x, 166, x + w, 249), ink)
            x += w + rng.choice([3, 5, 7])
        label(55, 275, f"PKG    {serial:08}    112  08", 24, ink)
    return im


def recipe(name, seed, *, shade_override=None, tape_override=None):
    rng = random.Random(seed)
    dr = name == "random"
    tape = {"clear_tape_glare": "bopp", "stress_adversarial": "bopp", "kraft_tape_slit": "kraft"}.get(
        name, "none"
    )
    shade = "dark" if name == "dusty_worn" else "kraft"
    if dr:
        shade = rng.choices(list(SHADES))[0]
        tape = rng.choice(["printed", "kraft", "bopp", "colored"])
        shade = shade_override or shade
        tape = tape_override or tape
    return dict(
        name=name,
        shade=shade,
        rgb=SHADES[shade],
        wear=rng.uniform(0.12, 1) if dr else float(name in ("dusty_worn", "stress_adversarial")),
        tape=dict(
            type=tape,
            width_mm=rng.choice([38, 45, 48, 55, 60]) if dr else 48,
            wrap_mm=rng.randint(38, 65) if dr else 50,
            rgb=rng.choice([(24, 91, 160), (190, 60, 25), (238, 181, 29)])
            if tape in ("printed", "colored")
            else (143, 95, 50),
            roughness={"bopp": 0.08, "kraft": 0.62}.get(tape, 0.26),
            clearcoat=0.90 if tape == "bopp" else 0,
        ),
        stickers=[],
    )


def prints(panel, inner, recipe, rng):
    """Artwork centers are fractions of each face, widths in millimetres."""
    name, mode = panel.name, recipe["name"]
    stress = mode == "stress_adversarial"
    if mode == "random":
        if inner:
            if name.startswith("Outer"):
                yield "warning", rng.uniform(0.3, 0.7), rng.uniform(0.35, 0.65), 90, rng.uniform(-15, 15)
        elif name != "BottomPanel":
            for i in range(rng.randint(1, 4)):
                yield (
                    rng.choice(
                        ["green", "thermal", "dry", "truck", "fragile", "arrow", "priority", "handling"]
                    ),
                    rng.uniform(0.16, 0.84),
                    rng.uniform(0.20, 0.80),
                    rng.uniform(45, 106),
                    rng.uniform(-20, 20),
                )
            # Split a single shipping label across the two independently moving leaves.
            if name.startswith("Outer"):
                yield "thermal", (0.3 if name == "OuterFrontFlap" else 0.7), 1.0, 88, (
                    0 if name == "OuterFrontFlap" else 180
                )
        return
    if not inner and name in ("FrontWall", "BackWall") and mode == "kraft_tape_slit":
        yield "handling", 0.79, 0.13, 120, 0
    if mode != "heavy_stickers" and not stress:
        return
    if inner:
        if name.startswith("Outer"):
            yield "warning", 0.5, 0.58, 116, -5
    elif name in ("FrontWall", "BackWall"):
        yield "fragile", 0.29, 0.72, 147, 14
        yield "dry", 0.77, 0.83, 100, -7
        yield "green", 0.76, 0.49, 104, -6
        yield "truck", 0.34, 0.25, 114, 5
    elif name.endswith("Wall"):
        yield "handling", 0.48, 0.83, 166, 0
        yield "priority", 0.26, 0.52, 94, 6
        yield "arrow", 0.27, 0.19, 81, 0
        yield "thermal", 0.79, 0.33, 76, 0
    elif panel.flap:
        yield "thermal" if stress else "green", 0.23, 0.74 if stress else 0.5, 97, -5
        if stress:
            yield "fragile", 0.76, 0.16, 123, 1
            yield "priority", 0.81, 0.8, 85, -9


def noise(rng, shape, scale):
    h, w = shape
    grid = rng.standard_normal((max(2, int(h / scale)), max(2, int(w / scale))), dtype=np.float32)
    return np.asarray(Image.fromarray(grid).resize((w, h), Image.Resampling.BICUBIC))


def channels(rgb, rough, height, coat=0, ao=255):
    def bytes8(x):
        return np.clip(x, 0, 255).astype("uint8")

    orm = np.zeros_like(rgb, dtype="uint8")
    orm[..., 0], orm[..., 1] = ao, bytes8(rough * 255)
    dy, dx = np.gradient(height)
    n = np.stack((-dx, dy, np.ones_like(dx)), axis=-1)
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    return [
        Image.fromarray(bytes8(rgb)),
        Image.fromarray(orm),
        Image.fromarray(bytes8(128 + 127 * n)),
        Image.fromarray(bytes8(np.broadcast_to(coat, rough.shape) * 255)),
    ]


def liner(p, inner, rec, shape, seed):
    rng = np.random.default_rng(seed)
    h, w = shape
    y, x = np.ogrid[:h, :w]
    x, y = (x + 0.5) * p.w / w, (y + 0.5) * p.h / h
    grain = rng.standard_normal(shape, dtype=np.float32)
    fiber = gaussian_filter(grain, (0.35, 2.2)) * 3
    mottling = noise(rng, shape, 24)
    ribs = np.sin(x * 2 * np.pi / 7 + 0.08 * mottling)
    tone = np.array((157, 113, 74) if inner else rec["rgb"])
    color = tone + (5 * grain + 3.6 * fiber + 2.2 * mottling + 1.9 * ribs)[..., None]
    rough = np.clip(0.85 + 0.014 * grain + 0.012 * mottling, 0.80, 0.90)
    height = 0.038 * grain + 0.044 * fiber + 0.076 * ribs
    coat = np.zeros(shape, dtype=np.float32)
    edge = np.minimum(np.minimum(x, p.w - x), np.minimum(y, p.h - y))
    crease = np.exp(-(((p.h - y - 2) / 0.75) ** 2)) if p.flap else np.exp(-edge / 1.3)
    color -= 19 * crease[..., None]
    height -= 0.25 * crease
    wear = rec["wear"] * (0.35 if inner else 1)
    if wear:
        cloud = noise(rng, shape, 9)
        dust = np.exp(-edge / 9)
        if p.name.endswith("Wall"):
            dust += 1.5 * np.exp(-(p.h - y) / 38)
        dust = np.clip(dust * (0.54 + 0.28 * cloud + 0.31 * mottling + 0.13 * grain), 0, 1) * wear
        color += (np.array((209, 195, 165)) - color) * dust[..., None] * 0.67
        rough += 0.08 * dust
        for i in range(5):
            cx, cy = rng.random(2) * [p.w, p.h]
            r = (
                np.hypot((x - cx) / rng.uniform(5, 34), (y - cy) / rng.uniform(4, 26))
                + 0.09 * cloud
                + 0.07 * mottling
            )
            patch = (
                np.clip((1.22 - r) * 2, 0, 1) * (0.68 + 0.30 * np.exp(-(((r - 0.87) / 0.1) ** 2))) * wear
            )
            color *= 1 - 0.55 * patch[..., None]
            rough -= 0.37 * patch
        scuff = np.clip((2.4 - edge + 0.8 * grain + 0.7 * fiber) * 0.6, 0, 1) * wear
        color += 66 * scuff[..., None]
        height -= 0.15 * scuff
    tape = rec["tape"]
    film = tape["type"]
    if (
        not inner
        and film != "none"
        and (p.name.startswith("Outer") or p.name in ("LeftWall", "RightWall"))
    ):
        outer = p.flap
        dist = (y if outer else abs(x - p.w / 2)) - tape["width_mm"] / 2
        if not outer:
            dist = np.maximum(dist, y - tape["wrap_mm"])
        mask = (dist + 0.07 * mottling < 0) & (x > 0)
        if film == "bopp":
            color[mask] *= [0.84, 0.88, 0.94]
        elif film == "kraft":
            color[mask] = color[mask] * 0.52 + np.array([143, 95, 50]) * 0.48
        else:
            color[mask] = tape["rgb"] + grain[mask, None] * 2
            if film == "printed":
                color[mask & ((x + 0.55 * y) % 26 < 6)] = [246, 239, 215]
        line = np.exp(-((dist / 0.38) ** 2))
        color += 54 * line[..., None]
        height[mask] *= 0.12 if film == "bopp" else 0.5
        height += 0.12 * line
        rough[mask] = tape["roughness"]
        coat[mask] = tape["clearcoat"]
    rgb, orm, norm, clear = channels(color, rough, height, coat)
    for kind, u, v, width, angle in prints(p, inner, rec, random.Random(seed)):
        split = v == 1.0
        serial = 68000341 if split else int(rng.integers(10000000, 99999999))
        art = decal(kind, serial)
        width = min(width, p.w * 0.39, p.h * 0.93)
        dx = max(1, round(width * w / p.w))
        dy = max(1, round(width * art.height / art.width * h / p.h))
        art = art.resize((dx, dy), Image.Resampling.LANCZOS).rotate(
            angle, Image.Resampling.BICUBIC, expand=True
        )
        left, top = round(u * w - art.width / 2), round((1 - v) * h - art.height / 2)
        pos = (left, top)
        alpha = art.getchannel("A")
        if kind != "handling":
            box = (*pos, left + art.width, top + art.height)
            orm.paste((255, 119, 0), box, alpha)
            norm.paste((128, 128, 255), box, alpha)
            clear.paste(48, box, alpha)
        rgb.paste(art, pos, alpha)
        rec["stickers"].append(
            dict(
                panel=p.name,
                face="inner" if inner else "outer",
                kind=kind,
                serial=serial,
                angle_deg=angle,
                bounds_mm=[
                    max(0, left) * p.w / w,
                    max(0, top) * p.h / h,
                    min(w, left + art.width) * p.w / w,
                    min(h, top + art.height) * p.h / h,
                ],
            )
        )
    return rgb, orm, norm, clear


def cut_edge(w, cross):
    # Oversample the liner/core profile separately from the planar artwork.
    y, x = np.mgrid[:64, :w]
    f = (y + 0.5) / 64
    a = x * (2 * np.pi / 56)
    distance = abs(f - 0.5 - 0.36 * np.sin(a)) / np.sqrt(1 + 3.5 * np.cos(a) ** 2)
    core = np.clip(2 - distance * 33, 0, 1) if cross else np.exp(-(((f - 0.48) / 0.24) ** 2)) * 0.6
    liner = np.clip((abs(f - 0.5) - 0.38) * 45, 0, 1)
    paper = np.maximum(liner, core)
    grain = np.random.default_rng(128).standard_normal((64, w))
    rgb = np.array([62, 36, 20]) + paper[..., None] * [176, 160, 121] + grain[..., None] * 6
    return channels(rgb, 0.88 + 0.015 * grain, 0.68 * paper + 0.04 * grain, ao=155 + 100 * paper)


class Atlas:
    """Metric face rectangles, padded to keep mips from sampling adjacent labels."""

    def __init__(self, parts):
        self.tiles = {}
        longest = max(max(p.w, p.h) for p in parts)
        scale = min(2.6, 1200 / longest)
        gap = 8
        x = y = gap
        row = 0
        for p in parts:
            w, h = max(8, round(scale * p.w)), max(8, round(scale * p.h))
            for side in (False, True):
                if x + w + gap > 3200:
                    x, y, row = gap, y + row + 2 * gap, 0
                self.tiles[p.name, side] = (x, y, w, h)
                x += w + 2 * gap
                row = max(h, row)
        y += row + 2 * gap
        for cross in (True, False):
            self.tiles["edge", cross] = (gap, y, math.ceil(longest * 8) + 1, 64)
            y += 64 + 2 * gap
        self.size = (max(x + w for x, y0, w, h in self.tiles.values()) + gap, y)

    def uv(self, key, u, v):
        x, y, w, h = self.tiles[key]
        return ((x + 0.5 + (w - 1) * u) / self.size[0], 1 - (y + 0.5 + (h - 1) * (1 - v)) / self.size[1])

    def bake(self, folder, parts, rec, seed):
        folder.mkdir(parents=True, exist_ok=True)
        maps = [Image.new(mode, self.size) for mode in ("RGB", "RGB", "RGB", "L")]
        for index, ((name, side), (x, y, w, h)) in enumerate(self.tiles.items()):
            if name == "edge":
                tiles = cut_edge(w, side)
            else:
                tiles = liner(parts[index // 2], side, rec, (h, w), (seed * 41 + index) % (1 << 64))
            for target, source in zip(maps, tiles):
                pad = ((8, 8), (8, 8)) + (((0, 0),) if target.mode == "RGB" else ())
                target.paste(
                    Image.fromarray(np.pad(np.asarray(source), pad, mode="edge")), (x - 8, y - 8)
                )
        for im, name in zip(maps, ("basecolor", "orm", "normal", "clearcoat")):
            im.save(folder / (name + ".png"), compress_level=2)


def shader(stage, path, kind):
    node = UsdShade.Shader.Define(stage, path)
    node.CreateIdAttr(kind)
    return node


def material(stage, folder):
    path = LOOKS + "Kraft"
    mat = UsdShade.Material.Define(stage, path)
    surf = shader(stage, path + "/Surface", "UsdPreviewSurface")
    mat.CreateSurfaceOutput().ConnectToSource(surf.CreateOutput("surface", T.Token))
    surf.CreateInput("clearcoatRoughness", T.Float).Set(0.08)
    uv = shader(stage, path + "/UV", "UsdPrimvarReader_float2")
    uv.CreateInput("varname", T.Token).Set("st")
    st = uv.CreateOutput("result", T.Float2)
    for name, channels in (
        ("basecolor", {"rgb": "diffuseColor"}),
        ("normal", {"rgb": "normal"}),
        ("orm", {"r": "occlusion", "g": "roughness", "b": "metallic"}),
        ("clearcoat", {"r": "clearcoat"}),
    ):
        tex = shader(stage, path + "/" + name, "UsdUVTexture")
        tex.CreateInput("file", T.Asset).Set(Sdf.AssetPath(f"./textures/{folder}/{name}.png"))
        tex.CreateInput("sourceColorSpace", T.Token).Set("sRGB" if name == "basecolor" else "raw")
        tex.CreateInput("st", T.Float2).ConnectToSource(st)
        if name == "normal":
            tex.CreateInput("scale", T.Float4).Set((2, 2, 2, 1))
            tex.CreateInput("bias", T.Float4).Set((-1, -1, -1, 0))
        for channel, key in channels.items():
            output = tex.CreateOutput(channel, T.Float3 if channel == "rgb" else T.Float)
            dtype = {"normal": T.Normal3f, "diffuseColor": T.Color3f}.get(key, T.Float)
            surf.CreateInput(key, dtype).ConnectToSource(output)
    return mat


def mesh(stage, path, points, faces, st=None):
    result = UsdGeom.Mesh.Define(stage, path)
    pts = np.asarray(points, dtype=np.float32) * 0.001
    result.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(pts))
    result.CreateExtentAttr([Gf.Vec3f(*map(float, row)) for row in (pts.min(0), pts.max(0))])
    result.CreateFaceVertexCountsAttr([len(face) for face in faces])
    result.CreateFaceVertexIndicesAttr([i for face in faces for i in face])
    result.CreateSubdivisionSchemeAttr("none")
    if st is not None:
        UsdGeom.PrimvarsAPI(result).CreatePrimvar("st", T.TexCoord2fArray, "faceVarying").Set(
            Vt.Vec2fArray.FromNumpy(np.asarray(st, dtype=np.float32))
        )
    return result.GetPrim()


def warp(p, u, v, profile):
    if not profile:
        return 0.0
    x = u / p.w * 2 - 1
    y = v / p.h
    cubic = y * y * (3 - 2 * y)
    if p.name == "OuterFrontFlap":
        return cubic * (profile["front"] + x * profile["twist"])
    if p.name == "OuterBackFlap":
        return cubic * (profile["back"] * (1 - x * x) + profile["wave"] * math.sin(x * math.pi * 2))
    # Taper at the outer wall rims so the inner bow clears both resting lids.
    return profile["inner"] * math.sin(math.pi * y) * min(1, (1 - abs(x)) * 4)


def skin(stage, path, p, atlas, profile=None):
    """Join the two gridded liners to the cut by shared, chamfered perimeter rings."""
    b = min(0.56, 0.16 * p.t, 0.2 * p.w, 0.2 * p.h)
    nx, ny = (16, 20) if profile else (1, 1)
    points, faces, st = [], [], []

    def vertex(u, v, z):
        points.append(p.point(u, v, z + warp(p, u, v, profile)))
        return len(points) - 1

    def ring(inset, z):
        ids = {}
        for j in range(ny + 1):
            for i in range(nx + 1):
                if inset or i in (0, nx) or j in (0, ny):
                    u = inset + (p.w - 2 * inset) * i / nx
                    v = inset + (p.h - 2 * inset) * j / ny
                    ids[i, j] = vertex(u, v, z)
        if inset:
            inner = z == 0
            for j in range(ny):
                for i in range(nx):
                    keys = [(i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1)]
                    if inner:
                        keys.reverse()
                    faces.append([ids[k] for k in keys])
                    st.extend(
                        atlas.uv((p.name, inner), 1 - a / nx if inner else a / nx, c / ny)
                        for a, c in keys
                    )
        return [
            [ids[i, 0] for i in range(nx + 1)],
            [ids[nx, j] for j in range(ny + 1)],
            [ids[i, ny] for i in reversed(range(nx + 1))],
            [ids[0, j] for j in reversed(range(ny + 1))],
        ]

    rings = [ring(b, 0), ring(0, b), ring(0, p.t - b), ring(b, p.t)]
    for k, (bottom, top) in enumerate(zip(rings, rings[1:])):
        for edge, (lo, hi) in enumerate(zip(bottom, top)):
            cross = edge % 2 == 0
            key = ("edge", cross)
            scale = (p.w if cross else p.h) * 8 / (atlas.tiles[key][2] - 1)
            n = len(lo) - 1
            for i in range(n):
                faces.append([lo[i], lo[i + 1], hi[i + 1], hi[i]])
                for a, c in ((i, k), (i + 1, k), (i + 1, k + 1), (i, k + 1)):
                    if p.flap and edge == 0:
                        # The hinge is scored, not a cut. Turn the liner over the fold.
                        st.append(atlas.uv((p.name, False), a / n, (1 + c * 0.65) / p.h))
                    else:
                        st.append(atlas.uv(key, a / n * scale, (0, 0.08, 0.92, 1)[c]))
    return mesh(stage, path, points, faces, st)


def crease(stage, p, atlas):
    """Thin folded liner across the mechanical clearance below an outer hinge."""
    # Follow the wall up to the stationary pivot. The moving return is part
    # of the flap skin. Keep the inner flap ends inside this fold.
    rise = p.t + 1.5
    profile = [
        (-0.8, -0.7),
        (0.1, 0.25),
        (0.45, 1.1),
        (1.77, rise - 0.55),
        (1.85, rise + 0.18),
        (1.36, rise + 0.18),
        (1.23, rise - 0.5),
        (-0.12, 1.3),
    ]
    points, faces, st = [], [], []
    for offset, z in profile:
        points.extend(p.point(x, p.h + z, p.t + offset) for x in (0.38, p.w - 0.38))
    for i in range(len(profile)):
        j = (i + 1) % len(profile)
        faces.append([2 * i, 2 * i + 1, 2 * j + 1, 2 * j])
        for u, k in ((0, i), (1, i), (1, j), (0, j)):
            st.append(atlas.uv((p.name, False), u, 1 - (1 + abs(profile[k][1])) / p.h))
    for side in (0, 1):
        face = list(range(side, len(points), 2))
        if side:
            face.reverse()
        faces.append(face)
        for index in face:
            off, z = profile[index // 2]
            st.append(atlas.uv((p.name, False), (off + 2) / p.w, 1 - (z + 2) / p.h))
    mesh(stage, p.owner + "/Visual/" + p.name + "Crease", points, faces, st)


def prism(stage, path, lower, upper, physics=None):
    n = len(lower)
    faces = [list(reversed(range(n))), list(range(n, 2 * n))]
    faces += [[i, (i + 1) % n, (i + 1) % n + n, i + n] for i in range(n)]
    prim = mesh(stage, path, lower + upper, faces)
    if physics:
        UsdPhysics.CollisionAPI.Apply(prim)
        UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr("convexHull")
        prim.AddAppliedSchema("PhysxCollisionAPI")
        prim.CreateAttribute("physxCollision:contactOffset", T.Float, custom=False).Set(0.00025)
        prim.CreateAttribute("physxCollision:restOffset", T.Float, custom=False).Set(0.0)
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(
            UsdShade.Material.Get(stage, LOOKS + physics),
            UsdShade.Tokens.weakerThanDescendants,
            "physics",
        )
        UsdGeom.Imageable(prim).CreateVisibilityAttr("invisible")
    return prim


def preserve_inertia(stage, p):
    # PhysX otherwise integrates the proxy hulls, moving the COM as tabs are added.
    rigid = stage.GetPrimAtPath(p.owner)
    mass = UsdPhysics.MassAPI(rigid)
    dim2 = ((np.array([p.w, p.h, p.t]) @ p.basis) * 0.001) ** 2
    diag = mass.GetMassAttr().Get() * (dim2.sum() - dim2) / 12
    mass.CreateCenterOfMassAttr(Gf.Vec3f(*map(float, p.center * 0.001)))
    mass.CreateDiagonalInertiaAttr(Gf.Vec3f(*map(float, diag)))
    mass.CreatePrincipalAxesAttr(Gf.Quatf(1))


def warped_contact(stage, p, profile):
    # Triangular footprints keep twisted slabs strictly convex. Adjacent hulls
    # share the same vertical plane and vertices, without overlapping volumes.
    xs = (
        [0, 1]
        if p.name == "OuterFrontFlap"
        else (np.linspace(0, 1, 9) if p.name == "OuterBackFlap" else [0, 0.125, 0.875, 1])
    )
    count = 0
    for j in range(6):
        for left, right in zip(xs, xs[1:]):
            corners = [
                (u * p.w, v * p.h / 6) for u, v in ((left, j), (right, j), (right, j + 1), (left, j + 1))
            ]
            low = [p.point(u, v, warp(p, u, v, profile)) for u, v in corners]
            for triangle in ((0, 1, 2), (0, 2, 3)):
                bottom = [low[k] for k in triangle]
                prism(
                    stage,
                    p.owner + f"/Contact/WarpedSeg_{count:03}",
                    bottom,
                    [a + [0, 0, p.t] for a in bottom],
                    "Contact",
                )
                count += 1


def contact_recipe(parts, seed=None):
    rng = random.Random(seed or 0)
    front = next(p for p in parts if p.name == "OuterFrontFlap")
    f = min(1, front.h / 150)
    scale = rng.uniform(0.65, 1.14) * f if seed is not None else (1 if front.h >= 150 else 4 / 7)
    profile = dict(
        front=3.5 * scale, twist=1.5 * scale, back=-2.5 * scale, wave=0.52 * scale, inner=2.25 * scale
    )
    tabs = {}
    for p in parts:
        if not p.name.startswith("Outer"):
            continue
        tabs[p.name] = []
        for i in range(rng.randint(2, 3) if seed is not None else 3):
            tabs[p.name].append(
                dict(
                    u_mm=p.w * ((0.18, 0.47, 0.76)[i] + rng.uniform(-0.038, 0.038)),
                    width_mm=min(p.w * 0.12, rng.uniform(10, 19)),
                    length_mm=min(p.h * 0.75, rng.uniform(10, 15.5)),
                    curl_mm=min(p.h * 0.48, rng.uniform(3.5, 5.8)),
                )
            )
    return profile, tabs


def curled_tabs(stage, p, tabs, profile):
    # A released strip curls up from the adhesive side towards the slit.
    # Use short solid chord segments so the concave pocket remains accessible.
    for i, tab in enumerate(tabs):
        u, w = tab["u_mm"], tab["width_mm"]
        length, curl = tab["length_mm"], tab["curl_mm"]
        run = math.sqrt(max(0.25 * length ** 2, length ** 2 - 1.36 * curl ** 2))

        def section(t):
            v = p.h - run * (1 - t)
            return [
                p.point(a, v, p.t + warp(p, a, v, profile) + curl * t * t + 0.03)
                for a in (u - w / 2, u + w / 2)
            ]

        for j in range(4):
            bottom = section(j / 4) + section((j + 1) / 4)[::-1]
            top = [pt + [0, 0, 0.32] for pt in bottom]
            key = f"/TapeTab_{i}_{j}"
            prism(stage, p.owner + "/Contact" + key, bottom, top, "TapeContact")
            visible = prism(stage, p.owner + "/Visual" + key, bottom, top)
            UsdShade.MaterialBindingAPI.Apply(visible).Bind(
                UsdShade.Material.Get(stage, LOOKS + "TapeFilm")
            )


def contacts(stage, parts, atlas, profile, tabs, selection):
    variants = stage.GetDefaultPrim().GetVariantSets().AddVariantSet("cartonContact")
    for name in CONTACTS:
        variants.AddVariant(name)
        variants.SetVariantSelection(name)
        bowed = name in ("warped_flaps", "tabs_and_warp")
        residual = name in ("tape_tabs", "tabs_and_warp")
        with variants.GetVariantEditContext():
            if residual:
                mat = UsdShade.Material.Define(stage, LOOKS + "TapeContact")
                api = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
                api.CreateStaticFrictionAttr(0.47)
                api.CreateDynamicFrictionAttr(0.36)
                api.CreateRestitutionAttr(0)
            for p in parts:
                if not p.flap or not (bowed or residual and p.name in tabs):
                    continue
                preserve_inertia(stage, p)
                UsdGeom.Xform.Define(stage, p.owner + "/Contact")
                visual = UsdGeom.Xform.Define(stage, p.owner + "/Visual").GetPrim()
                UsdShade.MaterialBindingAPI.Apply(visual).Bind(
                    UsdShade.Material.Get(stage, LOOKS + "Cardboard")
                )
                if bowed:
                    stage.OverridePrim(p.path).SetActive(False)
                    stage.OverridePrim(p.owner + "/Visual/Flat").SetActive(False)
                    skin(stage, p.owner + "/Visual/Bowed", p, atlas, profile)
                    warped_contact(stage, p, profile)
                if residual and p.name in tabs:
                    curled_tabs(stage, p, tabs[p.name], profile if bowed else None)
    variants.SetVariantSelection(selection)


def looks(stage, parts, atlas, rec, folder):
    legacy = rec["name"] == "legacy_plain"
    mat = UsdShade.Material.Get(stage, LOOKS + "Cardboard") if legacy else material(stage, folder)
    film = UsdShade.Material.Define(stage, LOOKS + "TapeFilm")
    shader_node = shader(stage, LOOKS + "TapeFilm/Surface", "UsdPreviewSurface")
    film.CreateSurfaceOutput().ConnectToSource(shader_node.CreateOutput("surface", T.Token))
    tape = rec["tape"]
    rgb = tape["rgb"] if tape["type"] in ("printed", "colored", "kraft") else (226, 198, 147)
    shader_node.CreateInput("diffuseColor", T.Color3f).Set(tuple((c / 255) ** 2.2 for c in rgb))
    shader_node.CreateInput("roughness", T.Float).Set(tape["roughness"])
    shader_node.CreateInput("clearcoat", T.Float).Set(tape["clearcoat"])
    if legacy:
        return
    for p in parts:
        visual = UsdGeom.Xform.Define(stage, p.owner + "/Visual").GetPrim()
        UsdShade.MaterialBindingAPI.Apply(visual).Bind(mat)
        UsdGeom.Imageable(stage.GetPrimAtPath(p.path)).CreateVisibilityAttr("invisible")
        skin(stage, p.owner + "/Visual/" + ("Flat" if p.flap else p.name), p, atlas)
        if p.name in ("FrontWall", "BackWall"):
            crease(stage, p, atlas)


def packing_material(stage, directory, name, color, roughness):
    path = LOOKS + name
    mat = UsdShade.Material.Define(stage, path)
    surface = shader(stage, path + "/Surface", "UsdPreviewSurface")
    mat.CreateSurfaceOutput().ConnectToSource(surface.CreateOutput("surface", T.Token))
    surface.CreateInput("diffuseColor", T.Color3f).Set(color)
    surface.CreateInput("roughness", T.Float).Set(roughness)
    rng = np.random.default_rng(131)
    relief = noise(rng, (256, 256), 2) * .09
    if name == "BubbleWrap":
        surface.CreateInput("clearcoat", T.Float).Set(.65)
        surface.CreateInput("clearcoatRoughness", T.Float).Set(.19)
        # Staggered air cells on a 64 mm repeat. Keep the backing opaque.
        y, x = np.indices(relief.shape)
        r2 = ((x + 16 * (y // 32)) % 32 - 16)**2 + (y % 32 - 16)**2
        relief += 9 * np.sqrt(np.maximum(0, 1 - r2 / 196)) + noise(rng, relief.shape, 6)
    dy, dx = np.gradient(relief)
    normal = np.stack((-dx, dy, np.ones_like(dx)), -1)
    normal /= np.linalg.norm(normal, axis=-1, keepdims=True)
    file = Path("textures/contents") / (name + ".png")
    (directory / file).parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray((128 + 127 * normal).astype(np.uint8)).save(directory / file)
    uv = shader(stage, path + "/UV", "UsdPrimvarReader_float2")
    uv.CreateInput("varname", T.Token).Set("st")
    tex = shader(stage, path + "/Normal", "UsdUVTexture")
    tex.CreateInput("file", T.Asset).Set(Sdf.AssetPath("./" + file.as_posix()))
    tex.CreateInput("sourceColorSpace", T.Token).Set("raw")
    for axis in "ST":
        tex.CreateInput("wrap" + axis, T.Token).Set("repeat")
    tex.CreateInput("scale", T.Float4).Set((2, 2, 2, 1))
    tex.CreateInput("bias", T.Float4).Set((-1, -1, -1, 0))
    tex.CreateInput("st", T.Float2).ConnectToSource(uv.CreateOutput("result", T.Float2))
    surface.CreateInput("normal", T.Normal3f).ConnectToSource(tex.CreateOutput("rgb", T.Float3))
    return mat


def packing_piece(stage, root, name, bounds, mat):
    """Closed pleated top and side walls, with a conservative convex contact hull."""
    x0, x1, y0, y1, floor, top = bounds
    n = 49
    v, u = np.mgrid[0:1:n*1j, 0:1:n*1j]
    x, y = x0 + u * (x1 - x0), y0 + v * (y1 - y0)
    rng = np.random.default_rng(371)
    if name == "EPE":
        drop = 3 * (1 + np.cos(y * .17 + .4 * np.sin(x * .08))) + 6 * u**12
    elif name == "InnerBox":
        drop = np.zeros_like(u)
    else:
        crinkle = noise(rng, u.shape, 4)
        drop = 16 * ((2*u-1)**4 + (2*v-1)**4) + 4 * abs(crinkle)
        drop += noise(rng, u.shape, 1) * (1.6 if name == "BubbleWrap" else 3)
    z = top - np.minimum(drop - drop.min(), .44 * (top - floor))
    points = np.stack((x, y, z), -1).reshape(-1, 3).tolist()
    faces = []
    for i in range(n*n - n):
        if i % n != n-1:
            faces.extend(((i, i+1, i+n+1), (i, i+n+1, i+n)))
    ring = np.arange(n*n).reshape(n, n)
    edge = np.r_[ring[0,:-1], ring[:-1,-1], ring[-1,:0:-1], ring[:0:-1,-1]].tolist()
    bottom = []
    for i in edge:
        bottom.append(len(points))
        points.append([*points[i][:2], floor])
    for j in range(len(edge)):
        faces.append((bottom[j-1], bottom[j], edge[j], edge[j-1]))
    faces.append(bottom[::-1])
    st = [[points[i][0]/64, (points[i][1] + points[i][2]*.25)/64] for f in faces for i in f]
    visual = mesh(stage, root + name, points, faces, st)
    UsdShade.MaterialBindingAPI.Apply(visual).Bind(mat)
    rect = [(x0,y0), (x1,y0), (x1,y1), (x0,y1)]
    prism(stage, root + "Contact_" + name, [(a,b,floor) for a,b in rect],
          [(a,b,top) for a,b in rect], "Contact")


def packing_variants(stage, parts, directory, selection):
    variants = stage.GetDefaultPrim().GetVariantSets().AddVariantSet("cartonContents")
    bottom = next(p for p in parts if p.name == "BottomPanel")
    height = next(p.h for p in parts if p.name == "FrontWall")
    t = bottom.t
    margin = min(7., .07 * min(bottom.w, bottom.h))
    x0 = y0 = t + margin
    x1, y1 = t + bottom.w - margin, t + bottom.h - margin
    root = "/Carton/CartonBody/Contents/"
    for mode in CONTENTS:
        variants.AddVariant(mode)
        variants.SetVariantSelection(mode)
        if mode == "empty":
            continue
        with variants.GetVariantEditContext():
            UsdGeom.Xform.Define(stage, root[:-1])
            if mode == "foam_and_wrap":
                top = height - min(25 if height > 160 else 20, .8 * (height-t))
                mid = (x0+x1)/2
                foam = packing_material(stage, directory, "EPE", (.83, .84, .86), .68)
                film = packing_material(stage, directory, "BubbleWrap", (.79, .095, .115), .22)
                packing_piece(stage, root, "EPE", (x0, mid, y0, y1, t, top), foam)
                packing_piece(stage, root, "BubbleWrap", (mid, x1, y0, y1, t, top), film)
            else:
                top = min(height * .86, height - min(16, .8 * (height-t)))
                split = y0 + .48 * (y1-y0)
                board = packing_material(stage, directory, "InnerBox", (.52, .295, .134), .74)
                pad = packing_material(stage, directory, "KraftPad", (.39, .203, .085), .81)
                packing_piece(stage, root, "InnerBox", (x0, x1, y0, split, t, top), board)
                packing_piece(stage, root, "KraftPad", (x0, x1, split, y1, t, top), pad)
    variants.SetVariantSelection(selection)


def upgrade_carton(
    path,
    layer=None,
    *,
    appearance="legacy_plain",
    contact="legacy_contact",
    contents="empty",
    seed=None,
    shade=None,
    tape=None,
    warp_scale=1.0,
    tab_length=None,
    tab_curl=None,
):
    """Author from an anonymous copy so re-running never accumulates old variant specs."""
    path = Path(path).resolve()
    if layer is None:
        layer = base.legacy_layer(Sdf.Layer.FindOrOpen(str(path)))
    stage = Usd.Stage.Open(layer)
    if seed is not None:
        # Match the rebound wrapper's defaults without depending on its script.
        # CartonHinges supplies the velocity drives when attached by the caller.
        for key, value in (("holdProbability", 0.5), ("holdDeg", 150.0), ("velocityDamping", 0.032)):
            stage.GetDefaultPrim().CreateAttribute("carton:" + key, T.Float).Set(value)
    parts = list(panels(stage))
    atlas = Atlas(parts)
    profile, tabs = contact_recipe(parts, seed)
    profile = {name: value * warp_scale for name, value in profile.items()}
    for group in tabs.values():
        for tab in group:
            tab["length_mm"] = tab_length or tab["length_mm"]
            tab["curl_mm"] = tab_curl or tab["curl_mm"]
    variants = stage.GetDefaultPrim().GetVariantSets().AddVariantSet("cartonAppearance")
    modes = APPEARANCES + (("random",) if appearance == "random" else ())
    for mode in modes:
        variants.AddVariant(mode)
        variants.SetVariantSelection(mode)
        dr = mode == "random"
        folder = mode if seed is None else f"{path.stem}_{seed}/{mode}"
        rec = recipe(mode, seed if dr else 0, shade_override=shade, tape_override=tape)
        if mode != "legacy_plain":
            atlas.bake(path.parent / "textures" / folder, parts, rec, seed if dr else 572)
        if mode == appearance:
            chosen = rec
        with variants.GetVariantEditContext():
            looks(stage, parts, atlas, rec, folder)
    variants.SetVariantSelection("legacy_plain")
    contacts(stage, parts, atlas, profile, tabs, contact)
    requested_contents = contents
    if contents == "random":
        contents = random.Random(f"{seed}/contents").choice(CONTENTS)
    packing_variants(stage, parts, path.parent, contents)
    variants.SetVariantSelection(appearance)
    if stage.GetCompositionErrors():
        raise RuntimeError(stage.GetCompositionErrors())
    if not layer.Export(str(path), args={"format": "usdc"}):
        raise RuntimeError(f"Failed to write {path}")
    print(f"Built {path}", flush=True)
    return dict(
        seed=seed,
        appearance=chosen,
        contact=contact,
        contents=contents,
        requested_contents=requested_contents,
        warp_mm=profile,
        tabs=tabs,
        bounds_origin="top left of printed face",
        tab_thickness_mm=0.32,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--custom", action="store_true")
    for arg in ("length", "width", "height", "outer-flap", "inner-flap", "thickness"):
        parser.add_argument("--" + arg + "-mm", type=float, default=6 if arg == "thickness" else None)
    parser.add_argument("--appearance", choices=(*APPEARANCES, "random"), default="random")
    parser.add_argument("--contents", choices=(*CONTENTS, "random"), default="empty")
    parser.add_argument("--contact", choices=CONTACTS, default="legacy_contact")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--shade", choices=tuple(SHADES), help="Override random cardboard shade")
    parser.add_argument(
        "--tape",
        choices=("bopp", "kraft", "printed", "colored", "none"),
        help="Override random pre-slit tape",
    )
    parser.add_argument("--warp-scale", type=float, default=1.0)
    parser.add_argument("--tab-length-mm", type=float)
    parser.add_argument("--tab-curl-mm", type=float)
    parser.add_argument("--output", type=Path, default=Path("custom/carton.usd"))
    args = parser.parse_args()
    if not args.custom:
        for folder in ("carton", "carton_f4", "carton_f2s"):
            upgrade_carton(base.ASSETS / folder / "carton.usd")
        return
    length, width, height, t = args.length_mm, args.width_mm, args.height_mm, args.thickness_mm
    if (
        not all(x and math.isfinite(x) and x > 0 for x in (length, width, height, t))
        or min(length, width, height) <= 3 * t
    ):
        parser.error("Specify three finite dimensions greater than three positive board thicknesses")
    outer = width / 2 if args.outer_flap_mm is None else args.outer_flap_mm
    inner = min(width / 2, length * 0.49) if args.inner_flap_mm is None else args.inner_flap_mm
    if (args.shade or args.tape) and args.appearance != "random":
        parser.error("Use --appearance random for shade or tape overrides")
    if not 0 < args.warp_scale <= 1.5:
        parser.error("Expected a warp scale in (0, 1.5]")
    if args.tab_length_mm is not None and not 8 <= args.tab_length_mm <= min(16, outer):
        parser.error("Tab length must be 8–16 mm and fit on the flap")
    if args.tab_curl_mm is not None and not 3 <= args.tab_curl_mm <= min(6, outer * 0.48):
        parser.error("Tab curl must be 3–6 mm and fit on the flap")
    if not (0 < outer <= width / 2 + 1.8 and 0 < inner <= length / 2):
        parser.error("Flaps must have positive depths and cannot extend beyond their centerlines")
    path = args.output.resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    source = Sdf.Layer.FindOrOpen(str(base.ASSETS / "carton/carton.usd"))
    dims = (length, width, height)
    layer = base.build_base(
        source, None, "custom", tuple(x * 0.001 for x in dims), outer * 0.001, inner * 0.001, t * 0.001
    )
    data = upgrade_carton(
        path,
        layer,
        appearance=args.appearance,
        contact=args.contact,
        contents=args.contents,
        seed=args.seed,
        shade=args.shade,
        tape=args.tape,
        warp_scale=args.warp_scale,
        tab_length=args.tab_length_mm,
        tab_curl=args.tab_curl_mm,
    )
    data.update(
        asset=path.name, dimensions_mm=dims, thickness_mm=t, outer_flap_mm=outer, inner_flap_mm=inner
    )
    content = json.dumps(data, indent=2, allow_nan=False)
    # Keep per-asset copies when a batch shares one directory.
    path.with_suffix(".manifest.json").write_text(content, encoding="utf-8")
    (path.parent / "manifest.json").write_text(content, encoding="utf-8")


if __name__ == "__main__":
    main()
