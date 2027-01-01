"""Rebuild F1's visual finishes with Isaac Sim 6.2's standalone python.bat.

The visual charts use the F1 CAD's link-local axes. Coordinates used to lay
out the artwork are in millimetres. No Kit or hardware photos are needed to
rebuild the USD and PNGs.
"""

import argparse
from dataclasses import dataclass
import os
from pathlib import Path
import sys
import tempfile

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import gaussian_filter
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

# Standalone Isaac Python does not activate Kit's USD extension.
_USD_DLL_FOLDER = None
try:
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade, Vt
except ModuleNotFoundError as exc:
    if exc.name != "pxr":
        raise
    sdk = Path(os.environ.get("ISAAC_PATH", Path(sys.executable).parents[2]))
    for extension in sorted((sdk / "extscache").glob("omni.usd.libs-*"), reverse=True):
        if (extension / "pxr").is_dir():
            sys.path.insert(0, str(extension))
            if os.name == "nt":
                _USD_DLL_FOLDER = os.add_dll_directory(str(extension / "bin"))
            break
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade, Vt


HERE = Path(__file__).resolve().parent
ASSET = HERE / "f1.usd"
LOOKS = Sdf.Path("/F1/Looks")
TYPES = Sdf.ValueTypeNames


@dataclass(frozen=True)
class Finish:
    color: tuple
    roughness: float
    metallic: float = 0.
    relief: float = .027
    coat: tuple = (0., .20)
    grain: str = "polymer"
    detail: str = ""
    emission: tuple = (0., 0., 0.)
    size: int = 512


PEARL = (235, 236, 234)
ARM_WHITE = (242, 242, 240)
CHARCOAL = (34, 36, 41)
VISOR = (12, 14, 18)
ALUMINUM = (183, 199, 215)
TEXTURED_COAT = {"head", "rear_camera", "torso", "controls", "chassis_side"}

FINISHES = {
    "PearlShell": Finish(PEARL, .28, .02, coat=(.28, .14)),
    "Visor": Finish(VISOR, .075, .04, .005, (.85, .045)),
    "HeadShell": Finish(PEARL, .28, .02, coat=(.28, .14), detail="head", size=1024),
    "RearCameraTrim": Finish(PEARL, .28, .02, coat=(.28, .14), detail="rear_camera", size=1024),
    "Torso": Finish(PEARL, .28, .02, coat=(.28, .14), detail="torso", size=2048),
    "RearControls": Finish(PEARL, .28, .02, coat=(.28, .14), detail="controls",
                           emission=(.34, 1.18, 2.3), size=1024),
    # A low fill reproduces the visible button faces in the deep CAD bores.
    "EStopInsert": Finish((177, 19, 38), .15, .02, .014, (.68, .075),
                          emission=(.20, .009, .021)),
    "PowerCenter": Finish((187, 193, 196), .37, .57, .025, grain="brush",
                          emission=(.10, .105, .11)),
    "NeckPolymer": Finish(CHARCOAL, .47, .02),
    "Bumper": Finish((29, 30, 32), .51, .01, .064),
    "ChassisSide": Finish(PEARL, .28, .02, coat=(.28, .14), detail="chassis_side"),
    "Deck": Finish((30, 31, 33), .54, .03, .043),
    "AnodizedBlack": Finish((30, 34, 42), .45, .19, .047, grain="brush"),
    "DarkTitanium": Finish((73, 83, 94), .38, .52, .035, grain="brush"),
    "OpticalGlass": Finish((9, 17, 26), .085, .31, .003, (.68, .055)),
    "LidarGlass": Finish((14, 20, 26), .065, .35, .005, (.83, .045)),
    "CameraHousing": Finish((20, 27, 38), .46, .15, .038, grain="brush"),
    "ForeheadPlate": Finish((32, 34, 38), .31, .12, detail="forehead"),
    "ChestLens": Finish((25, 27, 30), .20, .22, detail="chest_lens"),
    "BrushedAluminum": Finish(ALUMINUM, .30, .83, .050, grain="brush"),
    "WristCap": Finish(ALUMINUM, .23, .89, .048, grain="radial", detail="cap"),
    "Chrome": Finish((231, 234, 237), .096, .96, .006, (.28, .065)),
    "SpineSide": Finish(PEARL, .28, .02, coat=(.28, .14), detail="spine", size=1024),
    "ArmPaint": Finish(ARM_WHITE, .19, .02, .020, (.45, .11)),
    "ArmAlignment": Finish(ARM_WHITE, .19, .02, .020, (.45, .11), detail="alignment"),
    "JointGasket": Finish((58, 60, 63), .42, .10),
    "GripBarrel": Finish((105, 113, 120), .35, .62, .026, grain="brush",
                         detail="gripper", size=1024),
    "Tire": Finish((24, 25, 27), .82, 0., .09, grain="rubber"),
    "WheelHub": Finish((37, 39, 43), .38, .22, .029, detail="wheel", size=1024),
    "Ultrasonic": Finish(PEARL, .27, .02, coat=(.22, .16), detail="ultrasonic"),
    "CornerLED": Finish(PEARL, .28, .02, coat=(.28, .14), detail="corner_led",
                        emission=(1.6, .12, 1.45), size=1024),
}

# (horizontal min, width, vertical min, height) in chart millimetres.
HEAD_CHART = (-100., 240., -85., 270.)
REAR_HEAD_CHART = (-25., 50., 5., 100.)
CONTROL_CHART = (-90., 180., 253., 155.)
SPINE_CHART = (-85., 560., -100., 225.)
CORNER_CHART = (190., 90., 35., 98.)
BARREL_CHART = (-15., 280., 110., 137.)
FOREHEAD_CHART = (-66., 132., -17., 34.)
ULTRASONIC_CHART = (-29., 58., -15., 30.)
WHEEL_CHART = (-72., 144., -72., 144.)
TORSO_RADIUS = 125.


def soft_edge(distance, width):
    return np.clip(.5 - distance / width, 0., 1.)


def capsule(x, y, cx, cy, half_width, half_height):
    radius = min(half_width, half_height)
    dx = np.maximum(abs(x - cx) - (half_width - radius), 0)
    dy = np.maximum(abs(y - cy) - (half_height - radius), 0)
    return np.hypot(dx, dy) - radius


def grid(x, y, cx, cy, step, count, slot, slant=0.):
    """Signed distance to a staggered matrix of short pill-shaped apertures."""
    dx, dy = x - cx, y - cy
    col = np.clip(np.rint(dx / step[0]), -count[0], count[0])
    dy = dy - (col % 2 - .5) * step[1] * .48
    dx = dx - col * step[0]
    dy = dy - np.clip(np.rint(dy / step[1]), -count[1], count[1]) * step[1]
    return capsule(dx - slant * dy, dy, 0., 0., *slot)


def chart_coords(u, v, chart):
    x, width, y, height = chart
    return x + u * width, y + v * height


class Maps:
    def __init__(self, finish):
        size = finish.size
        t = (np.arange(size, dtype=np.float32) + .5) / size
        self.u, self.v = t[None, :], 1 - t[:, None]
        rng = np.random.default_rng(128)
        fine = gaussian_filter(rng.standard_normal((size, size), dtype=np.float32),
                               .65 * size / 512, mode="wrap")
        broad = gaussian_filter(fine, 2.5 * size / 512, mode="wrap")
        self.height = fine.copy()
        if finish.grain == "brush":
            brush = gaussian_filter(rng.standard_normal(size, dtype=np.float32), .85, mode="wrap")
            self.height = .35 * fine + .90 * brush[:, None]
        elif finish.grain == "radial":
            r = np.hypot(self.u - .5, self.v - .5)
            self.height += .45 * np.sin(2 * np.pi * 177 * r + 1.2 * broad)
        elif finish.grain == "rubber":
            self.height += .14 * np.cos(2 * np.pi * 13 * self.u) * np.cos(2 * np.pi * 7 * self.v)
        self.color = np.array(finish.color, dtype=np.float32) + (
            .9 * fine + 1.5 * broad + (.8 if finish.grain != "polymer" else .18) * self.height
        )[..., None]
        self.roughness = finish.roughness + .025 * self.height
        self.metal = np.full_like(fine, finish.metallic)
        self.ao = np.ones_like(fine)
        self.coat = np.full_like(fine, finish.coat[0])
        self.coat_roughness = np.full_like(fine, finish.coat[1])
        self.emission = None

    def paint(self, mask, color, roughness=None, metal=None, coat=None):
        self.color += mask[..., None] * (np.asarray(color, dtype=np.float32) - self.color)
        if roughness is not None:
            self.roughness += mask * (roughness - self.roughness)
        if metal is not None:
            self.metal += mask * (metal - self.metal)
        if coat is not None:
            self.coat += mask * (coat[0] - self.coat)
            self.coat_roughness += mask * (coat[1] - self.coat_roughness)

    def recess(self, distance, width, color, depth=.8):
        mask = soft_edge(distance, width)
        self.paint(mask, color, .49)
        self.ao -= .35 * mask
        self.height -= depth * mask

    def images(self, finish):
        dh_dv, dh_du = np.gradient(self.height)
        dx, dy = dh_du * finish.relief, dh_dv * finish.relief
        normal = np.stack((-dx, dy, np.ones_like(dx)), axis=2)
        normal /= np.linalg.norm(normal, axis=2, keepdims=True)
        images = {
            "basecolor": self.color,
            "orm": np.stack((self.ao, self.roughness, self.metal), axis=2) * 255,
            "normal": (normal * .5 + .5) * 255,
        }
        if finish.detail in TEXTURED_COAT:
            images["coat"] = np.stack((self.coat, self.coat_roughness, np.zeros_like(dx)), axis=2) * 255
        if self.emission is not None:
            images["emissive"] = self.emission
        elif any(finish.emission):
            images["emissive"] = np.full_like(self.color, 255.)
        return {key: Image.fromarray(np.rint(data).clip(0, 255).astype(np.uint8))
                for key, data in images.items()}


def font(name, size):
    return ImageFont.truetype(str(Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts" / name), size)


def lettering(image, label, face, box):
    """Fit a tightly cropped, antialiased glyph run into an atlas rectangle."""
    typeface = font(face, 192)
    left, top, right, bottom = typeface.getbbox(label)
    part = Image.new("L", (right - left, bottom - top))
    ImageDraw.Draw(part).text((-left, -top), label, font=typeface, fill=255)
    x0, y0, x1, y1 = [round(value * image.width) for value in box]
    image.paste(part.resize((x1-x0, y1-y0), Image.Resampling.LANCZOS), (x0, y0))


def chest_logo(size):
    image = Image.new("L", (size, size))
    # Each letter has an independent stencil so the H and Q can share a stroke.
    pen = ImageDraw.Draw(image)
    def point(u, v):
        return ((.129 + .050 * u) * size, (.535 + .034 * v) * size)
    weight = round(.004 * size)
    pen.line([point(.05, 0), point(.05, 1)], fill=255, width=weight)
    pen.line([point(.05, .49), point(.49, .49)], fill=255, width=weight)
    pen.line([point(.40, 0), point(.40, 1)], fill=255, width=weight)
    pen.ellipse((*point(.36, .035), *point(.89, .95)), outline=255, width=weight)
    pen.line([point(.68, .68), point(.99, 1.06)], fill=255, width=weight)
    lettering(image, "HUAQIN", "arialbd.ttf", (.183, .537, .232, .551))
    lettering(image, "华勤技术", "msyhbd.ttc", (.183, .556, .232, .572))
    return gaussian_filter(np.asarray(image, dtype=np.float32) / 255, .45)


def paint_head(maps):
    x, z = chart_coords(maps.u, maps.v, HEAD_CHART)
    # The visor join slopes rearward as it rises over the ear aperture.
    seam = visor_seam(z)
    black = soft_edge(seam - x, 1.05)
    maps.paint(black, VISOR, .075, .04, (.85, .045))
    maps.recess(abs(x - seam) - .55, .55, (59, 61, 64), .37)


def visor_seam(z):
    return np.interp(z, [-85., -60., -20., 25., 70., 120., 156., 180.],
                     [106., 91., 54., 25., -1., -30., -51., -75.])


def paint_rear_camera(maps):
    x, z = chart_coords(maps.u, maps.v, REAR_HEAD_CHART)
    bezel = capsule(x, z, 0., 55.5, 13.2, 40.)
    maps.paint(soft_edge(bezel, .58), (183, 188, 193), .29, .61, (.15, .12))
    maps.recess(abs(bezel) - .42, .46, (108, 112, 115), .35)


def paint_torso(maps):
    angle = 2 * np.pi * (maps.u - .25)
    u = TORSO_RADIUS * angle
    z = 600 * maps.v
    front = abs((angle + np.pi) % (2 * np.pi) - np.pi)
    # The black side housing meets the white bib at the swept CAD shut line.
    wrap_z = np.interp(front, [0., .40, .65, .92, 1.20, 1.64, 2.28, 2.82, np.pi],
                       [60., 62., 82., 125., 192., 218., 252., 271., 275.])
    wrap = soft_edge(z - wrap_z, 1.5)
    collar_z = 405. + 59. * np.clip(front / 1.55, 0., 1.) ** 1.25
    collar = soft_edge(collar_z - z, 1.45)
    maps.paint(np.maximum(wrap, collar), CHARCOAL, .47, .02, (.02, .30))

    # The low point and rising shoulders of the crescent follow its recess.
    crescent = 324. + 70. * np.clip(front / .75, 0., 1.9) ** 3.2
    panel = soft_edge(crescent - z, 1.4) * soft_edge(z - collar_z, 1.4)
    maps.paint(panel, VISOR, .078, .04, (.83, .047))
    maps.recess(abs(z - crescent) - .45 + 60. * (front > .83), .75, (27, 29, 33), .55)
    logo = chest_logo(maps.color.shape[0])
    maps.paint(logo, (74, 77, 82), .35, .015)
    for sign in (-1, 1):
        speaker = grid(u, z, sign * 94., 292., (5.0, 6.2), (2, 2), (.89, 2.17), -.16)
        flank = grid(u, z, sign * 171., 221., (4.4, 5.2), (2, 3), (.85, 1.96), -.33)
        # The right-hand chest print sits next to the apertures, as on the
        # factory bib. Keep its upper edge clear of the speaker matrix.
        if sign < 0:
            speaker = grid(u, z, -100., 309., (5.0, 6.2), (2, 2), (.89, 2.17), -.16)
        maps.recess(np.minimum(speaker, flank), .70, (66, 68, 71), .45)
        side_u = (u + 2 * np.pi * TORSO_RADIUS) % (2 * np.pi * TORSO_RADIUS)
        for offset, middle, rows in ((199., 151., 5), (278., 171., 9)):
            vent_u = offset if sign > 0 else 2 * np.pi * TORSO_RADIUS - offset
            vent = grid(side_u, z, vent_u, middle, (5.7, 6.4), (2, rows), (1.05, 2.2), .65)
            maps.recess(vent, .73, (17, 18, 21), .63)


def paint_controls(maps):
    x, z = chart_coords(maps.u, maps.v, CONTROL_CHART)
    maps.paint(soft_edge(z - 275. + .0014 * x*x, .95),
               CHARCOAL, .47, .02, (.02, .30))
    red = np.hypot(x + 24.7, z - 358.)
    green = np.hypot(x - 25.2, z - 358.)
    maps.paint(soft_edge(red - 15.4, .58), ALUMINUM, .24, .83, (.26, .13))
    maps.paint(soft_edge(red - 12.7, .45), (173, 15, 36), .14, .045, (.72, .07))
    glint = np.exp(-((x + 27.) / 5.)**2 - ((z - 362.5) / 4.5)**2)
    maps.paint(glint * .21, (222, 42, 57))
    maps.paint(soft_edge(green - 10.8, .45), (181, 185, 184), .27, .78, (.22, .12))
    ring = soft_edge(abs(green - 8.7) - 1.20, .50)
    maps.paint(ring, (48, 220, 87), .19, .02)
    window = capsule(x, z, 0., 276.2, 33.5, 3.75)
    maps.paint(soft_edge(window, .60), (27, 35, 47), .37, .08, (.06, .20))
    bars = np.zeros_like(maps.ao)
    for center in (-24.6, -8.2, 8.2, 24.6):
        dist = capsule(x, z, center, 276.4, 5.7, 2.25)
        bars = np.maximum(bars, soft_edge(dist, .62))
    maps.paint(bars, (24, 158, 232), .18, .02)
    maps.emission = (bars[..., None] * np.array([105., 224., 255.]) +
                     ring[..., None] * np.array([45., 255., 24.]))


def paint_corner(maps):
    x, z = chart_coords(maps.u, maps.v, CORNER_CHART)
    # Measured in the front projection of the two outer pocket rims.
    path = [(207., 117.5), (219., 116.), (232., 114.2), (244., 111.),
            (251., 102.), (253.4, 90.), (253.0, 77.), (251.7, 64.),
            (248.4, 52.), (240., 42.), (228., 40.), (216., 40.)]
    distance = np.full_like(maps.ao, np.inf)
    glow = np.zeros_like(maps.ao)
    for (ax, az), (bx, bz) in zip(path, path[1:]):
        dx, dz = bx-ax, bz-az
        t = np.clip(((x-ax)*dx + (z-az)*dz) / (dx*dx + dz*dz), 0., 1.)
        distance = np.minimum(distance, np.hypot(x-ax-t*dx, z-az-t*dz))
    for cx, cz in path[::2] + [path[-1]]:
        glow = np.maximum(glow, np.exp(-((x-cx)**2 + (z-cz)**2) / 5.8))
    maps.paint(soft_edge(distance - 4.7, .60), (103, 31, 105), .23, .12)
    active = soft_edge(distance - 3.7, .65)
    maps.paint(active, (210, 26, 191), .20, .05)
    maps.paint(active * glow, (246, 145, 236), .17, .01)
    maps.emission = active[..., None] * (
        np.array([114., 22., 126.]) + np.array([141., 233., 129.]) * glow[..., None])


def paint_chassis_side(maps):
    z = -200. + 375. * maps.v
    split = soft_edge(z + 27., 1.15)
    maps.paint(split, (29, 30, 32), .51, .01, (0., .20))
    maps.recess(abs(z + 27.) - .39, .81, (62, 64, 66), .32)


def paint_optics(maps, chart, optics):
    x, y = chart_coords(maps.u, maps.v, chart)
    for cx, cy, radius in optics:
        r = np.hypot(x-cx, y-cy)
        maps.paint(soft_edge(r - radius - 1.4, .40), (69, 74, 80), .32, .53)
        maps.paint(soft_edge(r - radius, .40), (11, 17, 25), .095, .23)
        maps.paint(np.exp(-((r-radius*.63)/.42)**2) * .48, (61, 75, 94))


def paint_arm_alignment(maps):
    x, y = chart_coords(maps.u, maps.v, (-76., 152., -76., 152.))
    cross = np.minimum(capsule(x, y, 0., 57., 3., .53), capsule(x, y, 0., 57., .53, 3.))
    maps.paint(soft_edge(cross, .38), (113, 116, 117), .35)
    maps.recess(abs(np.hypot(x, y) - 67.7) - .30, .54, (114, 118, 122), .25)


def paint_gripper(maps):
    x, z = chart_coords(maps.u, maps.v, BARREL_CHART)
    collar = np.maximum(soft_edge(z - 153.5, .85), soft_edge(225. - z, .85))
    maps.paint(collar, (28, 33, 41), .45, .19)
    seam = np.minimum(abs(z - 154.5) - 1.1, abs(z - 219.) - 1.15)
    maps.paint(soft_edge(seam, .6), ALUMINUM, .28, .84)
    image = Image.new("L", (maps.color.shape[0],) * 2)
    for center in (.243, .743):
        lettering(image, "DH-ROBOTICS", "arialbd.ttf",
                  (center-.086, .729, center+.086, .765))
    maps.paint(np.asarray(image, dtype=np.float32)/255, (231, 234, 236), .36, .02)


def paint_spine(maps):
    x, z = chart_coords(maps.u, maps.v, SPINE_CHART)
    dots = grid(x, z, 17., -13., (3.85, 3.9), (4, 4), (.95, .95))
    inside = np.hypot(x - 17., z + 13.) < 17.
    maps.recess(np.where(inside, dots, 5.), .55, (65, 68, 71), .55)
    for cx, zc in [(42., 26.), (297., -28.), (389., 38.)]:
        r = np.hypot(x-cx, z-zc)
        maps.paint(soft_edge(r - 2.0, .52), ALUMINUM, .25, .75)
        maps.paint(soft_edge(r - .75, .34), (63, 65, 68), .40, .35)


def paint_wheel(maps):
    x, z = chart_coords(maps.u, maps.v, WHEEL_CHART)
    r = np.hypot(x, z)
    maps.recess(abs(r - 63.) - .55, .58, (14, 15, 17), .32)
    for angle in np.linspace(0, 2*np.pi, 6, endpoint=False):
        bolt = np.hypot(x - 59.5*np.cos(angle), z - 59.5*np.sin(angle))
        maps.paint(soft_edge(bolt - 2.10, .48), (199, 205, 211), .32, .68)
        maps.paint(soft_edge(bolt - .63, .28), (61, 65, 69), .41, .40)


def paint_ultrasonic(maps):
    x, z = chart_coords(maps.u, maps.v, ULTRASONIC_CHART)
    for cx in (-12.2, 12.2):
        r = np.hypot(x - cx, z)
        maps.paint(soft_edge(r - 8.42, .28), (25, 27, 30), .47, .12)
        maps.paint(soft_edge(r - 6.67, .30), (189, 193, 195), .34, .30)
        maps.paint(np.exp(-((r - 5.95) / .32)**2) * .30, (221, 223, 224))


def paint_cap(maps):
    r = np.hypot(maps.u-.5, maps.v-.5)
    maps.paint(np.exp(-((r-.446)/.014)**2) * .70, (102, 110, 117), .31, .75)


DETAILS = {
    "head": paint_head,
    "rear_camera": paint_rear_camera,
    "torso": paint_torso,
    "controls": paint_controls,
    "corner_led": paint_corner,
    "chassis_side": paint_chassis_side,
    "forehead": lambda m: paint_optics(m, FOREHEAD_CHART, [(-15., 0., 4.8), (14., 0., 5.4)]),
    "chest_lens": lambda m: paint_optics(m, (-24., 48., -11., 22.), [(0., 0., 3.6)]),
    "cap": paint_cap,
    "alignment": paint_arm_alignment,
    "gripper": paint_gripper,
    "spine": paint_spine,
    "wheel": paint_wheel,
    "ultrasonic": paint_ultrasonic,
}


def author_material(stage, name, finish):
    material = UsdShade.Material.Define(stage, LOOKS.AppendChild("Mat_" + name))

    def shader(child, identifier):
        node = UsdShade.Shader.Define(stage, material.GetPath().AppendChild(child))
        node.CreateIdAttr(identifier)
        return node

    reader = shader("TexCoord", "UsdPrimvarReader_float2")
    reader.CreateInput("varname", TYPES.Token).Set("st")
    uv = reader.CreateOutput("result", TYPES.Float2)

    def texture(child, channel, color_space):
        node = shader(child, "UsdUVTexture")
        node.CreateInput("file", TYPES.Asset).Set(Sdf.AssetPath(f"./textures/{name}_{channel}.png"))
        node.CreateInput("sourceColorSpace", TYPES.Token).Set(color_space)
        node.CreateInput("st", TYPES.Float2).ConnectToSource(uv)
        wrap = "clamp" if finish.detail and finish.detail not in ("torso", "gripper") else "repeat"
        node.CreateInput("wrapS", TYPES.Token).Set(wrap)
        node.CreateInput("wrapT", TYPES.Token).Set("clamp" if finish.detail else "repeat")
        return node

    color = texture("BaseColor", "basecolor", "sRGB")
    orm = texture("SurfaceProperties", "orm", "raw")
    normal = texture("TangentNormal", "normal", "raw")
    normal.CreateInput("scale", TYPES.Float4).Set(Gf.Vec4f(2, 2, 2, 1))
    normal.CreateInput("bias", TYPES.Float4).Set(Gf.Vec4f(-1, -1, -1, 0))
    surface = shader("PreviewSurface", "UsdPreviewSurface")
    material.CreateSurfaceOutput().ConnectToSource(surface.CreateOutput("surface", TYPES.Token))
    surface.CreateInput("diffuseColor", TYPES.Color3f).ConnectToSource(color.CreateOutput("rgb", TYPES.Float3))
    surface.CreateInput("normal", TYPES.Normal3f).ConnectToSource(normal.CreateOutput("rgb", TYPES.Float3))
    for prop, channel in zip(("occlusion", "roughness", "metallic"), ("r", "g", "b")):
        surface.CreateInput(prop, TYPES.Float).ConnectToSource(orm.CreateOutput(channel, TYPES.Float))
    if finish.detail in TEXTURED_COAT:
        coat = texture("ClearcoatProperties", "coat", "raw")
        surface.CreateInput("clearcoat", TYPES.Float).ConnectToSource(coat.CreateOutput("r", TYPES.Float))
        surface.CreateInput("clearcoatRoughness", TYPES.Float).ConnectToSource(coat.CreateOutput("g", TYPES.Float))
    else:
        surface.CreateInput("clearcoat", TYPES.Float).Set(finish.coat[0])
        surface.CreateInput("clearcoatRoughness", TYPES.Float).Set(finish.coat[1])
    if any(finish.emission):
        emission = texture("Emission", "emissive", "sRGB")
        emission.CreateInput("scale", TYPES.Float4).Set(Gf.Vec4f(*finish.emission, 1.))
        surface.CreateInput("emissiveColor", TYPES.Color3f).ConnectToSource(emission.CreateOutput("rgb", TYPES.Float3))
    return material


def face_components(points, faces):
    """Find connected CAD islands after a 1 µm classification-only weld."""
    _, points_by_position = np.unique(np.rint(points * 1000).astype(np.int32), axis=0,
                                      return_inverse=True)
    corners = points_by_position[faces]
    graph = coo_matrix((np.ones(corners.size, dtype=bool),
                        (corners.ravel(), np.roll(corners, 1, axis=1).ravel())),
                       shape=(points_by_position.max() + 1,) * 2).tocsr()
    _, labels = connected_components(graph, directed=False)
    _, group, counts = np.unique(labels[corners[:, 0]], return_inverse=True,
                                 return_counts=True)
    return np.argsort(np.argsort(-counts, kind="stable"))[group]


def tile_uv(triangles, normals, tile=85.):
    """Project onto the least foreshortened plane, preserving tangent handedness."""
    axes = abs(normals).argmax(axis=1)
    uv = np.empty((*triangles.shape[:2], 2))
    for axis, (u, v) in enumerate(((1, 2), (2, 0), (0, 1))):
        mask = axes == axis
        uv[mask, :, 0] = triangles[mask, :, u] * np.where(normals[mask, axis] < 0, -1, 1)[:, None] / tile
        uv[mask, :, 1] = triangles[mask, :, v] / tile
    return uv


def planar(horizontal, vertical, chart):
    x, width, y, height = chart
    return np.stack(((horizontal - x) / width, (vertical - y) / height), axis=2)


def turns(horizontal, vertical):
    """Unwrap corners together, so interpolation never crosses a full turn."""
    angle = np.arctan2(vertical, horizontal) / (2 * np.pi)
    return angle + np.rint(angle[:, :1] - angle)


def radial(horizontal, vertical, diameter):
    return planar(horizontal, vertical, (-diameter/2, diameter, -diameter/2, diameter))


class Layout:
    def __init__(self, points, faces):
        self.tri = points[faces]
        self.x, self.y, self.z = self.tri.mean(axis=1).T
        normal = np.cross(self.tri[:, 1] - self.tri[:, 0], self.tri[:, 2] - self.tri[:, 0])
        normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-20)
        self.nx, self.ny, self.nz = normal.T
        self.comp = face_components(points, faces)
        self.counts = np.bincount(self.comp)
        self.uv = tile_uv(self.tri, normal)
        self.roles = np.full(len(faces), "NeckPolymer", dtype="U24")

    def use(self, role, mask, uv=None):
        self.roles[mask] = role
        if uv is not None:
            self.uv[mask] = uv

    def parts(self, *indices):
        return np.isin(self.comp, indices)


def head_layout(name, m):
    q, x, y, z = m.tri, m.x, m.y, m.z
    if name == "Head_link":
        front = np.all(q[:, :, 0] > visor_seam(q[:, :, 2]) + 3., axis=1)
        m.use("Visor", front)
        m.use("HeadShell", ~front, planar(q[~front, :, 0], q[~front, :, 2], HEAD_CHART))
        rear = (x < -54.) & (abs(y) < 20.) & (z > 9.) & (z < 101.)
        m.use("RearCameraTrim", rear, planar(-q[rear, :, 1], q[rear, :, 2], REAR_HEAD_CHART))
        for side in (-1, 1):
            ear = (side*y > 76.) & (np.hypot(x-22., z-48.) < 11.6)
            m.use("DarkTitanium", ear)
    elif name == "forehead_camera_Link":
        # The STL optical cover includes inward-facing facets. Select both
        # sides of the thin cover using X and its lateral extent.
        face = (abs(m.nx) > .32) & (x > -2.6) & (abs(z) < 11.6) & (abs(y) < 59.)
        m.use("ForeheadPlate", face, planar(q[face, :, 1], q[face, :, 2], FOREHEAD_CHART))
    elif "ear" in name:
        m.roles[:] = "DarkTitanium"
        m.use("OpticalGlass", (abs(y) < 4.) & (np.hypot(x, z) < 8.3))
    elif name == "hindbrain_camera_Link":
        m.roles[:] = "BrushedAluminum"
        m.use("OpticalGlass", (x < 4.) & (np.hypot(y, z-.7) < 8.3))
    elif "chin" in name:
        m.use("OpticalGlass", m.parts(4, 5, 6) | ((x > -3.2) & (np.hypot(y, z) < 6.7)))


def torso_layout(m):
    q, x, y, z = m.tri, m.x, m.y, m.z
    skin = m.parts(0)
    angular = turns(q[skin, :, 0] + 6., q[skin, :, 1])
    m.use("Torso", skin, np.stack((.25 + angular, q[skin, :, 2] / 600.), axis=2))
    m.use("JointGasket", m.parts(3, 4))
    m.use("BrushedAluminum", m.comp >= 6)
    # The control recess is in the shell. Paint both its lip and the visible
    # surfaces behind the apertures using the same rear-facing chart.
    external = skin & (x < -93.)
    behind_openings = m.parts(2) & (x < 18.) & (m.nx < -.15)
    controls = external | behind_openings
    controls &= (abs(y) < 86.) & (z > 259.) & (z < 403.)
    m.use("RearControls", controls, planar(-q[controls, :, 1], q[controls, :, 2], CONTROL_CHART))
    # The button bores expose the CAD interior, with substantial parallax
    # from the outer rim. Give each visible backing its own finish.
    backing = m.parts(2) & (x < -54.) & (abs(y) < 73.) & (z > 333.) & (z < 393.)
    m.use("EStopInsert", backing & (y >= 0.))
    m.use("PowerCenter", backing & (y < 0.))


def spine_layout(name, m):
    q, x, y, z = m.tri, m.x, m.y, m.z
    if name == "body_link_4":
        m.use("PearlShell", m.parts(0))
        m.use("BrushedAluminum", m.parts(2) & ((z > 246.) | (z < 176.)))
        # A slotted, chamfered cover projects rear of the -X joint plane.
        chrome = m.parts(0) & (x < -79.) & (abs(y) < 76.) & (z < 85.)
        m.use("Chrome", chrome)
        # Preserve the modeled perforations and darken the slot walls.
        radial_normal = m.ny*y + m.nz*(z-3.)
        slots = chrome & (x > -111.) & (radial_normal < -31.) & (z > 13.)
        m.use("AnodizedBlack", slots)
        m.use("BrushedAluminum", m.parts(0) & (x >= -79.) & (x < -70.) & (abs(y) < 75.) & (z < 81.))
    elif name == "body_link_3":
        m.use("BrushedAluminum", m.parts(1) & (y < -62.))
        m.use("AnodizedBlack", m.parts(0) & (x > 70.))
    elif name == "body_link_2":
        m.use("PearlShell", m.parts(2, 3))
        for side in (-1, 1):
            shell = m.parts(2, 3) & (side*m.ny > .29) & (side*y > 90.)
            m.use("SpineSide", shell, planar(q[shell, :, 0], q[shell, :, 2], SPINE_CHART))
        m.use("PearlShell", m.parts(0, 1) & (abs(y) > 77.) & (abs(m.ny) < .37))
    else:
        m.use("PearlShell", m.parts(0))
        m.use("AnodizedBlack", m.parts(1, 2, 3, 4))
        m.use("BrushedAluminum", m.parts(5, 6))


def arm_layout(name, m):
    q, x, y, z = m.tri, m.x, m.y, m.z
    m.roles[:] = "ArmPaint"
    link = name.rsplit("_", 1)[-1]
    if link == "base":
        m.use("JointGasket", (z < 4.) | ((z > 122.) & (abs(m.nz) > .42)))
        m.use("BrushedAluminum", m.comp > 0)
    elif link in ("link2", "link4"):
        reach = 93. if link == "link2" else 77.
        for side in (-1, 1):
            cap = (side*y > reach - 7.) & (side*m.ny > .35) & (np.hypot(x, z) < 73.)
            st = radial(-side*q[cap, :, 0], q[cap, :, 2], 152.)
            m.use("ArmAlignment", cap, st)
        m.use("BrushedAluminum", m.comp > 0)
    elif link == "link5":
        side = 1 if "08L" in name else -1
        rim = (side*y > 25.) & (side*y < 40.) & (z < -57.) & (side*m.ny > .65)
        m.use("BrushedAluminum", rim | (m.comp > 0))
    elif link == "link6":
        for side in (-1, 1):
            cap = (side*y > 40.3) & (side*m.ny > .42) & (np.hypot(x, z) < 22.8)
            m.use("WristCap", cap, radial(-side*q[cap, :, 0], q[cap, :, 2], 49.))
        m.use("BrushedAluminum", (x > 39.9) & (m.nx > .59) & (np.hypot(y, z) < 36.))
        m.use("BrushedAluminum", m.comp > 0)
    elif link == "link7":
        for side in (-1, 1):
            outer = (np.min(side*q[:, :, 0], axis=1) > 71.4) & (side*m.nx > .64)
            m.use("WristCap", outer, radial(side*q[outer, :, 1], q[outer, :, 2]+.25, 48.))
        m.use("BrushedAluminum", ((abs(x) > 49.) & (abs(x) < 56.) & (m.nx*x < -24.))
              | (q[:, :, 2].min(axis=1) > 103.5))
        m.use("JointGasket", (z > 99.) & (z < 103.5) & (abs(m.nz) < .34))


def tool_layout(name, mesh_name, m):
    q, x, y, z = m.tri, m.x, m.y, m.z
    m.roles[:] = "AnodizedBlack"
    if mesh_name.endswith("_slide"):
        m.roles[:] = "BrushedAluminum"
    elif "Claw" in name:
        head = (abs(abs(x) - 16.35) < 3.2) & (abs(y) < 39.) & (abs(abs(z) - 142.5) < 5.2)
        m.use("BrushedAluminum", head | ((m.comp > 1) & (m.counts[m.comp] < 100)))
    elif "gripper" in name:
        diameter = np.hypot(x, y)
        flange = (z < 115.6) & (diameter < 46.)
        m.use("BrushedAluminum", flange)
        barrel = m.parts(0) & (diameter < 46.) & (diameter > 30.) & (z >= 115.6) & (abs(m.nz) < .86)
        angle = turns(q[barrel, :, 0], q[barrel, :, 1])
        m.use("GripBarrel", barrel, planar(280.*angle, q[barrel, :, 2], BARREL_CHART))
        fasteners = (m.comp > 3) & (m.counts[m.comp] >= 500) & (m.counts[m.comp] <= 1150)
        m.use("BrushedAluminum", fasteners)
        guide = m.parts(0) & (z > 236.) & (abs(m.nz) > .70) & (abs(y) < 38.) & (abs(x) < 37.)
        m.use("DarkTitanium", guide)
    elif "arm_camera" in name:
        m.roles[:] = "CameraHousing"
        m.use("DarkTitanium", (x < -17.5) | ((x < -11.) & (m.nx < -.62)))
        m.use("OpticalGlass", (x > -.9) & (m.nx > .56) & (abs(y) < 19.) & (abs(z) < 16.))
    elif "chest_camera" in name:
        m.roles[:] = "Visor"
        plate = (x > -4.) & (m.nx > .30)
        m.use("ChestLens", plate, planar(q[plate, :, 1], q[plate, :, 2], (-24., 48., -11., 22.)))


def chassis_layout(name, m):
    q, x, y, z = m.tri, m.x, m.y, m.z
    if name == "base_link":
        m.roles[:] = "Bumper"
        m.use("PearlShell", m.parts(3, 4, 5, 6, 9, 18, 19, 20, 23, 24, 48, 49, 50, 70, 72, 73))
        skirt = m.parts(21, 22) | (m.parts(3, 4) & (z < -15.))
        a = turns(q[skirt, :, 0] + 95., q[skirt, :, 1])
        m.use("ChassisSide", skirt, np.stack((a, (q[skirt, :, 2]+200.)/375.), axis=2))
        m.use("Deck", m.parts(7, 25, 26, 27, 38, 39, 51, 71))
        m.use("BrushedAluminum", (m.comp >= 52) & (m.comp <= 69))
        # The main shell retains the molded trim around both openings. Chart
        # the outer lip and immediately recessed front-facing pocket together.
        pocket = m.parts(3, 25) & (x > 112.) & (abs(y) > 195.) & (z > 34.) & (z < 130.)
        m.use("CornerLED", pocket, planar(abs(q[pocket, :, 1]), q[pocket, :, 2], CORNER_CHART))
        for part in (10, 11, 12, 13, 14, 15, 16, 17):
            pod = m.parts(part)
            center = .5 * (q[pod].max(axis=(0, 1)) + q[pod].min(axis=(0, 1)))
            if part < 14:
                flat = q[pod, :, 0] - center[0]
            else:
                slope = -.38 if part in (14, 16) else .38
                flat = (q[pod, :, 1] - center[1] + slope*(q[pod, :, 0]-center[0])) / np.hypot(1., slope)
            m.use("Ultrasonic", pod, planar(flat, q[pod, :, 2]-center[2], ULTRASONIC_CHART))
    elif "_wheel_" in name:
        m.roles[:] = "AnodizedBlack"
        if name.endswith("link2"):
            m.roles[:] = "Tire"
            for side in (-1, 1):
                hub = (side*y > 18.7) & (np.hypot(x, z) < 64.)
                st = planar(-side*q[hub, :, 0], q[hub, :, 2], WHEEL_CHART)
                m.use("WheelHub", hub, st)
            tread = (np.hypot(x, z) > 66.) & (abs(m.ny) < .60)
            m.uv[tread] = np.stack((7.*turns(q[tread, :, 2], q[tread, :, 0]),
                                    (q[tread, :, 1]+25.)/50.), axis=2)
    elif name in ("LFU_Radar_Link", "LbU_Radar_Link"):
        m.use("LidarGlass", m.parts(0) & (z > -25.))
        m.use("AnodizedBlack", m.parts(0, 9) & (z <= -25.))
    elif name == "AGV_camera_Link":
        m.roles[:] = "AnodizedBlack"
        m.use("LidarGlass", m.parts(3) | ((x > -1.6) & (abs(m.nx) > .35)))
    else:
        m.roles[:] = "PearlShell"
        # Some links also contain a detached transducer shell far from the
        # pod origin. Its matching insert is projected in its own chart.
        along_y = name in ("LFF_Radar_link", "RFF_Radar_link", "Lbb_Radar_link", "Rbb_Radar_link")
        for part in range(len(m.counts)):
            mask = m.comp == part
            pts = q[mask]
            center = .5 * (pts.min(axis=(0, 1)) + pts.max(axis=(0, 1)))
            horizontal = 1 if along_y or part else 0
            st = planar(pts[:, :, horizontal]-center[horizontal], pts[:, :, 2]-center[2], ULTRASONIC_CHART)
            m.use("Ultrasonic", mask, st)


def author_mesh(stage, prim, body_name, materials):
    mesh = UsdGeom.Mesh(prim)
    if not np.all(np.asarray(mesh.GetFaceVertexCountsAttr().Get()) == 3):
        raise ValueError(f"{prim.GetPath()}: F1 charts require triangles")
    points = 1000. * np.asarray(mesh.GetPointsAttr().Get(), dtype=np.float64)
    faces = np.asarray(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
    layout = Layout(points, faces)
    name = body_name
    if name == "Head_link" or name.startswith("head_link") or any(
        kind in name for kind in ("forehead", "hindbrain", "chin_camera", "ear_camera")
    ):
        head_layout(name, layout)
    elif name == "body_link_5":
        torso_layout(layout)
    elif name.startswith("body_link_"):
        spine_layout(name, layout)
    elif name.startswith("AR10_"):
        arm_layout(name, layout)
    elif any(kind in name for kind in ("gripper", "Claw", "arm_camera", "chest_camera")):
        tool_layout(name, prim.GetName(), layout)
    elif name == "base_link" or "_wheel_" in name or "radar" in name.lower() or name == "AGV_camera_Link":
        chassis_layout(name, layout)
    else:
        raise ValueError(f"No finish layout for {prim.GetPath()}")

    if not np.isfinite(layout.uv).all():
        raise ValueError(f"{prim.GetPath()}: non-finite UVs")
    st = UsdGeom.PrimvarsAPI(prim).CreatePrimvar("st", TYPES.TexCoord2fArray, UsdGeom.Tokens.faceVarying)
    values, indices = np.unique(layout.uv.reshape(-1, 2).astype(np.float32), axis=0, return_inverse=True)
    st.Set(Vt.Vec2fArray.FromNumpy(values))
    st.SetIndices(Vt.IntArray.FromNumpy(indices.astype(np.int32)))

    binding = UsdShade.MaterialBindingAPI.Apply(prim)
    # Delete the old partitions, including the initial metal/gunmetal subsets.
    for subset in binding.GetMaterialBindSubsets():
        stage.RemovePrim(subset.GetPath())
    names, counts = np.unique(layout.roles, return_counts=True)
    binding.Bind(materials[str(names[np.argmax(counts)])])
    binding.SetMaterialBindSubsetsFamilyType(UsdGeom.Tokens.partition)
    for finish in names:
        indices = np.flatnonzero(layout.roles == finish).astype(np.int32)
        subset = binding.CreateMaterialBindSubset("Finish_" + finish, Vt.IntArray.FromNumpy(indices),
                                                 UsdGeom.Tokens.face)
        UsdShade.MaterialBindingAPI.Apply(subset.GetPrim()).Bind(materials[finish])


def build(source=ASSET, output=ASSET):
    """Build in a detached layer, then publish the USD after its PNGs."""
    source, output = Path(source).resolve(), Path(output).resolve()
    # Open a fresh layer because build_f1.py may have just exported this path
    # in a live Kit process that already cached an older version of the asset.
    original = Sdf.Layer.OpenAsAnonymous(str(source))
    if original is None:
        raise RuntimeError(f"Cannot read {source}")
    stage = Usd.Stage.Open(original)
    bodies = stage.GetPrimAtPath("/F1/Bodies")
    if not bodies or stage.GetCompositionErrors():
        raise RuntimeError(f"Unexpected F1 stage: {source}")
    # Recreate the generated scope so a rerun keeps the same shader/spec order.
    for name in FINISHES:
        stage.RemovePrim(LOOKS.AppendChild("Mat_" + name))
    materials = {name: author_material(stage, name, finish) for name, finish in FINISHES.items()}
    count = 0
    for body in bodies.GetChildren():
        for prim in Usd.PrimRange(body):
            if prim.IsA(UsdGeom.Mesh) and not prim.HasAPI(UsdPhysics.CollisionAPI):
                author_mesh(stage, prim, body.GetName(), materials)
                count += 1
    if count != 63:
        raise RuntimeError(f"Expected 63 F1 visual meshes, found {count}")

    output.parent.mkdir(parents=True, exist_ok=True)
    textures = output.parent / "textures"
    with tempfile.TemporaryDirectory(prefix="f1_materials_", dir=output.parent) as temp:
        staging = Path(temp)
        for name, finish in FINISHES.items():
            maps = Maps(finish)
            if finish.detail:
                DETAILS[finish.detail](maps)
            for channel, image in maps.images(finish).items():
                image.save(staging / f"{name}_{channel}.png", compress_level=4)
        candidate = staging / output.name
        if not original.Export(str(candidate), args={"format": "usdc"}):
            raise RuntimeError(f"Could not export {output}")
        textures.mkdir(exist_ok=True)
        for image in sorted(staging.glob("*.png")):
            os.replace(image, textures / image.name)
        os.replace(candidate, output)
    print(f"Built {count} F1 visual meshes and {len(materials)} PBR materials in {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ASSET)
    parser.add_argument("--output", type=Path, default=ASSET)
    args = parser.parse_args()
    build(args.source, args.output)


if __name__ == "__main__":
    main()
