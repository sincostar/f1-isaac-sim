"""Build a standalone, static manual-crank desk with Isaac Sim's OpenUSD."""

import argparse
from dataclasses import dataclass
import math
import os
from pathlib import Path
import sys


DEFAULT_OUTPUT = Path(__file__).resolve().parent / "table" / "table.usd"
COLLAR_TOP = 0.446
OUTER_TOP = 0.422
ROD_DROP = 0.125
COUPLER_RADIUS = 0.0075
COLLAR_CLEARANCE = 0.0015
INNER_LENGTH = 0.565
MIN_OVERLAP = 0.100
APRON_HEIGHT = 0.112
INNER_SIZE = (0.046, 0.054)
OUTER_SIZE = (0.056, 0.066)
TEXTURE_NAMES = ("walnut_albedo.png", "walnut_roughness.png", "walnut_normal.png")


@dataclass(frozen=True)
class Dimensions:
    length: float
    width: float
    thickness: float
    radius: float
    height: float

    @property
    def height_range(self):
        minimum = self.thickness + COLLAR_TOP + ROD_DROP + COUPLER_RADIUS + COLLAR_CLEARANCE
        maximum = self.thickness + OUTER_TOP + INNER_LENGTH - MIN_OVERLAP
        return round(minimum, 9), round(maximum, 9)

    def validate(self):
        values = (self.length, self.width, self.thickness, self.radius, self.height)
        if not all(map(math.isfinite, values)):
            raise ValueError("all dimensions must be finite")
        if self.length < 0.750 or self.width < 0.350:
            raise ValueError("the frame and crank require a tabletop at least 750 × 350 mm")
        if self.thickness <= 0 or not 0 < self.radius < min(self.length, self.width) / 2:
            raise ValueError("thickness must be positive and corner radius must be smaller than half the shorter side")
        minimum, maximum = self.height_range
        if not minimum <= self.height <= maximum:
            raise ValueError(f"height must be between {minimum * 1000:g} and {maximum * 1000:g} mm "
                             f"for a {self.thickness * 1000:g} mm tabletop; got {self.height * 1000:g} mm")


def load_usd():
    """Keep the Windows USD DLL directory active throughout the build."""
    if os.name == "nt" and "ISAAC_PATH" in os.environ:
        extensions = Path(os.environ["ISAAC_PATH"]) / "extscache"
        usd = max(extensions.glob("omni.usd.libs-*.cp312"), default=None)
        if usd is not None:
            sys.path.insert(0, str(usd))
            return os.add_dll_directory(str(usd / "bin"))
    return None


def write_textures(directory, force):
    paths = [directory / name for name in TEXTURE_NAMES]
    if not force and all(path.is_file() for path in paths):
        return

    import numpy as np
    from PIL import Image

    directory.mkdir(parents=True, exist_ok=True)
    size = (2048, 1024)
    random = np.random.default_rng(20261218)
    u = np.linspace(0, 1, size[0], dtype=np.float32)[None, :]
    v = np.linspace(0, 1, size[1], dtype=np.float32)[:, None]

    def noise(columns, rows):
        grid = random.standard_normal((rows, columns), dtype=np.float32)
        return np.asarray(Image.fromarray(grid).resize(size, Image.Resampling.BICUBIC))

    # Growth bands flow along the length of the board. The field bends around
    # a few small knots and widens irregularly through the cathedral figure.
    field = v + 0.016 * noise(4, 8) + 0.007 * noise(7, 18)
    field += 0.024 * np.sin(2 * np.pi * (1.2 * u + 1.7 * v))
    knots = np.zeros_like(field)
    for ku, kv, span, breadth in ((0.19, 0.29, 0.081, 0.045),
                                  (0.71, 0.61, 0.100, 0.051),
                                  (0.45, 0.86, 0.067, 0.033)):
        dx, dy = (u - ku) / span, (v - kv) / breadth
        envelope = np.exp(-0.75 * dx**2 - 0.59 * dy**2)
        field += 0.57 * breadth * np.tanh(3.0 * dy) * envelope
        knots += np.exp(-3.1 * dx**2 - 9.0 * dy**2)

    broad = 0.65 * noise(4, 16) + 0.34 * noise(8, 37)
    growth = np.sin(2 * np.pi * (33 * field + 0.22 * noise(8, 26)))
    fibers = 0.64 * noise(20, 200) + 0.26 * noise(61, 470) + 0.10 * noise(150, 840)
    latewood = np.maximum(0, np.cos(2 * np.pi * (105 * field + 0.28 * noise(12, 72))))**8
    fine_rings = np.sin(2 * np.pi * (176 * field + 0.31 * noise(19, 122)))
    pores = np.maximum(0, noise(350, 930) - 1.20)**1.4
    color_variation = (7.5 * broad + 5.6 * growth + 5.3 * fibers + 2.2 * fine_rings
                       - 6.4 * latewood - 23.0 * knots - 3.2 * pores)
    rgb = np.array([88, 65, 46], dtype=np.float32) + color_variation[..., None] * [1.14, 0.94, 0.70]
    rough = np.clip(0.43 + 0.017 * growth + 0.013 * fibers + 0.018 * latewood, 0.35, 0.48)
    relief = 0.043 * growth + 0.055 * fibers - 0.040 * latewood - 0.032 * pores
    dy, dx = np.gradient(relief)
    normals = np.stack((-dx, dy, np.ones_like(dx)), axis=-1)
    normals /= np.linalg.norm(normals, axis=-1, keepdims=True)

    maps = (np.clip(rgb, 0, 255), rough * 255, (normals * 0.5 + 0.5) * 255)
    for path, pixels in zip(paths, maps):
        Image.fromarray(np.rint(pixels).astype(np.uint8)).save(path, compress_level=4)


def rounded_loop(width, depth, radius, segments):
    """Return a CCW rounded rectangle and its horizontal outward normals."""
    for corner, (sx, sy) in enumerate(((1, 1), (-1, 1), (-1, -1), (1, -1))):
        cx, cy = sx * (width / 2 - radius), sy * (depth / 2 - radius)
        for index in range(segments + 1):
            angle = (corner + index / segments) * math.pi / 2
            nx, ny = math.cos(angle), math.sin(angle)
            yield cx + radius * nx, cy + radius * ny, nx, ny


def bevel_profile(width, depth, radius, bottom, top, bevel, steps):
    """Rounded edge profile entries: z, outer dimensions, and radial/up normals."""
    rings = []
    for z, start in ((bottom + bevel, -math.pi / 2), (top - bevel, 0.0)):
        for index in range(steps + 1):
            angle = start + index / steps * math.pi / 2
            nr, nz = math.cos(angle), math.sin(angle)
            inset = bevel * (1 - nr)
            rings.append((z + bevel * nz, width - 2 * inset, depth - 2 * inset, radius - inset, nr, nz))
    return rings


class TableBuilder:
    def __init__(self, dimensions):
        from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

        self.Gf, self.Sdf = Gf, Sdf
        self.geom, self.physics, self.shade = UsdGeom, UsdPhysics, UsdShade
        self.stage = Usd.Stage.CreateInMemory()
        self.dims = dimensions
        UsdGeom.SetStageUpAxis(self.stage, UsdGeom.Tokens.z)
        UsdGeom.SetStageMetersPerUnit(self.stage, 1.0)
        UsdPhysics.SetStageKilogramsPerUnit(self.stage, 1.0)

        top = self.xform("/Table")
        self.stage.SetDefaultPrim(top.GetPrim())
        self.lower, self.upper = "/Table/Geometry/LowerFrame", "/Table/Geometry/UpperFrame"
        self.xform("/Table/Geometry")
        self.xform(self.lower)
        # Form all upper parts relative to the tabletop underside.
        self.xform(self.upper, (0, 0, dimensions.height - dimensions.thickness))
        c = self.geom.Scope.Define(self.stage, "/Table/Colliders")
        self.geom.Imageable(c).CreatePurposeAttr(UsdGeom.Tokens.guide)
        self.geom.Imageable(c).CreateVisibilityAttr(UsdGeom.Tokens.invisible)
        self.geom.Scope.Define(self.stage, "/Table/Looks")
        self.geom.Scope.Define(self.stage, "/Table/PhysicsMaterials")
        top.GetPrim().SetCustomData({
            "dimensionsM": Gf.Vec3d(dimensions.length, dimensions.width, dimensions.height),
            "tabletopLengthM": dimensions.length,
            "tabletopWidthM": dimensions.width,
            "tabletopThicknessM": dimensions.thickness,
            "cornerRadiusM": dimensions.radius,
            "tabletopHeightM": dimensions.height,
            "heightRangeM": Gf.Vec2d(*dimensions.height_range),
            "innerTubeOverlapM": round(OUTER_TOP - (dimensions.height - dimensions.thickness - INNER_LENGTH), 9),
            "generator": "build_table.py",
        })
        self.wood = self.material("DarkWalnutWood", (0.105, 0.056, 0.030), 0.0, 0.43, textured=True)
        self.steel = self.material("PowderCoatedBlackSteel", (0.021, 0.022, 0.024), 0.22, 0.30)
        self.plastic = self.material("MatteBlackPlastic", (0.015, 0.016, 0.018), 0.0, 0.43)
        self.chrome = self.material("PolishedChrome", (0.57, 0.59, 0.62), 0.94, 0.22)
        self.wood_contact = self.physics_material("WoodSurface", 0.45, 0.35, 0.05)
        self.metal_contact = self.physics_material("Steel", 0.35, 0.27, 0.04)
        self.rubber_contact = self.physics_material("Rubber", 0.82, 0.65, 0.03)

    def xform(self, path, position=None):
        prim = self.geom.Xform.Define(self.stage, path)
        if position is not None:
            prim.AddTranslateOp().Set(self.Gf.Vec3d(*position))
        return prim

    def material(self, name, color, metallic, roughness, textured=False):
        path = "/Table/Looks/" + name
        mat = self.shade.Material.Define(self.stage, path)
        shader = self.shade.Shader.Define(self.stage, path + "/PreviewSurface")
        shader.CreateIdAttr("UsdPreviewSurface")
        types = self.Sdf.ValueTypeNames
        shader.CreateInput("diffuseColor", types.Color3f).Set(self.Gf.Vec3f(*color))
        shader.CreateInput("metallic", types.Float).Set(metallic)
        shader.CreateInput("roughness", types.Float).Set(roughness)
        mat.CreateSurfaceOutput().ConnectToSource(shader.CreateOutput("surface", types.Token))
        if textured:
            reader = self.shade.Shader.Define(self.stage, path + "/ReadST")
            reader.CreateIdAttr("UsdPrimvarReader_float2")
            reader.CreateInput("varname", types.String).Set("st")
            uv = reader.CreateOutput("result", types.Float2)
            connections = (
                ("Albedo", "sRGB", "rgb", types.Float3, "diffuseColor", types.Color3f),
                ("Roughness", "raw", "r", types.Float, "roughness", types.Float),
                ("Normal", "raw", "rgb", types.Float3, "normal", types.Normal3f),
            )
            for name, connection in zip(TEXTURE_NAMES, connections):
                node, color_space, channel, output_type, channel_name, input_type = connection
                texture = self.shade.Shader.Define(self.stage, path + "/" + node)
                texture.CreateIdAttr("UsdUVTexture")
                texture.CreateInput("file", types.Asset).Set(self.Sdf.AssetPath("./textures/" + name))
                texture.CreateInput("sourceColorSpace", types.Token).Set(color_space)
                texture.CreateInput("wrapS", types.Token).Set("clamp")
                texture.CreateInput("wrapT", types.Token).Set("clamp")
                texture.CreateInput("st", types.Float2).ConnectToSource(uv)
                if node == "Normal":
                    texture.CreateInput("scale", types.Float4).Set(self.Gf.Vec4f(2, 2, 2, 1))
                    texture.CreateInput("bias", types.Float4).Set(self.Gf.Vec4f(-1, -1, -1, 0))
                shader.CreateInput(channel_name, input_type).ConnectToSource(texture.CreateOutput(channel, output_type))
        return mat

    def physics_material(self, name, static, dynamic, restitution):
        prim = self.shade.Material.Define(self.stage, "/Table/PhysicsMaterials/" + name)
        material = self.physics.MaterialAPI.Apply(prim.GetPrim())
        material.CreateStaticFrictionAttr(static)
        material.CreateDynamicFrictionAttr(dynamic)
        material.CreateRestitutionAttr(restitution)
        return prim

    def mesh(self, path, points, faces, normals, material, contact, uv=None, approximation="convexHull"):
        mesh = self.geom.Mesh.Define(self.stage, path)
        vertices = [self.Gf.Vec3f(*point) for point in points]
        mesh.CreatePointsAttr(vertices)
        mesh.CreateExtentAttr(self.geom.PointBased.ComputeExtent(vertices))
        mesh.CreateFaceVertexCountsAttr([len(face) for face in faces])
        mesh.CreateFaceVertexIndicesAttr([index for face in faces for index in face])
        mesh.CreateSubdivisionSchemeAttr(self.geom.Tokens.none)
        if normals is not None:
            mesh.CreateNormalsAttr([self.Gf.Vec3f(*n) for n in normals])
            mesh.SetNormalsInterpolation(self.geom.Tokens.faceVarying)
        if uv is not None:
            st = self.geom.PrimvarsAPI(mesh).CreatePrimvar(
                "st", self.Sdf.ValueTypeNames.TexCoord2fArray, self.geom.Tokens.faceVarying
            )
            st.Set([self.Gf.Vec2f(*pair) for pair in uv])
        prim = mesh.GetPrim()
        if material is not None or contact is not None:
            binding = self.shade.MaterialBindingAPI.Apply(prim)
        if material is not None:
            binding.Bind(material)
        if contact is not None:
            self.physics.CollisionAPI.Apply(prim)
            self.physics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr(approximation)
            binding.Bind(contact, materialPurpose="physics")
        return mesh

    def rounded(self, path, center, profile, segments, material, contact=None, wood_uv=None,
                closed_profile=False, approximation="convexHull"):
        points, normals = [], []
        for z, width, depth, radius, radial, up in profile:
            loop = list(rounded_loop(width, depth, radius, segments))
            points.extend((x + center[0], y + center[1], z) for x, y, _, _ in loop)
            magnitude = math.hypot(radial, up)
            normals.extend((radial * nx / magnitude, radial * ny / magnitude, up / magnitude)
                           for _, _, nx, ny in loop)
        count = len(loop)
        rings = len(profile)
        faces, face_normals, uv = [], [], []

        if wood_uv is not None:
            # Use continuous perimeter UVs on the tabletop's edge band. The
            # broad faces use independent planar X/Y or X/Z projections.
            loop = points[count:2 * count]
            distances = [0.0]
            for i, point in enumerate(loop):
                distances.append(distances[-1] + math.dist(point, loop[(i + 1) % count]))
            perimeter = [distance / distances[-1] for distance in distances]

        def append(face, normal, band_u=None):
            faces.append(face)
            face_normals.extend(normal if normal is not None else [normals[i] for i in face])
            if wood_uv == "top" and band_u is not None:
                z0, z1 = profile[0][0], profile[-1][0]
                uv.extend((u, 0.267 + (points[i][2] - z0) / (z1 - z0) * 0.030)
                          for i, u in zip(face, band_u))
            elif wood_uv == "top":
                uv.extend((points[i][0] / self.dims.length + 0.5,
                           points[i][1] / self.dims.width + 0.5) for i in face)
            elif wood_uv == "apron":
                uv.extend((points[i][0] / self.dims.length + 0.5,
                           0.62 + (points[i][2] + APRON_HEIGHT) / 0.60
                           + (points[i][1] - center[1]) * 0.24) for i in face)

        for ring in range(rings if closed_profile else rings - 1):
            inner = (ring + 1) % rings
            for j in range(count):
                nxt = (j + 1) % count
                band_u = (perimeter[j], perimeter[j + 1], perimeter[j + 1], perimeter[j]) if wood_uv else None
                append((ring * count + j, ring * count + nxt, inner * count + nxt, inner * count + j),
                       None, band_u)
        if not closed_profile:
            append(tuple(reversed(range(count))), [(0, 0, -1)] * count)
            append(tuple(range((rings - 1) * count, rings * count)), [(0, 0, 1)] * count)
        return self.mesh(path, points, faces, face_normals if material else None,
                         material, contact, uv if wood_uv else None, approximation)

    def solid(self, path, center, size, z0, z1, radius, bevel, material, contact=None, wood_uv=None):
        rings = bevel_profile(*size, radius, z0, z1, bevel, 2)
        return self.rounded(path, center, rings, 6, material, contact, wood_uv)

    def tube(self, path, center, size, z0, z1, radius, wall, bevel, material):
        profile = bevel_profile(*size, radius, z0, z1, bevel, 2)
        inside = (size[0] - 2 * wall, size[1] - 2 * wall, radius - wall)
        profile.extend(((z1, *inside, 0, 1), (z1 - bevel, *inside, -1, 0),
                        (z0 + bevel, *inside, -1, 0), (z0, *inside, 0, -1)))
        return self.rounded(path, center, profile, 6, material,
                            self.metal_contact, closed_profile=True)

    def turned(self, path, center, profile, material, contact=None, segments=32, phase=0):
        """A lathed part with its axis along X, with a radius at each X station."""
        points, faces = [], []
        for x, radius in profile:
            for i in range(segments):
                angle = phase + 2 * math.pi * i / segments
                points.append((x, center[0] + radius * math.cos(angle), center[1] + radius * math.sin(angle)))
        for ring in range(len(profile) - 1):
            for i in range(segments):
                nxt = (i + 1) % segments
                faces.append((ring * segments + i, ring * segments + nxt,
                              (ring + 1) * segments + nxt, (ring + 1) * segments + i))
        faces.extend((tuple(reversed(range(segments))),
                      tuple(range(len(points) - segments, len(points)))))
        normals = []
        for ring, (x, radius) in enumerate(profile[:-1]):
            next_x, next_radius = profile[ring + 1]
            delta_x, delta_r = next_x - x, next_radius - radius
            if segments > 8:
                before_x, before_r = profile[max(ring - 1, 0)]
                after_x, after_r = profile[min(ring + 2, len(profile) - 1)]
                start = (next_x - before_x, next_radius - before_r)
                end = (after_x - x, after_r - radius)
            else:
                start = end = (delta_x, delta_r)
            for i in range(segments):
                for offset, (axial, radial) in ((0, start), (1, start), (1, end), (0, end)):
                    angle = phase + 2 * math.pi * (i + (offset if segments > 8 else 0.5)) / segments
                    magnitude = math.hypot(axial, radial)
                    normals.append((-radial / magnitude, axial * math.cos(angle) / magnitude,
                                    axial * math.sin(angle) / magnitude))
        normals.extend([(-1, 0, 0)] * segments + [(1, 0, 0)] * segments)
        return self.mesh(path, points, faces, normals, material, contact)

    def tabletop(self):
        d = self.dims
        bevel = min(0.0012, d.radius * 0.35, d.thickness * 0.24)
        size = (d.length, d.width, d.radius)
        visible = bevel_profile(*size, 0, d.thickness, bevel, 3)
        # X/Y extents and flat support plane match the rendered top. The
        # four-ring convex proxy stays under the PhysX hull point limit.
        collider = bevel_profile(*size, 0, d.thickness, bevel, 1)
        self.rounded(self.upper + "/Tabletop", (0, 0), visible, 24, self.wood, wood_uv="top")
        proxy = self.rounded("/Table/Colliders/Tabletop", (0, 0), collider, 14, None, self.wood_contact)
        proxy.AddTranslateOp().Set(self.Gf.Vec3d(0, 0, d.height - d.thickness))

    def lower_leg(self, name, x, y):
        base = self.lower + "/" + name
        end = self.dims.width / 2 - 0.030
        seam = end - 0.048
        # A blind socket in the welded foot receives the bottom of the inner
        # tube at the hard stop. Its bottom is above the floor glides.
        profile = bevel_profile(0.058, 2 * (seam + 0.002), 0.009, 0.006, 0.042, 0.003, 3)
        profile.extend((
            (0.042, 0.050, 0.058, 0.0038, 0, 1),
            (0.041, 0.049, 0.057, 0.0033, -1, 0),
            (0.011, 0.049, 0.057, 0.0033, -1, 0),
        ))
        self.rounded(base + "Foot", (x, 0), profile, 8, self.steel, self.metal_contact)
        pads = base + "FootPads"
        self.xform(pads)
        for end_name, sign in (("Front", -1), ("Back", 1)):
            cap_y = sign * (end - 0.025)
            self.solid(base + "FootCap" + end_name, (x, cap_y), (0.061, 0.050),
                       0.0045, 0.0433, 0.014, 0.007, self.plastic, self.rubber_contact)
            self.solid(pads + "/" + end_name, (x, cap_y), (0.046, 0.035),
                       0.0, 0.007, 0.010, 0.002, self.plastic, self.rubber_contact)
        self.tube(base + "OuterColumn", (x, y), OUTER_SIZE, 0.041, OUTER_TOP,
                  0.006, 0.002, 0.0007, self.steel)
        sleeve = [
            (0.420, 0.059, 0.069, 0.006, 0.5, -0.866),
            (0.423, 0.061, 0.071, 0.007, 1, 0),
            (0.426, 0.061, 0.071, 0.007, 1, 0),
            (0.428, 0.064, 0.074, 0.008, 1, 0),
            (0.441, 0.064, 0.074, 0.008, 1, 0),
            (0.445, 0.060, 0.070, 0.006, 0.7, 0.714),
            (COLLAR_TOP, 0.057, 0.067, 0.005, 0, 1),
            (COLLAR_TOP, 0.048, 0.056, 0.0045, 0, 1),
            (0.445, 0.047, 0.055, 0.004, -1, 0),
            (0.423, 0.047, 0.055, 0.004, -1, 0),
            (0.423, 0.0565, 0.0665, 0.006, -0.2, -0.980),
            (0.420, 0.0565, 0.0665, 0.006, -1, 0),
        ]
        self.rounded(base + "Collar", (x, y), sleeve, 8, self.plastic,
                     self.metal_contact, closed_profile=True)

    def upper_leg(self, name, x, y, sign):
        base = self.upper + "/" + name
        self.tube(base + "InnerColumn", (x, y), INNER_SIZE, -INNER_LENGTH, 0,
                  0.0048, 0.002, 0.0006, self.steel)
        length = self.dims.width - 0.130
        bracket = base + "Bracket"
        self.xform(bracket)
        self.solid(bracket + "/MountingPlate", (x, 0), (0.046, length), -0.003, 0,
                   0.010, 0.0007, self.steel)
        # A thin box can be cooked on GPU even where PhysX rejects an oblong
        # convex mesh. Shorten it to keep its corners within the rounded plate.
        plate = self.geom.Cube.Define(self.stage, bracket + "/MountingPlateCollider")
        plate.CreateSizeAttr(1.0)
        plate.CreatePurposeAttr(self.geom.Tokens.guide)
        plate.CreateVisibilityAttr(self.geom.Tokens.invisible)
        plate.AddTranslateOp().Set(self.Gf.Vec3d(x, 0, -0.0015))
        plate.AddScaleOp().Set(self.Gf.Vec3d(0.044, length - 0.018, 0.003))
        self.physics.CollisionAPI.Apply(plate.GetPrim())
        self.shade.MaterialBindingAPI.Apply(plate.GetPrim()).Bind(self.metal_contact, materialPurpose="physics")
        for flange, offset in (("OuterFlange", sign * 0.018), ("InnerFlange", -sign * 0.018)):
            channel = [
                (-0.022, 0.004, length - 0.034, 0.001, 0.7, -0.714),
                (-0.019, 0.005, length - 0.028, 0.0015, 1, 0),
                (-0.004, 0.005, length - 0.003, 0.0015, 1, 0),
                (-0.002, 0.004, length - 0.003, 0.001, 0.5, 0.866),
            ]
            self.rounded(bracket + "/" + flange, (x + offset, 0), channel, 4,
                         self.steel, self.metal_contact)
        for index, z in enumerate((-0.076, -0.110), 1):
            surface = x + sign * INNER_SIZE[0] / 2
            radii = ((-0.0004, 0.0045), (0.0006, 0.0045), (0.0015, 0.0039), (0.0017, 0.0031))
            profile = sorted((surface + sign * p, r) for p, r in radii)
            self.turned(base + f"ColumnScrew{index}", (y - 0.013, z), profile, self.chrome)
            # A dark hex socket inset in the silver head.
            recess = sorted((surface + sign * p, r) for p, r in ((0.00169, 0.00145), (0.00172, 0.00145)))
            self.turned(base + f"ScrewSocket{index}", (y - 0.013, z), recess, self.steel, segments=6)

    def drive(self, x, y):
        z = -ROD_DROP
        hub = x + INNER_SIZE[0] / 2
        half_span = x - INNER_SIZE[0] / 2
        self.turned(self.upper + "/SyncRod", (y, z), ((-half_span, 0.0055), (half_span, 0.0055)),
                    self.chrome, self.metal_contact, segments=6, phase=math.pi / 6)
        for name, sign in (("Left", -1), ("Right", 1)):
            collar = sorted((sign * (half_span + off), radius) for off, radius in
                            ((-0.011, 0.0065), (-0.009, COUPLER_RADIUS), (0.0004, COUPLER_RADIUS)))
            self.turned(self.upper + "/" + name + "SyncCoupler", (y, z), collar,
                        self.plastic, self.metal_contact)

        crank = self.upper + "/CrankAssembly"
        arm_x, grip_z = hub + 0.032, z - 0.072
        self.xform(crank)
        self.turned(crank + "/DriveSpindle", (y, z), ((hub - 0.001, 0.0048), (hub + 0.015, 0.0048)),
                    self.chrome, self.metal_contact, segments=6)
        self.turned(crank + "/Hub", (y, z), ((hub + 0.011, 0.008), (hub + 0.013, 0.009),
                    (arm_x + 0.004, 0.009), (arm_x + 0.006, 0.008)), self.steel, self.metal_contact, segments=12)
        contour = [
            (grip_z - 0.0095, 0.011, 0.014, 0.004, 0.55, -0.835),
            (grip_z - 0.006, 0.014, 0.017, 0.005, 1, 0),
            (grip_z + 0.014, 0.0105, 0.013, 0.004, 1, 0),
            (z - 0.015, 0.0105, 0.013, 0.004, 1, 0),
            (z - 0.005, 0.014, 0.017, 0.005, 1, 0),
            (z + 0.007, 0.014, 0.017, 0.005, 1, 0),
            (z + 0.012, 0.011, 0.014, 0.004, 0.55, 0.835),
        ]
        self.rounded(crank + "/CrankArm", (arm_x, y), contour, 8, self.steel, self.metal_contact)
        self.turned(crank + "/GripPivot", (y, grip_z), ((arm_x - 0.008, 0.007), (arm_x - 0.006, 0.009),
                    (arm_x + 0.010, 0.009), (arm_x + 0.014, 0.006)), self.steel, self.metal_contact)
        grip = ((0.000, 0.0085), (0.002, 0.010), (0.005, 0.0104), (0.012, 0.0093), (0.023, 0.009),
                (0.037, 0.0096), (0.051, 0.0113), (0.056, 0.0123), (0.059, 0.0124), (0.062, 0.0112))
        self.turned(crank + "/RotatingGrip", (y, grip_z),
                    [(arm_x + 0.009 + offset, radius) for offset, radius in grip], self.plastic, self.metal_contact)

    def build(self):
        x = self.dims.length / 2 - 0.165
        y = 0.0
        self.tabletop()
        for name, sign in (("Left", -1), ("Right", 1)):
            self.lower_leg(name, sign * x, y)
            self.upper_leg(name, sign * x, y, sign)
        panel_width = 2 * x - INNER_SIZE[0]
        self.solid(self.upper + "/ModestyPanel", (0, y + 0.0125), (panel_width, 0.015),
                   -APRON_HEIGHT, 0, 0.0017, 0.0007, self.wood, self.wood_contact, "apron")
        self.drive(x, y)
        return self.stage


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    height = parser.add_mutually_exclusive_group()
    height.add_argument("--height-mm", type=float, help="tabletop height in mm (default: 605)")
    height.add_argument("--height-m", type=float, help="tabletop height in meters")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="destination .usd, next to textures/")
    parser.add_argument("--length-mm", type=float, default=1200)
    parser.add_argument("--width-mm", type=float, default=600)
    parser.add_argument("--thickness-mm", type=float, default=15)
    parser.add_argument("--corner-radius-mm", type=float, default=50)
    parser.add_argument("--force-textures", action="store_true", help="regenerate the three deterministic PNG maps")
    args = parser.parse_args()
    tabletop_height = args.height_m
    if tabletop_height is None:
        tabletop_height = (605 if args.height_mm is None else args.height_mm) / 1000
    dims = Dimensions(args.length_mm / 1000, args.width_mm / 1000,
                      args.thickness_mm / 1000, args.corner_radius_mm / 1000, tabletop_height)
    try:
        dims.validate()
    except ValueError as exc:
        parser.error(str(exc))
    output = args.output.resolve()
    if output.suffix.lower() not in (".usd", ".usdc"):
        parser.error("--output must end in .usd or .usdc for binary OpenUSD")

    dll_directory = load_usd()
    try:
        stage = TableBuilder(dims).build()
        write_textures(output.parent / "textures", args.force_textures)
        if not stage.GetRootLayer().Export(str(output), args={"format": "usdc"}):
            raise RuntimeError(f"could not export {output}")
    finally:
        if dll_directory is not None:
            dll_directory.close()
    print(f"Built {output} at {dims.height * 1000:g} mm")


if __name__ == "__main__":
    main()
