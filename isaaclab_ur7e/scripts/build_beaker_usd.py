"""Build a 500 ml glass beaker (low form) as USD, with spout, rolled rim and ml scale.

    python scripts/build_beaker_usd.py --headless

Outer size, wall and weight of a real one (3B Scientific 1025691, DIN 12331 / ISO 3819):
86.5 mm diameter, 120.5 mm high, 2 mm wall, 160 g. The spout, the rim and the corner radius are
my estimate. Only the look, it has no collision.
The origin is in the middle of the beaker.
"""
import argparse
import math
import os
import sys

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
AppLauncher.add_app_launcher_args(parser)
app = AppLauncher(parser.parse_args()).app

from PIL import Image, ImageDraw, ImageFont  # noqa: E402
from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade  # noqa: E402

R, H, WALL, FLOOR, CORNER = 0.04325, 0.1205, 0.002, 0.003, 0.008  # m
SEGMENTS = 128
SCALE_Z, PX = 0.010, 10000  # lower edge of the printed scale (m), pixels per metre
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "ur7e_tasks", "assets")
USD = os.path.abspath(os.path.join(OUT, "beaker_500ml.usd"))


def arc(cx, cz, r, start, end, n=8):
    return [(cx + r * math.cos(math.radians(start + (end - start) * i / n)),
             cz + r * math.sin(math.radians(start + (end - start) * i / n))) for i in range(n + 1)]


def profile():
    """(radius, height) from the middle of the bottom, up the outside, over the rim, down the inside."""
    rim = 0.0016
    ri = R - rim - WALL  # inner radius, the rim sticks out a little and reaches the full diameter
    out = [(0.0, 0.0)] + arc(ri + WALL - CORNER, CORNER, CORNER, -90, 0)
    out += [(ri + WALL, H * k / 10) for k in range(2, 10)] + [(ri + WALL, H - 0.006)]
    out += arc(R - 0.0018, H - 0.0018, 0.0018, -50, 170, 12)
    out += [(ri, H - 0.006)] + [(ri, H * k / 10) for k in range(9, 1, -1)]
    out += arc(ri - CORNER + WALL, FLOOR + CORNER - WALL, CORNER - WALL, 0, -90) + [(0.0, FLOOR)]
    return out


def spout(x, y, z, angle):
    """Pulls the rim outwards and a bit down around angle 0."""
    top = max(0.0, (z - (H - 0.018)) / 0.018) ** 2
    push = top * math.exp(-((angle / math.radians(13)) ** 2))
    return x + 0.009 * push, y * (1 - 0.15 * push), z - 0.002 * push


def glass_mesh(stage, path):
    prof = profile()
    points, counts, index = [], [], []
    for r, z in prof:
        for s in range(SEGMENTS):
            a = 2 * math.pi * s / SEGMENTS
            signed = a if a <= math.pi else a - 2 * math.pi
            x, y, zz = spout(r * math.cos(a), r * math.sin(a), z, signed) if r > 0 else (0.0, 0.0, z)
            points.append(Gf.Vec3f(x, y, zz - H / 2))
    for k in range(len(prof) - 1):
        for s in range(SEGMENTS):
            t = (s + 1) % SEGMENTS
            a, b, c, d = k * SEGMENTS + s, k * SEGMENTS + t, (k + 1) * SEGMENTS + t, (k + 1) * SEGMENTS + s
            # the first and last ring are single points, so these are triangles
            face = [a, c, d] if prof[k][0] == 0 else [a, b, d] if prof[k + 1][0] == 0 else [a, b, c, d]
            counts.append(len(face))
            index += face
    # smooth normals, otherwise the glass shows a stripe for every segment
    normals, i = [Gf.Vec3f(0.0)] * len(points), 0
    for n in counts:
        face, i = index[i:i + n], i + n
        normal = Gf.Cross(points[face[1]] - points[face[0]], points[face[-1]] - points[face[0]])
        for v in face:
            normals[v] = normals[v] + normal
    for k, up in ((0, -1.0), (len(prof) - 1, 1.0)):  # the two middle points exist once per segment
        normals[k * SEGMENTS:(k + 1) * SEGMENTS] = [Gf.Vec3f(0.0, 0.0, up)] * SEGMENTS
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr(points)
    mesh.CreateFaceVertexCountsAttr(counts)
    mesh.CreateFaceVertexIndicesAttr(index)
    mesh.CreateNormalsAttr([v / v.GetLength() for v in normals])
    mesh.SetNormalsInterpolation("vertex")
    mesh.CreateSubdivisionSchemeAttr("none")
    return mesh


def scale_image(width, height):
    """Ml scale as a black and white image. width and height in metres."""
    img = Image.new("L", (int(width * PX), int(height * PX)), 0)
    draw = ImageDraw.Draw(img)
    big, small = ImageFont.truetype("arialbd.ttf", 65), ImageFont.truetype("arial.ttf", 50)
    area = math.pi * (R - 0.0036) ** 2
    for ml in range(50, 501, 50):
        z = FLOOR + ml * 1e-6 / area  # real filling height
        y = img.height - int((z - SCALE_Z) * PX)
        long = ml % 100 == 0
        draw.rectangle([30, y - 4, 30 + (210 if long else 120), y + 4], fill=255)
        if long:
            draw.text((260, y), str(ml), font=small, fill=255, anchor="lm")
    draw.text((img.width - 30, 165), "500 ml", font=big, fill=255, anchor="rm")
    draw.text((img.width - 30, 235), "Boro 3.3", font=small, fill=255, anchor="rm")
    return img


def scale_mesh(stage, path, width, height):
    """Every run of white pixels becomes a small quad on the glass. A transparent texture was hardly visible."""
    img = scale_image(width, height)
    pixels = img.load()
    r = R - 0.0016 + 0.0003  # just outside the glass
    points, counts = [], []

    def corner(px, py):
        a = math.radians(90) + (px / img.width - 0.5) * width / r  # a quarter turn away from the spout
        return Gf.Vec3f(r * math.cos(a), r * math.sin(a), SCALE_Z + (img.height - py) / PX - H / 2)

    for y in range(img.height):
        x = 0
        while x < img.width:
            start = x
            while x < img.width and pixels[x, y] > 127 and x - start < 20:  # short, so they follow the curve
                x += 1
            if x > start:
                points += [corner(start, y + 1), corner(x, y + 1), corner(x, y), corner(start, y)]
                counts.append(4)
            else:
                x += 1
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr(points)
    mesh.CreateFaceVertexCountsAttr(counts)
    mesh.CreateFaceVertexIndicesAttr(list(range(len(points))))
    mesh.CreateSubdivisionSchemeAttr("none")
    mesh.CreateDoubleSidedAttr(True)
    return mesh


def glass_material(stage, path):
    mat = UsdShade.Material.Define(stage, path)
    shader = UsdShade.Shader.Define(stage, path + "/Shader")
    shader.CreateImplementationSourceAttr(UsdShade.Tokens.sourceAsset)
    shader.SetSourceAsset(Sdf.AssetPath("OmniGlass.mdl"), "mdl")
    shader.SetSourceAssetSubIdentifier("OmniGlass", "mdl")
    shader.CreateInput("glass_color", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.97, 0.99, 1.0))
    shader.CreateInput("glass_ior", Sdf.ValueTypeNames.Float).Set(1.473)  # borosilicate 3.3
    shader.CreateInput("frosting_roughness", Sdf.ValueTypeNames.Float).Set(0.0)
    shader.CreateInput("thin_walled", Sdf.ValueTypeNames.Bool).Set(False)
    mat.CreateSurfaceOutput("mdl").ConnectToSource(shader.CreateOutput("out", Sdf.ValueTypeNames.Token))
    return mat


def print_material(stage, path):
    mat = UsdShade.Material.Define(stage, path)
    shader = UsdShade.Shader.Define(stage, path + "/Shader")
    shader.CreateIdAttr("UsdPreviewSurface")
    # blue, a white scale can't be seen on the white table
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.02, 0.10, 0.35))
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.6)
    mat.CreateSurfaceOutput().ConnectToSource(shader.CreateOutput("surface", Sdf.ValueTypeNames.Token))
    return mat


os.makedirs(OUT, exist_ok=True)
if os.path.exists(USD):
    os.remove(USD)
stage = Usd.Stage.CreateNew(USD)
UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
UsdGeom.SetStageMetersPerUnit(stage, 1.0)
stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, "/Beaker").GetPrim())
width, height = 0.062, 0.095
for mesh, mat in (
    (glass_mesh(stage, "/Beaker/glass"), glass_material(stage, "/Beaker/Looks/Glass")),
    (scale_mesh(stage, "/Beaker/scale", width, height), print_material(stage, "/Beaker/Looks/Print")),
):
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mat)
stage.GetRootLayer().Save()

size = UsdGeom.BBoxCache(0, ["default"]).ComputeWorldBound(stage.GetPrimAtPath("/Beaker/glass")).ComputeAlignedRange().GetSize()
inner = math.pi * (R - 0.0036) ** 2 * (H - FLOOR) * 1e6
print(f"saved {USD}, size {size[0] * 1000:.1f} x {size[1] * 1000:.1f} x {size[2] * 1000:.1f} mm, {inner:.0f} ml up to the rim")
sys.stdout.flush()
os._exit(0)
