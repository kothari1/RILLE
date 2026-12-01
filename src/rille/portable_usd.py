"""Export checked portable terrain to a static collision stage for OpenUSD and Isaac."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

from .portable_scene import TerrainBundle, load_bundle

TERRAIN_PRIM = "/World/Terrain"
PHYSICS_PRIM = "/World/Physics"


def _mesh_arrays(bundle):
    east, north = np.meshgrid(bundle.east_m, bundle.north_m)
    points = np.stack((east, north, bundle.up_m), axis=-1).reshape(-1, 3)
    rows, cols = east.shape
    a = (np.arange(rows - 1)[:, None] * cols + np.arange(cols - 1)).ravel()
    triangles = np.stack((a, a + 1, a + cols, a + 1, a + cols + 1, a + cols), axis=1)
    return points, triangles.reshape(-1, 3).astype(np.int32)


def export(bundle: Path | TerrainBundle, output: Path) -> dict:
    """Author one stitched static terrain mesh and verify the saved USD by reopening it."""
    from pxr import Gf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade, Vt

    if not isinstance(bundle, TerrainBundle):
        bundle = load_bundle(bundle)
    output = Path(output)
    if output.suffix.lower() != ".usda" or output.exists():
        raise ValueError("Use a new .usda path for the portable OpenUSD stage")
    points, triangles = _mesh_arrays(bundle)
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    world = UsdGeom.Xform.Define(stage, "/World").GetPrim()
    stage.SetDefaultPrim(world)
    gravity = UsdPhysics.Scene.Define(stage, PHYSICS_PRIM)
    gravity.CreateGravityDirectionAttr(Gf.Vec3f(0, 0, -1))
    gravity.CreateGravityMagnitudeAttr(1.62)

    mesh = UsdGeom.Mesh.Define(stage, TERRAIN_PRIM)
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    mesh.CreateOrientationAttr(UsdGeom.Tokens.rightHanded)
    mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(points.astype(np.float32)))
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(triangles), 3, np.int32)))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(triangles.ravel()))
    mesh.CreateDisplayColorAttr(Vt.Vec3fArray([Gf.Vec3f(0.22, 0.21, 0.20)]))
    terrain = mesh.GetPrim()
    UsdPhysics.CollisionAPI.Apply(terrain).CreateCollisionEnabledAttr(True)
    UsdPhysics.MeshCollisionAPI.Apply(terrain).CreateApproximationAttr(UsdPhysics.Tokens.none)
    soil = UsdShade.Material.Define(stage, "/World/RigidTerrainContact")
    contact = UsdPhysics.MaterialAPI.Apply(soil.GetPrim())
    contact.CreateStaticFrictionAttr(0.85)
    contact.CreateDynamicFrictionAttr(0.85)
    contact.CreateRestitutionAttr(0.0)
    UsdShade.MaterialBindingAPI.Apply(terrain).Bind(soil, materialPurpose="physics")
    terrain.SetCustomDataByKey("bundleManifestSha256", bundle.manifest_sha256)
    terrain.SetCustomDataByKey("sourceProvenance", bundle.manifest["source"]["provenance"])
    terrain.SetCustomDataByKey("sourceLicense", bundle.manifest["source"]["license_spdx"])
    terrain.SetCustomDataByKey(
        "sourceTiles", Vt.StringArray([r["id"] for r in bundle.manifest["tiles"]])
    )
    terrain.SetCustomDataByKey(
        "sourceMeshSha256",
        Vt.StringArray(
            [
                bundle.manifest["assets"][r["visual_mesh"]]["sha256"]
                for r in bundle.manifest["tiles"]
            ]
        ),
    )

    light = UsdLux.DistantLight.Define(stage, "/World/DemoSun")
    lighting = bundle.manifest["visual_illustration"]
    if lighting["solar_azimuth_deg_from_north"] != 90.0:
        raise ValueError("The authored east-Sun demo requires an eastward solar azimuth")
    light.CreateAngleAttr(2 * max(lighting["solar_ray_elevation_offsets_deg"]))
    light.CreateIntensityAttr(1500.0)
    UsdGeom.Xformable(light).AddRotateYOp().Set(90 - lighting["solar_center_elevation_deg"])

    e, n = bundle.east_m.mean(), bundle.north_m.mean()
    camera = UsdGeom.Camera.Define(stage, "/World/InspectionCamera")
    camera.CreateFocalLengthAttr(24.0)
    view = Gf.Matrix4d(1).SetLookAt(
        Gf.Vec3d(e + 2.6, n - 4.7, 3.5), Gf.Vec3d(e, n, 0), Gf.Vec3d(0, 0, 1)
    )
    camera.AddTransformOp().Set(view.GetInverse())

    output.parent.mkdir(parents=True, exist_ok=True)
    if not stage.GetRootLayer().Export(str(output.resolve())):
        raise RuntimeError("Could not write the portable OpenUSD stage")
    reopened = Usd.Stage.Open(str(output.resolve()))
    if reopened is None:
        raise RuntimeError("Could not reopen the portable OpenUSD stage")
    mesh = UsdGeom.Mesh.Get(reopened, TERRAIN_PRIM)
    terrain = mesh.GetPrim()
    source_faces = np.asarray(mesh.GetFaceVertexIndicesAttr().Get())
    source_counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get())
    reopened_points = np.asarray(mesh.GetPointsAttr().Get())
    error = float(np.max(np.abs(reopened_points - points)))
    if not all(
        (
            error <= 1e-6,
            np.array_equal(reopened_points, points.astype(np.float32)),
            np.array_equal(source_faces, triangles.ravel()),
            len(source_counts) == len(triangles) and np.all(source_counts == 3),
            terrain.GetCustomDataByKey("bundleManifestSha256") == bundle.manifest_sha256,
            UsdPhysics.CollisionAPI(terrain).GetCollisionEnabledAttr().Get(),
            UsdPhysics.MeshCollisionAPI(terrain).GetApproximationAttr().Get()
            == UsdPhysics.Tokens.none,
            UsdGeom.GetStageMetersPerUnit(reopened) == 1.0,
            UsdGeom.GetStageUpAxis(reopened) == UsdGeom.Tokens.z,
        )
    ):
        raise RuntimeError("Portable OpenUSD terrain lost source geometry or collision metadata")
    return {
        "schema": "lodestar.portable-openusd-receipt/1.0",
        "bundle_sha256": bundle.manifest_sha256,
        "stage_sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
        "openusd_version": ".".join(map(str, Usd.GetVersion())),
        "mesh_path": TERRAIN_PRIM,
        "points": len(points),
        "triangles": len(triangles),
        "max_coordinate_roundoff_m": error,
        "passed": True,
        "scope": "Standalone OpenUSD serialization, exact triangle index readback and static collision schema on the authored scene. Isaac native stepping is a separate check.",
    }
