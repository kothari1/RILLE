"""MuJoCo CPU adapter for the authored portable terrain bundle."""

from __future__ import annotations

import math
import re
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from .portable_scene import TerrainBundle, load_bundle

PINNED_VERSION = "3.3.7"
TIMESTEP_S = 0.0025
GRAVITY_M_S2 = 1.62
CONTROLLER_DEFAULT = {
    "heading_gain_s_inv": 2.0,
    "cross_track_lookahead_m": 0.65,
    "max_turn_fraction": 0.4,
}


def _parameters(bundle, rover_id):
    if bundle.rovers.get("schema") != "lodestar.portable-rovers/1.0":
        raise ValueError("Unsupported portable rover profile schema")
    choices = bundle.rovers["profiles"]
    if rover_id not in choices:
        raise ValueError(f"Unknown rover {rover_id}. Available profiles: {', '.join(choices)}")
    p = choices[rover_id]
    dimensions = (
        p["body_mass_kg"],
        p["wheel_mass_kg"],
        p["wheel_radius_m"],
        p["wheel_width_m"],
        p["track_half_m"],
        p["chassis_center_up_m"],
        p["drive_torque_nm"],
        p["drive_target_m_s"],
        *p["chassis_half_size_m"],
    )
    axles = p["axles_body_x_m"]
    if (
        not all(math.isfinite(v) and v > 0 for v in dimensions)
        or len(p["chassis_half_size_m"]) != 3
        or len(axles) not in (2, 3)
        or not all(map(math.isfinite, axles))
        or any(a - b <= 2 * p["wheel_radius_m"] for a, b in zip(axles[1:], axles))
        or p["track_half_m"] <= p["chassis_half_size_m"][1] + p["wheel_width_m"] / 2
    ):
        raise ValueError("The rover profile contains invalid or intersecting dimensions")
    return p


def _profile_options(profile):
    overrides = profile.get("controller", {})
    if not isinstance(overrides, dict) or not overrides.keys() <= CONTROLLER_DEFAULT.keys():
        raise ValueError("Unknown portable pose/skid controller parameter")
    control = CONTROLLER_DEFAULT | overrides
    limits = {"heading_gain_s_inv": 10.0, "cross_track_lookahead_m": 5.0, "max_turn_fraction": 0.75}
    if any(
        type(value) not in (int, float) or not 0 < value <= limits[key]
        for key, value in control.items()
    ):
        raise ValueError("Portable pose/skid controller gains must be positive and bounded")

    mounts = profile.get("sensor_mounts", [])
    if not isinstance(mounts, list) or len(mounts) > 2:
        raise ValueError("A rover profile supports at most two sensor mounts")
    names = set()
    for mount in mounts:
        common = {"name", "kind", "translation_body_m", "quaternion_body_from_mount_wxyz"}
        if not isinstance(mount, dict) or mount.get("kind") not in ("camera", "imu"):
            raise ValueError("Choose camera or imu for each portable sensor mount")
        camera = mount["kind"] == "camera"
        required = common | ({"vertical_fov_deg"} if camera else set())
        if set(mount) != required:
            raise ValueError("Portable sensor mount fields disagree with the selected sensor kind")
        name = mount["name"]
        if (
            not isinstance(name, str)
            or not re.fullmatch(r"[a-z][a-z0-9_]{0,31}", name)
            or name in names
        ):
            raise ValueError("Portable sensor mount names must be unique identifiers")
        names.add(name)
        translation = np.asarray(mount["translation_body_m"], dtype=float)
        orientation = np.asarray(mount["quaternion_body_from_mount_wxyz"], dtype=float)
        if (
            translation.shape != (3,)
            or not np.isfinite(translation).all()
            or orientation.shape != (4,)
            or not np.isclose(np.linalg.norm(orientation), 1, atol=1e-6, rtol=0)
        ):
            raise ValueError(
                "Portable sensor mount needs a finite body position and unit WXYZ quaternion"
            )
        if camera and (
            type(mount["vertical_fov_deg"]) not in (int, float)
            or not 0 < mount["vertical_fov_deg"] < 180
        ):
            raise ValueError("Portable camera needs a vertical field of view in (0, 180) degrees")
    return control, mounts


def _author_mounts(doc, body, mounts):
    if not mounts:
        return
    sensors = ET.SubElement(doc, "sensor")
    for mount in mounts:
        name = mount["name"]
        pose = {
            "pos": " ".join(map(str, mount["translation_body_m"])),
            "quat": " ".join(map(str, mount["quaternion_body_from_mount_wxyz"])),
        }
        if mount["kind"] == "camera":
            ET.SubElement(body, "camera", name=name, fovy=str(mount["vertical_fov_deg"]), **pose)
        else:
            ET.SubElement(body, "site", name=name, size="0.003", **pose)
            ET.SubElement(sensors, "accelerometer", name=f"{name}_accel", site=name)
            ET.SubElement(sensors, "gyro", name=f"{name}_gyro", site=name)


def _mount_readback(mj, model, data, mounts):
    mj.mj_forward(model, data)
    body = data.body("rover")
    world_from_body = body.xmat.reshape(3, 3)
    result = []
    for mount in mounts:
        camera = mount["kind"] == "camera"
        name = mount["name"]
        measured = data.cam(name) if camera else data.site(name)
        world_from_mount = measured.xmat.reshape(3, 3)
        translation_body = world_from_body.T @ (measured.xpos - body.xpos)
        rotation_body = world_from_body.T @ world_from_mount
        expected_rotation = np.empty(9)
        quaternion = np.asarray(mount["quaternion_body_from_mount_wxyz"], dtype=float)
        mj.mju_quat2Mat(expected_rotation, quaternion / np.linalg.norm(quaternion))
        shift_error_m = float(np.linalg.norm(translation_body - mount["translation_body_m"]))
        rotation_error = float(np.max(abs(rotation_body - expected_rotation.reshape(3, 3))))
        attached_body = model.cam_bodyid[measured.id] if camera else model.site_bodyid[measured.id]
        bound = attached_body == body.id
        signals = {}
        if camera:
            fov = float(model.cam_fovy[measured.id])
            signals["vertical_fov_deg"] = fov
            bound = bound and math.isclose(fov, mount["vertical_fov_deg"], abs_tol=1e-10)
        else:
            for suffix, units in (("accel", "accelerometer_m_s2"), ("gyro", "gyro_rad_s")):
                value = data.sensor(f"{name}_{suffix}").data
                signals[units] = value.tolist()
                bound = bound and value.shape == (3,) and np.isfinite(value).all()
        result.append(
            {
                "name": name,
                "kind": mount["kind"],
                "sample_time_s": float(data.time),
                "position_world_enu_m": measured.xpos.tolist(),
                "rotation_world_from_mount": world_from_mount.tolist(),
                "position_body_m": translation_body.tolist(),
                "rotation_body_from_mount": rotation_body.tolist(),
                "position_error_m": shift_error_m,
                "rotation_matrix_max_abs_error": rotation_error,
                "passed": bool(bound and shift_error_m <= 1e-9 and rotation_error <= 1e-9),
                **signals,
            }
        )
    return result


def _xml(bundle, p, mounts=(), soil=None):
    doc = ET.Element("mujoco", model="lodestar-portable-rover")
    ET.SubElement(doc, "compiler", angle="radian")
    ET.SubElement(doc, "option", timestep=str(TIMESTEP_S), gravity=f"0 0 {-GRAVITY_M_S2}")
    assets = ET.SubElement(doc, "asset")
    world = ET.SubElement(doc, "worldbody")
    body = ET.SubElement(world, "body", name="rover")
    ET.SubElement(body, "freejoint", name="chassis_state")
    geoms = ET.SubElement(doc, "default")
    ET.SubElement(geoms, "geom", friction="0.85 0.01 0.0002")
    chassis = ET.SubElement(
        body,
        "geom",
        name="chassis",
        type="box",
        group="1",
        mass=str(p["body_mass_kg"]),
        size=" ".join(map(str, p["chassis_half_size_m"])),
        pos=f"0 0 {p['chassis_center_up_m']}",
    )
    chassis.set("rgba", "0.55 0.58 0.60 1")
    _author_mounts(doc, body, mounts)
    drive = ET.SubElement(doc, "actuator")
    for n, x in enumerate(p["axles_body_x_m"]):
        for side, y in (("left", p["track_half_m"]), ("right", -p["track_half_m"])):
            name = f"wheel_{n}_{side}"
            wheel = ET.SubElement(body, "body", name=name, pos=f"{x} {y} 0")
            ET.SubElement(wheel, "joint", name=name, type="hinge", axis="0 1 0", damping="0.02")
            ET.SubElement(
                wheel,
                "geom",
                name=name,
                type="cylinder",
                group="1",
                quat="0.7071067811865476 0.7071067811865476 0 0",
                mass=str(p["wheel_mass_kg"]),
                size=f"{p['wheel_radius_m']} {p['wheel_width_m'] / 2}",
            )
            if soil is not None:
                # MuJoCo keeps only the normal force; rille.soil supplies the tangential force.
                wheel[-1].set("condim", "1")
                wheel[-1].set("priority", "1")
            limit = p["drive_torque_nm"]
            ET.SubElement(
                drive,
                "velocity",
                name=name,
                joint=name,
                kv=str(limit * 2),
                forcerange=f"{-limit} {limit}",
            )
    east, north, h = bundle.east_m, bundle.north_m, bundle.up_m
    minimum, relief = float(h.min()), max(float(np.ptp(h)), 1e-9)
    radius_e = (east[-1] - east[0]) / 2
    radius_n = (north[-1] - north[0]) / 2
    # A 90-degree rotation matches the OBJ's cell diagonal and preserves the source posts.
    local_grid = h[:, ::-1].T
    ET.SubElement(
        assets,
        "hfield",
        name="shared_surface",
        nrow=str(local_grid.shape[0]),
        ncol=str(local_grid.shape[1]),
        size=f"{radius_n} {radius_e} {relief} 0.5",
    )
    ET.SubElement(
        world,
        "geom",
        name="terrain",
        type="hfield",
        hfield="shared_surface",
        quat="0.7071067811865476 0 0 0.7071067811865476",
        pos=f"{east[0] + radius_e} {north[0] + radius_n} {minimum}",
    )
    return ET.tostring(doc, encoding="unicode"), ((local_grid - minimum) / relief).ravel()


def _surface_check(mj, model, data, bundle, terrain):
    start_z = float(bundle.up_m.max() + 1)
    tid = np.array([-1], dtype=np.int32)
    terrain_only = np.array([1, 0, 0, 0, 0, 0], dtype=np.uint8)

    def depth_error(e, n):
        distance = mj.mj_ray(
            model,
            data,
            np.array([e, n, start_z]),
            np.array([0.0, 0.0, -1.0]),
            terrain_only,
            True,
            -1,
            tid,
        )
        if distance < 0 or tid[0] != terrain:
            raise RuntimeError("Portable terrain is missing a source footprint ray")
        return abs(start_z - distance - bundle.height(e, n))

    posts_e = bundle.east_m[4:-4:6]
    posts_n = bundle.north_m[4:-4:4]
    post_errors = [depth_error(e, n) for e in posts_e for n in posts_n]
    mid_errors = [depth_error(e + 0.023, n + 0.017) for e in posts_e for n in posts_n]
    post_errors.extend(depth_error(bundle.seam_east_m, n) for n in posts_n)
    return {
        "post_rays": len(post_errors),
        "interior_rays": len(mid_errors),
        "post_max_abs_error_m": max(post_errors),
        "interior_p95_abs_error_m": float(np.percentile(mid_errors, 95)),
        "interior_max_abs_error_m": max(mid_errors),
    }


def run(
    bundle: Path | TerrainBundle, rover_id: str, *, soil=None, soil_load_sharing: str = "none"
) -> dict:
    """Run one CPU settle, seam traversal and stop.

    Wheel contacts are rigid MuJoCo friction by default. Pass a
    :class:`rille.soil.SoilSpec` to use the opt-in wheel-soil slip model instead;
    ``soil_load_sharing`` is passed to :class:`rille.soil.SoilModel`.
    """
    import mujoco as mj

    if mj.__version__ != PINNED_VERSION:
        raise ValueError(f"Use the exact MuJoCo {PINNED_VERSION} CPU environment lock")
    if not isinstance(bundle, TerrainBundle):
        bundle = load_bundle(bundle)
    p = _parameters(bundle, rover_id)
    control, mounts = _profile_options(p)
    xml, elevations = _xml(bundle, p, mounts, soil)
    started = time.perf_counter()
    model = mj.MjModel.from_xml_string(xml)
    model.hfield_data[:] = elevations
    data = mj.MjData(model)
    if soil is not None:
        from .soil import SoilModel

        soil_model = SoilModel(
            model,
            soil,
            radius=p["wheel_radius_m"],
            width=p["wheel_width_m"],
            load_sharing=soil_load_sharing,
        )
        slip_log = []
    terrain = model.geom("terrain").id
    chassis = model.geom("chassis").id
    wheel_ids = {
        model.geom(i).id for i in range(model.ngeom) if model.geom(i).name.startswith("wheel_")
    }
    wheels = {i: 0 for i in wheel_ids}
    wheel_contact_steps = 0
    chassis_contact_steps = 0
    peak_cross_track = 0.0
    route = bundle.manifest["route"]
    start_e, north = route["start_en_m"]
    end_e = route["end_east_m"]
    permitted_cross_track = route["max_cross_track_m"]
    data.qpos[:3] = (start_e, north, bundle.height(start_e, north) + p["wheel_radius_m"] + 0.09)
    mj.mj_forward(model, data)
    ray_check = _surface_check(mj, model, data, bundle, terrain)
    observed_enu = []

    def advance(seconds, target_rad_s, track_path=False):
        nonlocal wheel_contact_steps, chassis_contact_steps, peak_cross_track
        data.ctrl[:] = target_rad_s
        for step in range(int(seconds / TIMESTEP_S)):
            if track_path:
                # Local simulated pose drives this contact smoke test. No estimator is evaluated.
                w, x, y, z = data.qpos[3:7]
                yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
                target_yaw = math.atan2(north - data.qpos[1], control["cross_track_lookahead_m"])
                yaw_error = math.remainder(target_yaw - yaw, 2 * math.pi)
                delta = (
                    control["heading_gain_s_inv"]
                    * yaw_error
                    * p["track_half_m"]
                    / p["wheel_radius_m"]
                )
                cap = control["max_turn_fraction"] * target_rad_s
                delta = min(max(delta, -cap), cap)
                data.ctrl[::2] = target_rad_s - delta
                data.ctrl[1::2] = target_rad_s + delta
            if soil is None:
                mj.mj_step(model, data)
            else:
                soil_model.step(model, data)
                if track_path and soil_model.last is not None:
                    slip_log.append(soil_model.last["slip"])
            ids = set()
            for contact in data.contact[: data.ncon]:
                if contact.dist <= 0 and terrain in (contact.geom1, contact.geom2):
                    ids.add(contact.geom2 if contact.geom1 == terrain else contact.geom1)
            chassis_contact_steps += chassis in ids
            wheel_contact_steps += bool(wheel_ids.intersection(ids))
            for wheel in wheel_ids.intersection(ids):
                wheels[wheel] += 1
            if track_path:
                cross_track = abs(float(data.qpos[1]) - north)
                peak_cross_track = max(peak_cross_track, cross_track)
                if step % 40 == 0:
                    observed_enu.append([float(data.time), *data.qpos[:3].tolist()])
                if data.qpos[0] >= end_e or cross_track > permitted_cross_track:
                    return

    advance(1.5, 0)
    departure_e = float(data.qpos[0])
    before = _mount_readback(mj, model, data, mounts) if mounts else []
    advance(24.0, p["drive_target_m_s"] / p["wheel_radius_m"], track_path=True)
    arrival_e = float(data.qpos[0])
    advance(1.5, 0)
    peak_cross_track = max(peak_cross_track, abs(float(data.qpos[1]) - north))
    stop_speed = float(np.linalg.norm(data.qvel[:3]))
    contact_rows = {model.geom(i).name: wheels[i] for i in sorted(wheel_ids)}
    after = _mount_readback(mj, model, data, mounts) if mounts else []
    checks = {
        "source_post_alignment": ray_check["post_max_abs_error_m"] <= 1e-5,
        "source_interior_alignment": ray_check["interior_max_abs_error_m"] <= 1e-5,
        "seam_crossed": departure_e < bundle.seam_east_m < arrival_e,
        "arrived_in_corridor": arrival_e >= end_e and peak_cross_track <= permitted_cross_track,
        "chassis_clear": chassis_contact_steps == 0,
        "all_wheels_contacted": all(steps > 0 for steps in contact_rows.values()),
        "braked": stop_speed <= 0.025,
    }
    if mounts:
        checks["bound_sensor_mounts"] = all(row["passed"] for row in before + after)
    profile_asset = bundle.manifest["rover_profiles"]
    receipt = {
        "schema": "lodestar.portable-mujoco-receipt/1.0",
        "engine": "MuJoCo",
        "engine_version": mj.__version__,
        "device": "CPU",
        "bundle_sha256": bundle.manifest_sha256,
        "rover_id": rover_id,
        "rover_wheels": len(wheels),
        "rover_profile_asset_sha256": bundle.manifest["assets"][profile_asset]["sha256"],
        "controller": {"mode": "bounded_pose_skid", **control},
        "sensor_mount_readback": {"settled": before, "stopped": after},
        "gravity_m_s2": GRAVITY_M_S2,
        "timestep_s": TIMESTEP_S,
        "simulated_s": float(data.time),
        "wall_s": time.perf_counter() - started,
        "checks": checks,
        "passed": all(checks.values()),
        "drive_start_east_m": departure_e,
        "drive_end_east_m": arrival_e,
        "max_cross_track_m": peak_cross_track,
        "stop_speed_m_s": stop_speed,
        "wheel_contact_steps": wheel_contact_steps,
        "chassis_contact_steps": chassis_contact_steps,
        "per_wheel_contact_steps": contact_rows,
        "collision_alignment": ray_check,
        "trajectory_t_enu": observed_enu,
        "scope": "Authored synthetic terrain and CPU rigid contact. MuJoCo fuses the shared posts into one height field. The rigid-contact development profile uses simulated pose for control.",
    }
    if soil is not None:
        slips = np.asarray(slip_log) if slip_log else np.zeros((1, len(wheels)))
        receipt["soil"] = {
            "model": "rille.soil v1 (Janosi-Hanamoto traction, Bekker sinkage)",
            "spec": soil.as_dict(),
            **({"load_sharing": soil_load_sharing} if soil_load_sharing != "none" else {}),
            "drive_mean_slip": float(slips.mean()),
            "drive_p95_abs_slip": float(np.percentile(np.abs(slips), 95)),
        }
        receipt["scope"] = (
            "Authored synthetic terrain with the opt-in rille.soil wheel-soil model: MuJoCo "
            "supplies wheel normal forces and rille.soil the traction, lateral and compaction "
            "forces. New physics; route metrics are not comparable to the rigid reference."
        )
    return receipt
