#!/usr/bin/env python3
"""Rebuild the pinned AgileX PiPER dual-arm URDF and Isaac Sim USD asset.

Run with the project Python. --source-only does not start Isaac Sim.
The downloaded upstream files retain their MIT license and provenance.
"""
import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import shutil
import urllib.request
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
REVISION = "ac41fcbcdda598f01b51cf6175ed9a24d0dacadc"
UPSTREAM = "https://raw.githubusercontent.com/agilexrobotics/piper_ros/" + REVISION
MODEL = "piper_description_v100_camera.urdf"


def prepare_source(source=None):
    destination = ROOT / "source/Galaxea_Lab_External/assets/Robots/PiPER"
    vendor = destination / "vendor"
    vendor.mkdir(parents=True, exist_ok=True)

    def fetch(relative, output):
        output.parent.mkdir(parents=True, exist_ok=True)
        if source is not None:
            shutil.copyfile(source / relative, output)
        else:
            with urllib.request.urlopen(f"{UPSTREAM}/{relative}", timeout=60) as response:
                output.write_bytes(response.read())

    fetch("LICENSE", vendor / "LICENSE")
    upstream_path = "src/piper_description/urdf/" + MODEL
    fetch(upstream_path, vendor / MODEL)
    original = ET.parse(vendor / MODEL).getroot()
    mesh_paths = sorted({m.get("filename").replace("package://piper_description/", "")
                         for m in original.findall(".//mesh")})
    for path in mesh_paths:
        fetch("src/piper_description/" + path, destination / path)

    combined = ET.Element("robot", name="piper")
    root_link = ET.SubElement(combined, "link", name="workcell_base")
    inertial = ET.SubElement(root_link, "inertial")
    ET.SubElement(inertial, "mass", value="1")
    ET.SubElement(inertial, "inertia", ixx="0.01", iyy="0.01", izz="0.01",
                  ixy="0", ixz="0", iyz="0")
    for side, x in (("left", 0.41), ("right", -0.41)):
        links = {link.get("name"): (f"{side}_arm_link{link.get('name')[4:]}"
                 if link.get("name", "").startswith("link") and int(link.get("name")[4:]) <= 6
                 else f"{side}_gripper_finger_link{int(link.get('name')[4:]) - 6}"
                 if link.get("name") in ("link7", "link8") else f"{side}_{link.get('name')}")
                 for link in original.findall("link")}
        joints = {f"joint{i}": (f"{side}_arm_joint{i}" if i <= 6
                  else f"{side}_gripper_finger_joint{i - 6}") for i in range(1, 9)}
        joints["hand_camera_joint"] = f"{side}_hand_camera_joint"
        mount = ET.SubElement(combined, "joint", name=f"{side}_base_mount", type="fixed")
        ET.SubElement(mount, "parent", link="workcell_base")
        ET.SubElement(mount, "child", link=links["arm_base"])
        ET.SubElement(mount, "origin", xyz=f"{x} 0 0", rpy="0 0 -1.5707963267948966")
        for source_link in original.findall("link"):
            link = deepcopy(source_link)
            link.set("name", links[link.get("name")])
            for mesh in link.findall(".//mesh"):
                mesh.set("filename", mesh.get("filename").replace("package://piper_description/", "../"))
            combined.append(link)
        for source_joint in original.findall("joint"):
            joint = deepcopy(source_joint)
            old_name = joint.get("name")
            joint.set("name", joints[old_name])
            for tag in ("parent", "child"):
                joint.find(tag).set("link", links[joint.find(tag).get("link")])
            if old_name == "joint8":
                ET.SubElement(joint, "mimic", joint=joints["joint7"], multiplier="-1", offset="0")
            combined.append(joint)
    # Main camera is on the separate stand, behind the base line toward the operator.
    ET.SubElement(combined, "link", name="camera_head_mount")
    camera_joint = ET.SubElement(combined, "joint", name="camera_head_mount_joint", type="fixed")
    ET.SubElement(camera_joint, "parent", link="workcell_base")
    ET.SubElement(camera_joint, "child", link="camera_head_mount")
    ET.SubElement(camera_joint, "origin", xyz="0 0.31 0.46", rpy="0 0 0")
    path = destination / "urdf/piper_dual.urdf"
    path.parent.mkdir(parents=True, exist_ok=True)
    ET.indent(combined, space="  ")
    ET.ElementTree(combined).write(path, encoding="utf-8", xml_declaration=True)
    provenance = {"repository": "https://github.com/agilexrobotics/piper_ros",
                  "revision": REVISION, "model": upstream_path, "license": "MIT",
                  "files": {str(p.relative_to(destination)): hashlib.sha256(p.read_bytes()).hexdigest()
                            for p in sorted(destination.rglob('*')) if p.is_file() and p.suffix in {'.STL', '.dae', '.urdf'}}}
    (vendor / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    print(f"Prepared {path}", flush=True)
    return path


def convert(urdf):
    from isaacsim import SimulationApp
    app = SimulationApp({"headless": True})
    try:
        import omni.kit.commands
        from isaacsim.core.utils.extensions import enable_extension
        enable_extension("isaacsim.asset.importer.urdf")
        _, config = omni.kit.commands.execute("URDFCreateImportConfig")
        config.set_merge_fixed_joints(False)
        config.set_fix_base(True)
        config.set_import_inertia_tensor(True)
        config.set_parse_mimic(True)
        config.set_self_collision(False)
        config.set_convex_decomp(True)
        config.set_make_default_prim(True)
        config.set_create_physics_scene(False)
        usd = ROOT / "source/Galaxea_Lab_External/assets/Robots/PiPER/piper.usd"
        success, prim = omni.kit.commands.execute(
            "URDFParseAndImportFile", urdf_path=str(urdf), import_config=config, dest_path=str(usd))
        if not success or not usd.is_file():
            raise RuntimeError("PiPER USD conversion failed")
        from pxr import Usd
        base = Usd.Stage.Open(str(usd.parent / "configuration/piper_base.usd"))
        for link in ("workcell_base", "camera_head_mount"):
            # Empty URDF links have no visual payload. The importer otherwise
            # leaves dangling references to nonexistent /visuals prims.
            visual = base.GetPrimAtPath(f"/piper/{link}/visuals")
            if visual:
                visual.GetReferences().ClearReferences()
        base.GetRootLayer().Save()
        print(f"PIPER_ASSET_READY {usd} {prim}", flush=True)
    except BaseException:
        import os
        import sys
        import traceback
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        # Kit fast shutdown can hide the exception and return status zero.
        os._exit(1)
    else:
        app.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-only", action="store_true")
    parser.add_argument("--vendor-source", type=Path, help="Existing upstream checkout (offline build)")
    parser.add_argument("--convert-only", action="store_true")
    args = parser.parse_args()
    urdf = ROOT / "source/Galaxea_Lab_External/assets/Robots/PiPER/urdf/piper_dual.urdf" if args.convert_only else prepare_source(args.vendor_source)
    if not args.source_only:
        convert(urdf)
