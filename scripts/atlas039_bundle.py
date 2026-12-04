"""Verify and optionally unpack the access-controlled Atlas-039 RC3 bundle."""

import argparse
from hashlib import sha256
import json
from pathlib import Path, PurePosixPath
import re
from tempfile import TemporaryDirectory
from zipfile import BadZipFile, ZipFile


INVENTORY_SHA256 = "8bb070489f4d3ffef969cb83533f61c8c279d4cdcc9430f6aa749e570cc0f4b2"
CHUNK = 4 * 1024 * 1024
WINDOWS_RESERVED = {"con", "prn", "aux", "nul", *(f"{p}{i}" for p in ("com", "lpt") for i in range(1, 10))}


def canonical_member(name):
    path = PurePosixPath(name)
    if not path.parts or path.is_absolute() or path.as_posix() != name:
        raise ValueError(f"Invalid relative path: {name}")
    for part in path.parts:
        if not re.fullmatch(r"[A-Za-z0-9_.-]+", part) or part.endswith("."):
            raise ValueError(f"Invalid path component: {name}")
        if part.split(".")[0].casefold() in WINDOWS_RESERVED:
            raise ValueError(f"Reserved filename: {name}")
    return path


def copy_checked(source, spec, target=None, combined=None):
    digest = sha256()
    expected = spec["bytes"]
    remaining = expected
    if type(expected) is not int or expected < 0:
        raise ValueError("Invalid expected size")
    while remaining:
        data = source.read(min(remaining, CHUNK))
        if not data:
            raise ValueError("Unexpected end of file")
        remaining -= len(data)
        digest.update(data)
        if combined is not None:
            combined.update(data)
        if target is not None:
            target.write(data)
    if source.read(1) or digest.hexdigest() != spec["sha256"]:
        raise ValueError("Size or SHA-256 differs")


def read_bundle(downloads, expected_inventory):
    path = downloads / "Atlas-039-RC3-transfer-inventory.json"
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != expected_inventory:
        raise ValueError("Inventory SHA-256 differs")
    inventory = json.loads(raw)
    receipt = json.loads((downloads / "archive-receipt.json").read_bytes())
    if (receipt["inventory_sha256"] != expected_inventory
            or receipt["source_release_commit"] != inventory["release_commit"]
            or receipt["freeze_manifest"] != inventory["freeze_manifest"]):
        raise ValueError("Archive receipt describes a different dataset")
    archive_specs = receipt["verified_archives"]
    groups = inventory["frozen_atlas"] + inventory["additional_append_inputs"]
    if [spec["name"] for spec in archive_specs] != [group["planned_name"] for group in groups]:
        raise ValueError("Archive roster differs from the inventory")
    seen = set()
    for group in groups:
        if len(canonical_member(group["planned_name"]).parts) != 1:
            raise ValueError("Archive names must be filenames")
        for member in group["members"]:
            name = canonical_member(member["path"]).as_posix().casefold()
            if name in seen:
                raise ValueError(f"Repeated member path: {name}")
            seen.add(name)
    return zip(groups, archive_specs, strict=True)


def verified_archive(downloads, scratch, spec):
    name = spec["name"]
    existing = downloads / name
    if existing.is_file():
        with existing.open("rb") as source:
            copy_checked(source, spec)
        return existing

    parts = spec.get("parts", [])
    if not parts or sum(part["bytes"] for part in parts) != spec["bytes"]:
        raise ValueError("Incomplete archive volume roster")
    rebuilt = scratch / name
    digest = sha256()
    with rebuilt.open("xb") as output:
        for idx, part in enumerate(parts, start=1):
            if part["name"] != f"{name}.{idx:03}":
                raise ValueError("Unexpected archive volume name or order")
            with (downloads / part["name"]).open("rb") as source:
                copy_checked(source, part, output, digest)
    if digest.hexdigest() != spec["sha256"]:
        raise ValueError("Reassembled archive SHA-256 differs")
    return rebuilt


def verify_bundle(downloads, output=None, *, expected_inventory=INVENTORY_SHA256):
    groups = read_bundle(downloads, expected_inventory)
    if output is not None and output.exists():
        raise ValueError(f"Choose a new output directory: {output}")
    parent = output.parent.resolve(strict=True) if output is not None else None
    counts = {"archives": 0, "files": 0, "uncompressed_bytes": 0}
    with TemporaryDirectory(prefix="rille-atlas039-", dir=parent) as tmp:
        scratch = Path(tmp)
        extracted = scratch / "verified"
        if output is not None:
            extracted.mkdir()
        for group, spec in groups:
            name = spec["name"]
            try:
                archive_path = verified_archive(downloads, scratch, spec)
                with ZipFile(archive_path) as archive:
                    members = {member["path"]: member for member in group["members"]}
                    if (len(archive.infolist()) != len(members)
                            or set(archive.namelist()) != members.keys()):
                        raise ValueError("Unexpected or repeated ZIP paths")
                    for entry in archive.infolist():
                        member = members[entry.filename]
                        if entry.is_dir() or entry.file_size != member["bytes"]:
                            raise ValueError(f"Unexpected member size or type: {entry.filename}")
                        with archive.open(entry) as source:
                            if output is None:
                                copy_checked(source, member)
                            else:
                                path = extracted.joinpath(*canonical_member(entry.filename).parts)
                                path.parent.mkdir(parents=True, exist_ok=True)
                                with path.open("xb") as target:
                                    copy_checked(source, member, target)
                        counts["files"] += 1
                        counts["uncompressed_bytes"] += member["bytes"]
                counts["archives"] += 1
                if archive_path.parent == scratch:
                    archive_path.unlink()
            except (BadZipFile, OSError, ValueError) as exc:
                raise ValueError(f"{name}: {exc}") from exc
        if output is not None:
            if output.exists():
                raise ValueError(f"Output path became occupied: {output}")
            extracted.rename(output)
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--downloads", type=Path, required=True, help="Folder containing the shared inventory, receipt and ZIPs or numbered pieces")
    parser.add_argument("--output", type=Path, help="Extract to this new directory. Omit to verify only.")
    args = parser.parse_args()
    try:
        result = verify_bundle(args.downloads.resolve(strict=True), args.output)
    except (KeyError, OSError, ValueError) as exc:
        parser.exit(2, f"Atlas bundle refused: {exc}\n")
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
