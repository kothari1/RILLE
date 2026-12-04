# Reproduce the Atlas-039 RC3 scene

The [public quickstart](../README.md#quickstart) installs the authored RILLE scene and rover experiments on Ubuntu and Windows. For the Atlas-039 scene used for the native results, obtain the frozen bundle through the project’s private handoff. Access is required for its terrain and imagery.

| Workload | What to install | What to verify |
| --- | --- | --- |
| Portable rover dynamics and benchmark | RILLE and the pinned `drive` or `scaling` profile | Route, contact, brake and replay with the authored fixture |
| Read the frozen Atlas | Python and optionally the pinned `usd` profile | All 441 tiles and the detailed, decorated orbital and bare orbital OpenUSD stages |
| Rerun native Atlas dynamics and sensors | The pinned LODESTAR source and Isaac Sim 5.1 with bundled Warp 1.8.2 and a compatible NVIDIA RTX driver | GPU PhysX, RTX, route and contact, calibrated sensor data and timestamps |
| Regenerate Atlas-039 | The frozen Atlas plus the Atlas-038 append inputs and pinned bake source | Rebuilt geometry, parent digests, seams, coverage and stage content |

## Get and unpack the exact bundle

Put `Atlas-039-RC3-transfer-inventory.json`, `archive-receipt.json` and the eight ZIPs in one directory. Seven ZIPs carry the frozen Atlas and its original manifest. The eighth carries the additional append inputs. Allow about 25 GB of free disk space for the downloads and extracted tree.

Ubuntu (from the RILLE checkout):

```bash
python3.12 scripts/atlas039_bundle.py --downloads "$HOME/Downloads/atlas039" --output "$HOME/atlas039"
```

Windows PowerShell (from the RILLE checkout):

```powershell
py -3.12 scripts/atlas039_bundle.py --downloads "$HOME/Downloads/atlas039" --output "$HOME/atlas039"
```

The command checks the inventory against the release digest, checks each archive, and checks each member before installing the tree at the new output path. Omit `--output` to verify downloads without unpacking. If the handoff supplies numbered transfer volumes, keep their names and the corresponding receipt. The same command joins and verifies them.

Expect **8 archives, 6,838 extracted files and 14,197,148,934 extracted bytes**. The original freeze within that tree seals **4,089 payload files**. Its SHA-256 is `ea5ebf10d0eb274394450b0c1d3cdd2d11b03b1bb9665e3528753c7f8a2646f8`.

## Open, drive or rebuild

Keep the extraction-relative paths. The three stage entry points are under `reports/local/ce4-rock-pilot/march/atlas-039`:

- `detailed.usda` for the detailed scene
- `orbital-decorated.usda` for orbital terrain with rocks
- `orbital-bare.usdc` for the orbital surface

In OpenUSD, open the stage with `Usd.Stage.LoadNone` and load selected payloads for the neighborhood you want to inspect. This can open the full map index with a bounded resident scene. See the [USD setup](setup.md).

The private [Atlas-039 RC3 source pin and build runbook](https://github.com/leoask2002/LODESTAR/blob/2e3f8c8dcbec52f3037e3301508bc7e44a7e0100/docs/team/07-atlas039-and-rover-handoff.md) records the seed 2404, eight-worker bake from Atlas-038, locked tools and stage checks. Use an isolated checkout, preserve the specified relative asset paths and create a new output directory for the bake. The lineage from original flight imagery includes earlier reconstruction stages and separately held inputs.

For the native drive, start with the tile 11/14 sample and the project's pinned platform launch recipe. Keep the recorded rover, calibration, route, time step, lighting and camera settings when reproducing an archived measurement. Qualify collision, wheel contact, braking and sensor clocks before running a different route or chassis. Native reproduction requires the receiver’s approved NVIDIA runtime and local GPU admission. [Windows launch recipe](https://github.com/leoask2002/LODESTAR/blob/41e5a57b3d4574bd0cfcd84c22ca3771d835fded/docs/runbooks/overlays/atlas039-a3/README.md) · [Linux runtime recipe](https://github.com/leoask2002/LODESTAR/blob/3100ea31275bb72e93597908e0e667b414deece2/docs/runbooks/ce4-atlas039-yoda.md)

For a custom rover, use the [portable rover geometry and calibration examples](terrain-and-rovers.md#bring-your-rover). Keep recorded observations and evaluator truth in separate stores when replaying navigation results.
