# Rover replay gallery

[![Authored rover tracks and forward progress through the shared tile edge](../media/authored-rover-replay.png)](../media/authored-rover-replay.mp4)

[Watch the 10.8-second MP4](../media/authored-rover-replay.mp4) · [Throughput and latency charts](../benchmarks/README.md) · [Direct light and depth outputs](terrain-and-rovers.md)

Three separately driven MuJoCo CPU rovers cross the same authored tile edge and brake. The moving markers follow the saved simulation clock. The 10.8-second clip plays the sampled progress through 22.1 seconds of simulation. The shaded background is the bundled authored heightfield preview.

| Profile | Terminal east (m) | Terminal speed (mm/s) | Full drive duration (sim s) |
| --- | ---: | ---: | ---: |
| Compact four-wheel | 3.90034 | 1.06 | 18.20 |
| Survey six-wheel | 3.90028 | 1.40 | 23.66 |
| Editable guest rover | 3.90010 | 18.58 | 18.42 |

All three passed the drive receipt's seam, clearance and braking criteria. The guest receipt also includes the bound camera pose and IMU readback. Follow the [setup](setup.md) to collect a new run with an edited rover, or the [pinned benchmark](../benchmarks/REPRODUCE.md) to measure independent rollout scaling.

## Rebuild the gallery

Activate a Python 3.12 environment and use the hashed CPU drive lock in the [setup guide](setup.md). Run from the checkout with a fresh output directory.

```bash
rille-scene export out/gallery/scene
rille-scene run out/gallery/scene --rover compact-four --output out/gallery/compact.json
rille-scene run out/gallery/scene --rover survey-six --output out/gallery/six.json
rille-scene profiles --custom --output out/gallery/profiles.json
rille-scene export out/gallery/guest-scene --profiles out/gallery/profiles.json
rille-scene run out/gallery/guest-scene --rover byor-survey-proxy --output out/gallery/guest.json

python -m pip install matplotlib==3.10.7 numpy==2.2.6 Pillow==13.0.0 imageio-ffmpeg==0.6.0
python examples/render_rover_gallery.py out/gallery out/gallery/media
```

The rendering step consumes the three accepted drive receipts and the authored preview in `scene/fixed-sun.ppm`. It produces a PNG poster and an H.264 MP4. Keep a copy of each drive receipt alongside media from a modified scene.
