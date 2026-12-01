# Rover replay and sensor gallery

[![Inline preview of three independently recorded rover paths and their forward progress](../media/authored-rover-replay-preview.gif)](../media/authored-rover-replay.mp4)

[Full MP4](../media/authored-rover-replay.mp4) · [High-resolution poster](../media/authored-rover-replay.png) · [Scaling plots](../benchmarks/README.md)

Three separate MuJoCo CPU drives cross the same authored tile edge and brake. The animation uses the recorded positions and simulation clock. The 10.8-second MP4 plays the sampled forward progress through 22.1 seconds of simulation. The shaded background is the authored heightfield preview.

| Profile | Terminal east (m) | Terminal speed (mm/s) | Full drive duration (sim s) |
| --- | ---: | ---: | ---: |
| Compact four-wheel | 3.90034 | 1.06 | 18.20 |
| Survey six-wheel | 3.90028 | 1.40 | 23.66 |
| Editable guest rover | 3.90010 | 18.58 | 18.42 |

All three passed the seam, clearance and braking criteria. The guest drive also checked the bound camera pose and IMU readback. Start with the [rover migration guide](terrain-and-rovers.md#bring-your-rover) to extend the same fixture with your own rover.

## Camera evidence

![Direct-light render and the matching solar-visibility and valid-hit masks](media/authored-scene.png)

The matching masks separate dark terrain from sky and record the fraction of visible solar rays. [Render a new camera or Sun](terrain-and-rovers.md#camera-and-sun) and save the case file alongside the outputs.

## Rebuild the gallery

Activate a Python 3.12 environment with the hashed CPU drive lock from the [setup guide](setup.md). Run from the checkout with a fresh output directory.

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

The render produces a PNG poster and an H.264 MP4 from the three drive receipts and `scene/fixed-sun.ppm`. To reproduce the inline preview with the installed FFmpeg executable, apply this filter to the MP4.

```bash
ffmpeg -i out/gallery/media/authored-rover-replay.mp4 \
  -vf 'fps=6,scale=640:-1:flags=lanczos,split[x][y];[x]palettegen=stats_mode=diff[p];[y][p]paletteuse=dither=bayer:bayer_scale=4' \
  -loop 0 out/gallery/media/authored-rover-replay-preview.gif
```

`python -c "import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())"` prints the FFmpeg executable path if it is absent from PATH. Keep the receipts with visualizations from modified scenes. The gallery uses the project-authored terrain and retains its [MIT license](../LICENSE).
