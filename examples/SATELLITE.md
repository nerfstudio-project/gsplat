# Satellite training

Install the optional dependencies with `pip install --no-build-isolation -e '.[satellite]'` from
the repository root, then run these commands from `examples/`.

`satellite_trainer.py` is the dataset-agnostic satellite recipe. `python satellite_trainer.py --help` describes its scene and training flags.

## Files

Images live in `--data-dir`. `.tif` and `.tiff` are the satellite case. The loader also accepts `.png`, `.jpg`, `.jpeg`, `.ppm`, and `.npy`. `--image-list` is a text file, one filename per line. When the directory holds more collects than the run should use, the list names the subset. Every listed image is trained.

RPC files match the image stem. The accepted names are `stem.json`, `stem_RPC.json`, `stem_rpc.json`, `stem_RPC.TXT`, `stem_rpc.txt`, `stem.RPC.TXT`, `stem.rpc`, and `stem.rpc_adj`. They sit beside the image, or in `--rpc-dir` when another method wrote them elsewhere.

Ties are a JSON list of objects with `view`, `lon`, `lat`, `alt`, `column`, and `row`. The default file is `ties.json` in the image directory. `--ties` points at a file from another bundle adjustment.

A sun sidecar is `<stem>_sun.json`. It holds `azimuth_deg` and `elevation_deg`, or an ISO `timestamp`. Only `--shadows` reads it.

Height rasters for `--init-dsm`, `--height-raster`, and `score_satellite_dsm.py --lidar` are a single-band GeoTIFF with a CRS. An ellipsoidal file needs no offset. An orthometric file needs `--dsm-height-offset` during training. The score script reads the file as stored, so shift an orthometric raster before scoring. `--init-cop30` downloads Copernicus GLO-30 itself and shifts EGM2008 to ellipsoidal height.

## Training

The default recipe uses RPC projection, bundle adjustment, plane-sweep seeds,
wrapping losses, and per-view appearance correction. Shadows and a height loss
are opt-in. Training requires CUDA.

Wrapping uses median depth by default. `--rpc-expected-depth` uses the
alpha-weighted expected hit distance instead, changing the depth surface used
by the geometry losses.

Option descriptions, defaults, units, and combinations are documented in the CLI:

```bash
python satellite_trainer.py --help
```

## Outputs and viewing

Files in `--result-dir`:

| File | Use |
| --- | --- |
| `checkpoint.pt` | Resume training with `--resume`. |
| `point_cloud.ply` | View or export the geometry with baked appearance. |
| `scene.json` | Scene origin and run metadata. |

```bash
python simple_viewer.py --ply results/satellite/point_cloud.ply
```

The viewer automatically frames large scenes. Its free pinhole view uses stored
colours, so it can differ from a training RPC view.
