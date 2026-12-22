# Real-Data Studio Sample Presets

Store each sample preset in its own subfolder inside `web_demo/samples/`:

```
web_demo/samples/
  preset1/
    cam0.jpeg
    cam1.jpeg
    cam2.jpeg
    cam3.jpeg
    preset.json
  preset2/
    cam0.jpg
    ...
    preset.json
```

Any subfolder containing `cam0..cam3` (`.jpg`, `.jpeg`, `.png`, or `.webp`) is automatically listed in the **Presets** dropdown in **Real-Data Studio** with its predetermined rig parameters and tracers locked in the UI.

Copy `preset.example.json` into a new preset folder as `preset.json` and customize `"name"`, `"radius_m"`, `"height_m"`, `"target_y"`, `"mobile_profile"`, `"max_depth_m"`, and per-camera `"tracers"`.
