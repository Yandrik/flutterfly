# Known issues and manual smoke checks

## Known limitations

- Signal contour visibility has been inconsistent across browser/GPU combinations. The maintenance pass did not reproduce it in the browser or export a field probe. If contours are absent, enable diagnostics, try CPU contours, export the field probe, and save browser console errors with the actual simulation fields.
- Food particles and predation remain experimental, disabled by default, and require restart after activation. Native tests cover feeding conflicts, capacity, zero-yield protection and food projection; that does not make the feature a default ecology.
- Video export requires FFmpeg with libx264 on PATH. FFmpeg was not installed in the validation environment, so current video export availability was not verified.
- The GUI interaction suite was not repeated during this synchronization. CLI build, portable and native test success do not establish browser control or rendering success.

## Manual browser pass

On the current Windows GPU/browser installation, start with `Start-FLUTTER.cmd` and check:

1. The displayed version is `v0.40`; the manager reports the same version and serves the page from this checkout's `web/` directory.
2. The Development preset starts. Reroll the seed and restart. Try category and global randomization, then confirm global randomization preserves the genome setup. Export and re-import a configuration.
3. Check pause/resume, 30/60/120 TPS and maximum speed, viewport-height canvas and fullscreen. Confirm the information icons align beside their controls.
4. Adjust FLUTTER intensity; inspect population, births/deaths and energy history. Show signal, food and predation fields where enabled, and try discovery highlighting.
5. Export the performance report. Try video export only when FFmpeg is installed. Confirm ordinary exploration has snapshot recording off unless explicitly enabled.

The release evidence under `docs/evidence/v040/` contains targeted browser results from the v0.40 source package. The manual pass above remains outstanding for this local runtime synchronization.
