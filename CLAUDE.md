# Puzzle-Joiner

Python/Qt desktop app for assembling puzzle pieces from scanned PDFs or images. Split into a `puzzle_joiner/` package, launched via `./puzzle-joiner` (uv script).

## Tech Stack

- **Python 3.14+**, packaged with `uv` (inline script dependencies in `puzzle-joiner`)
- **PySide6** (Qt6) for UI
- **OpenCV** for image processing and feature matching
- **NumPy**, **tifffile** for array manipulation and TIFF export
- **Poppler** (`pdfseparate`, `pdftocairo`, `pdfinfo`) and **ImageMagick** (`convert`) for PDF handling
- **System QGIS** (Qt5/PyQt5, optional) for OSM tiles and GCP fitting. The georeferenced export needs no GDAL — it writes the GeoTIFF tags itself. Both are system packages, not wheels; see `georef.py` for how a Qt5 library runs inside this Qt6 app.

## File Structure

```
puzzle-joiner              # Entry script (uv shebang, deps, thin launcher)
Makefile                   # make check: syntax, unit tests, boot test
puzzle_joiner/
  __init__.py              # Empty
  __main__.py              # main() entry point (also supports python -m puzzle_joiner)
  priority.py              # LOW_PRIO prefix, _set_low_priority() for nice/ionice/chrt, OOM preference
  memory.py                # available memory, RSS of descendant processes
  model.py                 # PuzzlePiece data model
  preprocessing.py         # PDF split, border crop, legend removal, auto-crop computation
  cache.py                 # Page cache (~/.cache/puzzle-joiner/{md5}/)
  matching.py              # ORB features, pairwise matching, auto-detect, snap
  legend.py                # Legend instances, export anchor + uprighting math
  georef.py                # QGIS bridge: OSM tile rendering + GCP transform fitting
  veloroute.py             # runs veloroute's `mix velo.map.image.from_qgis` on an export
  export.py                # Layered + flattened TIFF export
  undo.py                  # QUndoCommand subclasses (TransformCommand, SnapCommand, CropCommand, LockCommand, GeorefCommand, LegendGroupCommand)
  worker.py                # WorkerSignals, Worker (QRunnable pattern), hold_until_done
  widgets.py               # All Qt widgets (handles, piece items, scene, view, thumbnails, dialogs)
  main_window.py           # MainWindow (toolbar, import flow, action handlers)
tests/
  test_preprocessing.py    # parse_page_range tests
  test_matching.py         # decompose_affine tests
  test_model.py            # PuzzlePiece math (crop, affine, bounding box)
  test_cache.py            # cache path generation
  test_priority.py         # LOW_PRIO prefix
  test_undo.py             # undo/redo commands (transform, snap, lock)
  test_lasso.py            # lasso crop: alpha masking, holes, polygon editor, cut-tool undo
  test_legend.py           # legends: cutting, anchor/upright math, holes, gating, persistence
  test_export.py           # export: rotation, band streaming, lasso + uncropped canvas
  test_georef.py           # georeferencing: canvas GCP mapping, fit, persistence, dialog
  test_veloroute.py        # veloroute import: arguments, overwrite answer, failure reporting
  test_worker.py           # unreferenced workers deliver their signals without crashing
  test_boot.py             # smoke test: MainWindow constructs, legend add/undo/restore, groups
```

## Module Responsibilities

### `model.py`
`PuzzlePiece` — holds full-res BGRA image, display pixmap (max 2048px), thumbnail (256px), and transform state (`x, y, rotation_deg, scale, crop_rect`, `lasso_poly`, `lasso_holes`). Key methods: `get_affine_matrix()`, `get_bounding_box()`, `get_cropped_image()`.

`gcps` holds the page's ground control points as `[(img_x, img_y, map_x, map_y), ...]`. The image coords are **full-image** ones — the same space as `crop_rect` and `lasso_poly`, and the space `GeorefDialog` shows — so a point stays put when the crop changes. See `georef.py`.

`layout_key()` is the piece's identity for layout persistence. Pages key on their source basename; legend instances share their page's source path, so they append `#legend{n}` to be told apart from the page and from each other. See `legend.py` for the rest of the legend state.

**Cropping.** `crop_rect` is always the rectangle that defines the piece's local coordinate system, so all geometry stays rect-based. An optional `lasso_poly` (polygon in full-image coords, with `crop_rect` holding its bounding box) additionally masks the alpha channel, which is what hides the outside in the preview and the export. `apply_crop(crop_rect, lasso_poly, lasso_holes)` sets all three and refreshes the mask; the mask is written into `image`'s alpha in place so `get_cropped_view()` stays zero-copy, with the original channel kept in `_base_alpha` so edits are repeatable. `get_match_image()` returns the rect crop with the mask lifted — matching deliberately ignores the lasso so a rough outline cannot cost a pair its overlap. `get_outline_points()` returns the opaque extent in local coords, which the export uses to size its canvas.

**Holes.** `lasso_holes` is a list of rings punched out of the mask, in the same space as `lasso_poly`, and they need no outer lasso — a rect crop with a bite out of it is a legitimate cut. `has_mask()` is the predicate for "anything is masked", since either field alone is enough. Each ring is filled into a second mask and taken off as its complement rather than leaning on `fillPoly`'s even-odd parity, one call per ring: handed several at once, two overlapping holes cancel where they meet, and a zero fill would leave a hard rim where a hole deserves the same antialiasing as the outline.

A hole only ever subtracts, so `get_outline_points()` keeps reporting the outer ring and every consumer of it — canvas sizing, `_piece_bbox`, `map_footprint`, the legend anchor maths — is already right for a holed piece. `get_hole_outlines()` is the separate accessor, and only the two places that need to know a hole is *not map* use it (see `legend.py`). It returns nothing for `use_lasso=False`, because the uncropped export reduces the mask to the crop rect and the holes close up with it.

### `preprocessing.py`
Pipeline: `pdfseparate` → ImageMagick convert at 300 DPI → border line detection via Hough transform (`autocrop_border_lines`) → legend/margin removal (`remove_legend`) → auto-crop computation (`compute_auto_crop_rect`). Also contains `_convert_and_process_page` worker for ProcessPoolExecutor. Imports `LOW_PRIO` from `priority`.

**Image pages.** A page that is one image (`extract_page_image`) is taken at the image's native resolution with `pdfimages` instead of rendered at 300 DPI, which would only resample it. It qualifies with a single image covering half the page or more, and only if a low-resolution render matches the image — that check rejects vector overlays and also finds the image's rotation or mirroring, which `pdfimages` does not apply. Extraction is PPM, not PNG: a 35 Mpx page takes 2 s against 23 s.

**Render scheduling.** `render_pages` starts uncached page renders one at a time, each once the previous one has finished or run for `RENDER_START_GAP` (5 s), and only while `MemAvailable` exceeds the largest per-page footprint seen so far. A footprint comes from the summed RSS of the running renders (divided by their count) and from the peak each finished page reports through `_render_page_measured`. With nothing running, the next page always starts.

### `cache.py`
Persistent cache at `~/.cache/puzzle-joiner/{md5}/`. Stores uncropped page PNGs (`page_XXXX.png`) and auto-crop rects (`page_XXXX_autocrop.json`). `_load_cached_page` reads or recomputes crop rect on load. Imports `compute_auto_crop_rect` from `preprocessing`.

### `matching.py`
- **ORB extraction** (`compute_orb_features`): per-channel (B,G,R), optional gray masking, WTA_K=4.
- **Pairwise matching** (`estimate_pairwise_transform`): BFMatcher cross-check → `estimateAffinePartial2D`. Pixel-level validation.
- **Auto-detect** (`auto_detect_placements`): greedy BFS placement, >75% pixel match threshold.
- **Snap** (`snap_piece_to_neighbors`): 50k features, no gray masking, ROI-based overlap matching, ≥50% pixel threshold.

### `legend.py`
A legend is a region lifted off a page and placed beside the assembled map — a `PuzzlePiece` with `is_legend` set, owning its own copy of the pixels (so editing the page cannot punch holes in it, and one region can be included any number of times). `make_legend_piece` cuts one from a page, taking `_base_alpha` so a lasso drawn round the map does not make the legend transparent; `clone_legend_piece` duplicates an instance.

**Anchor and uprighting.** On the canvas a legend rotates freely, which is how a user lines it up against a map sitting at an arbitrary angle. The export throws that rotation away: `anchor_local` finds the point of the legend nearest the map (`map_hull`, densified outline so the winner can land mid-edge), and `upright_affine` re-emits the legend axis-aligned about that point. Pivoting on the anchor is what keeps the legend as close to the map as the user placed it, whatever rotation the export applies to the map. Distances are measured in canvas space — the global rotation is rigid, so the winning point is the same one in export space. `anchor_pair` returns the world-space anchor and its nearest map point, which the canvas draws as the export-pivot indicator.

Note the legend body *does* swing when it is uprighted; only the anchor is pinned. The pivot is shown on the canvas so that swing is predictable.

**Groups turn as one.** `legend_units` makes each legend group one unit, and every ungrouped legend a unit of its own. `unit_anchors` picks the member point nearest the map as the unit's single pivot, and gives every member that point in its own local coordinates, so `upright_affine` squares each member up about the same spot. Members that share a rotation therefore keep their arrangement exactly. With a pivot per member, a stacked group swung apart into a staircase. `anchor_pair` shows that shared pivot on the canvas, and `separate_legends` measures and moves a unit as a whole.

**What a legend is measured against.** `map_regions` gives each map piece as (outline, holes) in world coords — outlines, not hulls. One hull over the whole map fills in every bend of the road it follows, and even a hull per page measured two to three times the ground that page covers. Legends pushed clear of a shape that size finished up to 120 m from the map, having been moved as much as 250 m to get there; against the real outlines they move 0–11 m and sit 0.3–15 m clear. `map_outlines` and `map_holes` are the two halves of it, kept aligned by position. Holes stay paired with the piece they came from rather than pooled: where two pages overlap, one page's hole can be covered by the other's pixels, and only the pairing can tell.

**A legend in a hole.** A hole is ground the map does not cover, so a legend may stand in one — and that is the case that makes a hole more than a mask detail. Two places have to know:

- `_depth_in_map` works per region now (`_region_depth`): inside a hole it returns the negated rim distance, so the point reads as *off* the map by how far it is from the rim, and the max over regions still lets another page covering that hole win. Without this a legend in a hole measures as inside the map, and `_outward_direction` evicts it through the whole page.
- `convex_parts` leaves the hole uncovered, so the ray clipping finds nothing there to clear.

`_boundaries` pools outlines and hole rims for the nearest-point queries, where a rim is simply more edge and needs no telling apart. The upshot is that the anchor lands against the rim and the legend is uprighted about a point inside the hole. A legend too big for its hole is still pushed out through the page, since that is genuinely the shortest way clear.

**Decomposing for the ray clipping.** `convex_parts` covers a region exactly with convex pieces, so nothing is fattened to buy the convexity `_ray_overlap_interval` needs. Without holes that is ear clipping into triangles: 290 triangles for a five-page plan, 12 ms. With holes it is `_slab_parts`, cutting vertical slabs at every vertex x — between two neighbouring x no vertex exists, so the crossing edges are fixed and their y vary linearly, which makes each parity-paired interval exactly one trapezoid. Bridging each hole into the outline and ear clipping the result is the usual move and was tried first; two bridges can meet at a vertex and hand the ear clipping a polygon it cannot read, measured as overlapping triangles with the hole covered twice over. Slabs need no visibility reasoning at all, and keeping only intervals whose centre is inside the outline is also what gets a hole overlapping the outline's edge right — the bite is cut, and the part hanging outside adds nothing.

`_convex_cover` is the same question for the legend itself: its hull when its outline is convex (a rectangle is, which is the usual legend, so the common path costs one shape) and its triangles when a lasso made it concave. `_clear_distance` takes the mover as a list of parts for that reason — a hull over a lassoed legend would have it shoved out of ground its own outline never reached, which matters for one that only just fits where it stands. Before the exact clipping runs, each (part, obstacle) pair is rejected on sideways extent: translating along the ray does not change what a shape covers across it, so two shapes whose perpendicular projections miss can never meet, whatever t. That is most pairs, since a legend is narrow and the map it sits under is long — it took the separation pass for a five-page plan with 12 legends from 2.3 s to 1.0 s, and 4.5 s to 1.2 s with holes in play.

**Separation.** Because the swing changes a legend's footprint, a legend clear of everything on the canvas can land on the map or on a neighbour once squared up — the pivots are per legend, so nothing about the rotation keeps two of them apart. `separate_legends` resolves that afterwards: legends are processed nearest-the-map first (ties by instance number, so the result does not depend on list order), and each is translated the shortest distance that clears the map and every legend already placed. Candidate directions are straight out from the map plus both sideways; reversing back towards the map is only allowed for a legend that *starts* on top of it, where the nearest edge is the way out. The distance along a direction is exact, not iterative: `moving + t*d` meets an obstacle exactly when `t*d` is inside the Minkowski difference, which is convex, so `_ray_overlap_interval` gets the overlapping `t` range by clipping the ray against its edges, and `_clear_distance` sweeps those ranges until `t` is outside all of them. A nudge is a pure translation, so it cannot reintroduce rotation.

### `georef.py`
Borrows the **system QGIS** install (`/usr/lib/python3/dist-packages`, appended to `sys.path` so the app's own numpy still wins). QGIS is a package, not a wheel, so it may be absent — `available()` is the gate every caller checks, and the Georeference action just reports it is missing.

**Two Qt versions, one process.** QGIS is Qt5/PyQt5 and this app is Qt6/PySide6. They coexist because Qt versions its symbols, on one condition: `QgsApplication([], False)` — GUI disabled, so QGIS never loads a Qt5 platform plugin and never contests the event loop. PySide6 owns all the windowing. Hence `qgis.gui` is unusable and nothing here returns a Qt object: pixels leave as numpy arrays, points as tuples, so a Qt5 wrapper can never reach a PySide6 call. `initialize()` must run on the GUI thread; `ready()` guards the renders, which would crash rather than fail without it. `render_osm` is safe off-thread — the job runs its own threads and `waitForFinished` needs no event loop of ours.

What is borrowed is the tile stack (fetching, caching, zoom choice, reprojection, labels) and `QgsGcpTransformerInterface`. Map coordinates are EPSG:3857 throughout, which is what the tiles render in and what the user's clicks are measured in, so the warp reprojects nothing.

**The row flip.** Image rows run down and northings run up, so the mapping contains a reflection, which a similarity transform cannot express — given raw rows, Helmert approximates the flip by rotating the map 45°. QGIS wants the reflection taken out of the points it is *fitted* on but puts it back itself when *transforming*, so `fit()` negates the row on input and not on query. That asymmetry was measured, not deduced: of the four sign combinations only this one reproduces a known north-up mapping exactly (`test_georef.TestFit`). Linear survives either way — having no rotation to protect, it absorbs the flip as a negative y scale.

### `veloroute.py`
Runs veloroute's `mix velo.map.image.from_qgis <project> <article>` on the files the export just wrote, from the checkout at `REPO_DIR`. The point of doing it from here is the first argument: the task wants the `.qgs` and the obvious file to reach for is the `.tif` beside it, which fails deep inside an XML parser. The path is filled in from the export, so it cannot be the wrong one.

**Through mise, not straight to mix.** The repo pins its own Elixir, OTP and Rust in `.tool-versions`, and this process inherits whatever versions launched the app — measured here as Elixir 1.18.3/OTP 27 against the repo's 1.20.4/OTP 29. That is not cosmetic: mix throws `_build` away when the compiler version changes, so an import on the wrong Elixir forces a full recompile and the next run of the dev server forces another one straight back. `mise exec` resolves the repo's own versions, which also hands the native deps a working cargo instead of the stale mise shim that shadows `~/.cargo/bin` (which is what made `ortex` fail to compile).

**One build directory, one writer.** Even on matching versions, two mix processes on one `_build` corrupt each other, so `dev_server_running` looks for a BEAM process whose cwd is the checkout and the export asks before starting. Best effort by nature — a dev server started from elsewhere, or in a container, is invisible from here — so it is a question and not a refusal.

**Streaming.** The output is read line by line and handed to `on_line`, because a docker build plus every zoom level is minutes with nothing else to show for it. The lines are collected as well, for reporting a failure. The read blocks until the task closes its output, so the timeout cannot be a parameter of it: a `threading.Timer` kills the process, which is what ends the loop.

**The overwrite prompt.** The task asks before replacing an article's existing `.pmtiles`, and nobody can see that prompt from the export worker. Closing stdin does *not* answer it safely: `Cli.confirm` reads EOF as the prompt's default and that default is yes, so a closed stdin quietly overwrites. The answer is therefore decided in the export dialog and piped in as one line, which is enough because the task asks exactly once. Declining leaves the existing file alone and comes back as a failure carrying the task's own words.

The task also prints its own failures and still exits 0, so the exit status alone would call a failed conversion a success; the output is checked as well.

**Cancelling.** A set `cancel` event sends SIGTERM, not SIGKILL. `mise exec` and the Elixir launcher both `exec`, so the signal reaches the BEAM, and the task traps it and stops its erlexec children — for docker that is `docker kill` on the container. SIGKILL would leave the container running, so it is only the fallback after `CANCEL_GRACE` seconds.

### `export.py`
- **Layered TIFF**: each piece as a separate BigTIFF layer (deflate, 1024x1024 tiles).
- **Flattened TIFF**: alpha-composite all pieces onto single canvas.
- **Uncropped flattened TIFF** (`export_flattened_tiff(..., uncropped=True)`): the same composite with every lasso reduced to its bounding rect, written alongside the others as `{name}_uncropped_flat.tif`. `_lassos_lifted` puts each piece's `_base_alpha` back for the duration of the write rather than copying pixels, so the warps stay zero-copy, and `refresh_lasso_mask()` rebuilds the mask afterwards.
- **One canvas for every file.** `export_canvas` is sized from the crop rects — never from the lasso hulls, which would clip the uncropped file — so all three files come out the same size on the same origin and overlay exactly. That is the point of the uncropped file: georeference it, then swap the lassoed one in for display. Only the interpolation differs, by at most one step, because the two renders hand `warpAffine` different box offsets.
- `_warp_region` fills the destination a column at a time and crops the source to the window that can actually reach it. Both halves matter at this size: the whole page was otherwise handed to OpenCV for every band it touches, and OpenCV's **Lanczos path refuses a source at or past SHRT_MAX on either axis** — which one page of a 300 dpi plan reaches on its own. Linear and cubic have no such limit, so cubic is the fallback if a source slice ever exceeds it anyway. Rows are tiled as well as columns, because a band on a narrow canvas runs to tens of thousands of rows and would push the source window past the limit by its height alone. Re-origining shifts the fixed-point sample position by up to 1/32 px, so output is not bit-identical to one huge call: bilinear stays within a level, Lanczos reaches about a dozen on the odd pixel of hard linework.
- Per piece, `_piece_bbox` still renders only the area that can show, so a lasso keeps its warp down to the polygon hull. The hull is padded by the piece's scale plus 2 px: `fillPoly` antialiases the mask outside the polygon and the warp spreads that again, and the same pad on the rect box keeps it a superset so the shared canvas clips neither file.
- **Georeferenced TIFF** (`{name}_warped.tif`): offered whenever a page carries control points. `export_geotiff` folds the georeferencing into the affines the compositor already applies, so there is **no warping step and no intermediate raster** — the pixels are read once, resampled once (Lanczos), and streamed band by band like every other export. That is what lets it survive a canvas far larger than memory; a 5.8 Gpx export of a real plan takes ~130 s and 221 MB.
- `canvas_gcps` pools every page's points in canvas coordinates, with no origin subtracted: the export derives its own origin after transforming. The coordinates are absolute, so adding or removing a legend cannot shift them.
- `georef_transform` turns the fit into a grid whose pixel **is the fit's own scale**. At that pixel size the map's transform is a pure rotation, which is the whole trick: no rescaling of anything, and `_export_affines(pieces, global_transform=G)` then handles legends with the machinery that already existed. A legend rides the georeferencing as far as its anchor and is re-emitted upright there, so it **follows the map round without being turned with it** — see `legend.py`. `export_order` still composites legends last, so they sit on top. Verified on a plan whose pages sit at 16.6°: the legends come out axis-aligned and crisp.
- **Map footprint** (`{name}_warped.geojson`): `map_footprint` traces the ground the map covers from the map pieces alone, so a legend — which sits beside the map, over ground it has nothing to do with — is never part of it. It cannot be read back off the finished raster: nothing in those pixels says which blob is a legend, and on a real plan `gdal_footprint` returned seven parts, six of them legends, with the map **fourth** in the list. Sorting by size works until a small map meets a large legend, so the export states the answer instead of leaving it to be inferred. `write_qgis_project` carries it as a vector layer, where the task's `.tif` filter passes over it.
- **Cancelling.** Every TIFF writer takes a `cancel` event, checked once per tile by `_checked`, which raises `ExportCancelled` through `TiffWriter.write`. `_remove_on_cancel` deletes the partial file after the writer has closed it.
- `_geotiff_tags` writes the pixel scale, tie point and CRS straight into the TIFF. Bolting them on afterwards with `gdal_translate` would re-encode every tile to record six numbers.
- `_compute_optimal_rotation` sees map pieces only: a legend is not part of the shape being minimised, and it does not keep the angle it is measured at. `_export_affines` then rides each legend along the global rotation as far as its anchor, re-emits it upright, and runs `separate_legends` to nudge any overlaps apart (all three in `legend.py`); everything downstream is affine-generic and needs no legend case. `export_order` puts legends last so they composite on top.

### `worker.py`
`Worker` runs a function on `QThreadPool`. **A runnable must outlive the signals it emits.** The pool deletes a runnable once `run` returns, and with it the signals object it owns, while those signals are still queued for the GUI thread; delivering one then segfaults in shiboken, with no Python traceback. `hold_until_done` keeps the runnable in a module-level set until its `done` signal, emitted last, reaches the GUI thread. `Worker` and `ThumbnailWorker` both do this, so a caller may drop its reference right after `start()`, as `OsmView` does on every pan and zoom.

### `widgets.py`
- `HandleItem`, `TransformHandles`: GIMP-style resize/rotate handles. `_snapped_rotation_delta` makes a legend magnetic about 0/90/180/270 within 8 degrees, shared by the rotate handle and the canvas-drag rotate since both compute the same delta. Legends only: the export squares one up regardless, so its canvas angle exists to line it up against a map that sits askew, and a page keeps the fine control matching needs.
- `PuzzlePieceItem`: syncs between model and scene, red border when selected.
- `PuzzleScene`, `PuzzleView`: virtual canvas with zoom/pan.
- `ThumbnailPanel`: horizontal strip with lock/matched/group indicators; green border for legends, which are never "matched" and so must skip the unmatched tint. Right-click offers Lock plus Add Legend on a page, and on a legend Duplicate/Delete plus Group With and Ungroup, relayed to `MainWindow` as signals. Grouping names two legends at once and selection here is one at a time, so the partner comes from a submenu rather than from the selection.
- `PuzzleScene.update_legend_anchor`: dashed marker showing the point the export will pivot a selected legend on. `get_neighbors` and `get_drag_group` both exclude legends, so no snap can reach them and no lock group can drag them.
- `PdfImportDialog`: page selection grid with async thumbnail generation.
- `CutToolDialog`: crop region editor showing the full uncropped image, unmasked so an existing lasso can be pushed outwards. Two tools: Rectangle (`CropRectItem`) and Lasso (`LassoItem`). Holes get no tool of their own — once the outline is closed, drawing again punches one, since there is nothing else a second ring could mean when the crop rect is the outline's bounding box.
- `ExportOptionsDialog`: checkboxes for which files an export writes, remembered for the next export in the same session. Every entry stands alone — the georeferenced file composites the pieces itself rather than warping the flat one, so it needs nothing but control points, and any single box is a valid export. It is also the sole default once the pages are georeferenced; without control points it cannot be written at all and the flat file takes over, so the dialog never opens with nothing to agree to. Below them is the veloroute hand-off, which is not a file and so stays out of `result_options`. It reads the QGIS project the georeferenced file writes, but it deliberately does not tick that file: wanting the import is not wanting to keep a raster that runs to hundreds of megabytes. Left unticked, the export writes it somewhere temporary and deletes it afterwards, which makes the import on its own a complete export. The article has no sensible default, so OK waits for one. The import is the sole default wherever it can run, overwrite included: re-exporting a plan is how an overlay gets corrected. The overwrite answer is collected here because nobody can see the task's own prompt from the export worker — see `veloroute.py`.
- `GeorefDialog`: page beside OSM, click one then the other to pair a control point. The page is shown **uncropped** like the cut tool (its crop outlined dashed, as a reminder of what survives), so a landmark just outside the crop is still usable. The splitter follows the page's long axis — a tall page leaves width to spare so the panes go side by side, a wide one stacks them — and the toggle flips it. Transform choice (Helmert default, Linear) lives here and is saved per document. Both panes are fitted in `showEvent`, not the constructor, where the widgets still have provisional geometry.
- `GcpView` / `OsmView` / `GcpMarkerItem`: shared pan/zoom (middle-drag, wheel) so both halves of a pair are placed the same way. `OsmView` scene coords are map metres with the **northing negated**, so scene y runs down like every other view and like the rendered rows; `scene_to_map` is therefore the only conversion the dialog needs. Tiles are fetched for the visible rect only, debounced, on a worker thread, each request carrying a token so a slow one landing late cannot overwrite a newer one. Refresh is driven off the **scrollbars**, not the gestures, so any scroll route (keys, trackpad) is covered. Markers ignore the view transform, since the map pane ranges from the whole world to one building.
- `LassoItem`, `LassoVertexItem`: GIMP-style piecewise-linear selection — click to place points, close by clicking the first point / double-click / Enter, Backspace to undo a point, drag a vertex to correct it, drag a midpoint knob to insert one, right-click to delete. `CropView` owns all the hit-testing and dragging, by ring and index: moving a point can rebuild the handle list, so no handle may hold the mouse grab — and with several rings, nothing may hold a ring either.
- Hole rings are `LassoItem`s with `hole` set, drawn blue and kept in `CropView.lasso_holes` beside the outline in `lasso_item`. A hole dims its *inside* rather than its outside, so each ring dims only what it cuts away and the overlays add up to the right picture with no path algebra between them. At most one ring is ever open for drawing, which is what `_open_ring` keys every gesture off. Right-clicking a point of a three-point hole deletes the hole, since a triangle cannot give up a point — that is the way to get rid of one.

### `main_window.py`
Toolbar workflow: Open PDF/Images → Auto-Detect → Snap → Cut → Add Legend → Georeference → Lock → Export. Add Legend and Georeference grey out while a legend is selected. Manages piece list, threading, progress dialogs.

**Export.** `on_export` opens `ExportOptionsDialog` first and asks for a path second, so backing out of the choice costs nothing. The selected files are written one after another, never concurrently: each sizes its band to the free memory, and two in flight would each believe they had the RAM the other was using. A veloroute import runs last, on the same worker, once the project file is on disk; its outcome rides back beside the written paths, and a failure opens the task's own output rather than reducing it to a status line. When the georeferenced file was not asked for, the import's copy of it goes to a scratch directory removed in a `finally`, and only the files that were asked for are reported as written. An export that keeps nothing asks for no path at all, since there would be nothing to put there.

The Cancel button beside the progress bar (`_run_with_progress(..., cancel=event)`) sets an event that the writers and the import both watch. The file in progress is removed; files already finished are kept and listed after "Export cancelled.".

**Selection after an import.** `_select_first_page` picks the first page once pages are loaded, skipping legends. An import that lands on nothing selected opens with every page-only action reporting "select a page first".

**Georeferencing.** `on_georeference` opens `GeorefDialog` on the selected page (legends carry no geography and are refused) and pushes a `GeorefCommand`; control points draw nothing on the canvas, so it needs no `sync_fn`. The method is one per document, kept in `self._georef_method`, as is the veloroute article in `self._veloroute_article` — one document is one article's map — both saved into `layout.json` — whose cache dir is already per input PDF — and read back by `load_georef_method`. `on_export` starts QGIS on the GUI thread before the export worker begins, since the fit runs on that worker.

**Legends.** `_map_pieces()` is the matching set — Auto-Detect and Snap both run on it, so legends are never matched or moved by them (Auto-Detect leaves them exactly where they are and says so in the status bar). `add_legend_from_page` opens `CutToolDialog` in `mode="legend"`, `duplicate_legend` clones one, and both go on the undo stack via `AddPieceCommand` (several at once under a macro, so a duplicated group undoes as one step). `on_add_legend` and `on_georeference` are greyed out while a legend is selected, since both refuse one anyway — a legend is cut from a page and carries no geography.

**Legend groups.** `legend_group` makes several legends move and duplicate as one, which is how a legend box and the scale bar beside it stay a pair. It is a group id rather than a flag because `is_locked` could only ever express one group, and duplicating a group has to put the copies in a group of their own — sharing the originals' would mean dragging the copy moved the originals too. `scene.get_drag_group` keeps pages and legends in separate groups, so a locked page cannot drag a legend along. `duplicate_legend` offsets every member by the same amount, taken from the legend that was clicked, so the copies keep the arrangement the originals have. Locking a legend is refused outright: it never did anything, and the message points at grouping instead. The export uprights and nudges a group as one unit; see `legend.py`. `_restore_legends` re-cuts saved legends before `load_layout` positions them, skipping any whose page is not loaded.

### `priority.py`
Builds `LOW_PRIO` prefix (`chrt --idle 0 nice -n19 ionice --class idle`) for subprocesses. `_set_low_priority()` for ProcessPoolExecutor worker initializer. `main()` calls `_prefer_oom_kill()` first, which sets `oom_score_adj` to 1000. Every child inherits it, the forkserver and its pool workers included, so under memory pressure the kernel kills the app's processes and leaves the rest of the desktop alone.

**Pool workers start cold.** Python 3.14 defaults to the `forkserver` start method on Linux, so a pool worker is a fresh interpreter rather than a copy of the parent: it re-imports the module and inherits no runtime state. Both pool entry points (`_load_cached_page`, `_convert_and_process_page`) and the initializer must therefore stay module-level and picklable, and must take everything they need through their args tuple — a module global set after import, or a closure, will not reach them. `LOW_PRIO` is safe because it is computed at import time, so the worker rebuilds it. This also means the pool no longer forks a live Qt process, which `fork` did.

## Key Data Flow

```
PDF/Images → convert & clean (parallel, low-prio) → cache → PuzzlePiece list
  → Auto-Detect (ORB matching, BFS placement) → scene positions
  → Manual adjust / Snap / Cut → Export TIFF
                              ↘ Add Legend (region off any page, excluded from
                                matching) → placed by hand → uprighted on export
                              ↘ Georeference (per page, against OSM) → points
                                pooled → fit folded into the export affines →
                                {name}_warped.tif (+ .qgs), legends upright
```

## Running

```
uv run puzzle-joiner
# or
python -m puzzle_joiner
```

## Checking & Testing

Run `make check` to verify syntax, lint, unit tests, and boot test. Do this instead of manually checking syntax.

```
make check          # all checks: syntax + lint + test + boot
make syntax         # Python AST parse of all .py files
make lint           # pyflakes undefined-name check
make test           # unit tests (pytest, no display needed)
make boot           # smoke test: MainWindow constructs (offscreen Qt)
```

Tests live in `tests/` and cover pure functions (`parse_page_range`, `decompose_affine`, `PuzzlePiece` model math, cache paths, priority). The boot test verifies the full import chain and MainWindow construction.
