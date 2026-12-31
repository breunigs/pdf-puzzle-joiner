import math
import os
import re
import sys
import shutil
import tempfile
import threading
import concurrent.futures
from typing import Optional

import cv2
import numpy as np

from PySide6.QtWidgets import (
    QMainWindow, QWidget, QVBoxLayout, QToolBar, QStatusBar,
    QFileDialog, QDialog, QMessageBox, QProgressBar, QLabel, QPushButton,
)
from PySide6.QtCore import Qt, QTimer, QThreadPool
from PySide6.QtGui import QAction, QUndoStack, QKeySequence

from .model import PuzzlePiece
from .preprocessing import (
    parse_page_range, split_pdf_pages, pdf_page_info, render_pages,
)
from .cache import (
    _cache_dir_for_pdf, _cached_page_path, _cached_autocrop_path,
    _load_cached_page, save_layout, load_layout, load_legends, _images_cache_dir,
    load_georef_method, load_veloroute_article,
)
from .matching import auto_detect_placements, snap_piece_to_neighbors
from .export import (
    export_layered_tiff, export_flattened_tiff, canvas_gcps, export_geotiff,
    georef_transform, write_map_footprint, write_qgis_project, ExportCancelled,
)
from .legend import make_legend_piece, clone_legend_piece
from . import georef
from . import veloroute
from .worker import Worker
from .priority import _set_low_priority
from .widgets import (
    PuzzleScene, PuzzleView, ThumbnailPanel,
    PdfImportDialog, CutToolDialog, GeorefDialog, ExportOptionsDialog,
)
from .undo import (
    TransformCommand, SnapCommand, SnapAllCommand, DeleteCommand, LockCommand,
    CropCommand, AddPieceCommand, GeorefCommand, LegendGroupCommand,
)


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Puzzle Joiner")
        self.resize(1400, 900)
        self.pieces: list = []
        self._input_path: Optional[str] = None
        self._source_files: list = []  # original filenames for display_name logic
        self._work_dir = None
        self._layout_dir: Optional[str] = None
        # One georeference method per document; see `cache.save_layout`.
        self._georef_method = georef.DEFAULT_METHOD
        # Which files the last export wrote, so the next one offers the same.
        self._export_options = None
        # The article the last veloroute import named, offered again next
        # time — saved into `layout.json`, which is per input document, so
        # reopening a plan already knows which article it is the map for.
        self._veloroute_article = ""
        self._thread_pool = QThreadPool.globalInstance()
        self.undo_stack = QUndoStack(self)
        self.undo_stack.indexChanged.connect(self._auto_save_layout)

        self._build_ui()

    def _build_ui(self):
        # Central widget
        central = QWidget()
        self.setCentralWidget(central)
        main_layout = QVBoxLayout(central)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.setSpacing(0)

        # Toolbar
        toolbar = QToolBar("Main Toolbar")
        self.addToolBar(toolbar)

        U = "\u0332"  # combining low line — underlines preceding character

        self.action_open_pdf = QAction(f"O{U}pen PDF", self)
        self.action_open_pdf.setShortcut(QKeySequence("Ctrl+O"))
        self.action_open_pdf.setToolTip("Open PDF (Ctrl+O)")
        self.action_open_pdf.triggered.connect(self.on_open_pdf)
        toolbar.addAction(self.action_open_pdf)

        self.action_open_images = QAction(f"Open I{U}mages", self)
        self.action_open_images.setShortcut(QKeySequence("Ctrl+I"))
        self.action_open_images.setToolTip("Open Images (Ctrl+I)")
        self.action_open_images.triggered.connect(self.on_open_images)
        toolbar.addAction(self.action_open_images)

        toolbar.addSeparator()

        self.action_undo = self.undo_stack.createUndoAction(self, "Undo")
        self.action_undo.setShortcut(QKeySequence.StandardKey.Undo)
        self.action_undo.setToolTip("Undo (Ctrl+Z)")
        toolbar.addAction(self.action_undo)

        self.action_redo = self.undo_stack.createRedoAction(self, "Redo")
        self.action_redo.setShortcut(QKeySequence.StandardKey.Redo)
        self.action_redo.setToolTip("Redo (Ctrl+Y)")
        toolbar.addAction(self.action_redo)

        toolbar.addSeparator()

        self.action_auto_detect = QAction(f"Auto Align A{U}ll", self)
        self.action_auto_detect.setShortcut(QKeySequence("Ctrl+D"))
        self.action_auto_detect.setToolTip("Match and align all pieces (Ctrl+D)")
        self.action_auto_detect.triggered.connect(self.on_auto_detect)
        toolbar.addAction(self.action_auto_detect)

        self.action_snap = QAction(f"S{U}nap", self)
        self.action_snap.setShortcut(QKeySequence("Ctrl+S"))
        self.action_snap.setToolTip("Snap (Ctrl+S)")
        self.action_snap.triggered.connect(self.on_snap)
        toolbar.addAction(self.action_snap)

        toolbar.addSeparator()

        self.action_cut = QAction(f"Crop (X{U})", self)
        self.action_cut.setShortcut(QKeySequence("Ctrl+X"))
        self.action_cut.setToolTip("Crop (Ctrl+X)")
        self.action_cut.triggered.connect(self.on_cut)
        toolbar.addAction(self.action_cut)

        self.action_add_legend = QAction(f"A{U}dd Legend", self)
        self.action_add_legend.setShortcut(QKeySequence("Ctrl+A"))
        self.action_add_legend.setToolTip(
            "Cut a legend out of the selected page (Ctrl+A)")
        self.action_add_legend.triggered.connect(self.on_add_legend)
        toolbar.addAction(self.action_add_legend)

        self.action_georef = QAction(f"G{U}eoreference", self)
        self.action_georef.setShortcut(QKeySequence("Ctrl+G"))
        self.action_georef.setToolTip(
            "Tie the selected page to OpenStreetMap (Ctrl+G)")
        self.action_georef.triggered.connect(self.on_georeference)
        toolbar.addAction(self.action_georef)

        self.action_lock = QAction(f"L{U}ock/Unlock", self)
        self.action_lock.setShortcut(QKeySequence("Ctrl+L"))
        self.action_lock.setToolTip("Lock/Unlock (Ctrl+L)")
        self.action_lock.triggered.connect(self.on_lock_toggle)
        toolbar.addAction(self.action_lock)

        toolbar.addSeparator()

        self.action_export = QAction(f"E{U}xport TIFF", self)
        self.action_export.setShortcut(QKeySequence("Ctrl+E"))
        self.action_export.setToolTip("Export TIFF (Ctrl+E)")
        self.action_export.triggered.connect(self.on_export)
        toolbar.addAction(self.action_export)

        toolbar.addSeparator()

        self.action_fit = QAction(f"F{U}it View", self)
        self.action_fit.setShortcut(QKeySequence("Ctrl+F"))
        self.action_fit.setToolTip("Fit View (Ctrl+F)")
        self.action_fit.triggered.connect(self.on_fit_view)
        toolbar.addAction(self.action_fit)

        action_delete = QAction("Delete", self)
        action_delete.setShortcut(QKeySequence.StandardKey.Delete)
        action_delete.triggered.connect(self._delete_selected_piece)
        self.addAction(action_delete)

        # Thumbnail panel
        self.thumbnail_panel = ThumbnailPanel()
        self.thumbnail_panel.piece_selected.connect(self.on_thumbnail_select)
        self.thumbnail_panel.add_legend_requested.connect(self.add_legend_from_page)
        self.thumbnail_panel.duplicate_requested.connect(self.duplicate_legend)
        self.thumbnail_panel.delete_requested.connect(self.delete_piece)
        self.thumbnail_panel.group_requested.connect(self.group_legends)
        self.thumbnail_panel.ungroup_requested.connect(self.ungroup_legend)
        main_layout.addWidget(self.thumbnail_panel)

        # Canvas
        self.scene = PuzzleScene(undo_stack=self.undo_stack)
        self.scene.selection_changed_signal.connect(self.on_scene_selection_changed)
        self.scene.piece_moved_signal.connect(self._update_snap_enabled)
        self.scene.piece_moved_signal.connect(self.scene.update_scene_rect)
        self.view = PuzzleView(self.scene)
        self.view.select_next.connect(lambda: self._select_adjacent_piece(True))
        self.view.select_prev.connect(lambda: self._select_adjacent_piece(False))
        main_layout.addWidget(self.view, 1)

        # Status bar with embedded progress
        self.status_bar = QStatusBar()
        self.setStatusBar(self.status_bar)
        self._progress_label = QLabel()
        self._progress_bar = QProgressBar()
        self._progress_bar.setRange(0, 100)
        self._progress_bar.setMaximumWidth(200)
        self._progress_label.hide()
        self._progress_bar.hide()
        self._cancel_button = QPushButton("Cancel")
        self._cancel_button.hide()
        self._cancel_button.clicked.connect(self._on_cancel_clicked)
        self._cancel_event = None
        self.status_bar.addPermanentWidget(self._progress_label)
        self.status_bar.addPermanentWidget(self._progress_bar)
        self.status_bar.addPermanentWidget(self._cancel_button)
        self.status_bar.showMessage("Ready. Open a PDF or images to begin.")

    def _run_with_progress(self, title: str, fn, *args, on_done=None,
                           cancel=None, **kwargs):
        """Run fn(*args, **kwargs, progress=Signal) in background with inline progress bar.

        With a `cancel` event, a Cancel button shows beside the bar and sets
        the event. `fn` must check the event and stop by itself.
        """
        self._set_actions_enabled(False)
        self._progress_label.setText(title)
        self._progress_label.show()
        self._progress_bar.setValue(0)
        self._progress_bar.show()
        self._cancel_event = cancel
        self._cancel_button.setEnabled(True)
        self._cancel_button.setVisible(cancel is not None)
        self.status_bar.showMessage("")

        worker = Worker(fn, *args, **kwargs)

        def on_progress(pct, msg):
            self._progress_bar.setValue(pct)
            # After a cancel, the label keeps "Cancelling..." until the
            # work has stopped.
            if cancel is None or not cancel.is_set():
                self._progress_label.setText(msg)

        def _finish():
            self._current_worker = None
            self._cancel_event = None
            self._progress_bar.hide()
            self._progress_label.hide()
            self._cancel_button.hide()
            self._set_actions_enabled(True)

        def on_finished(result):
            _finish()
            if on_done:
                on_done(result)

        def on_error(msg):
            _finish()
            QMessageBox.critical(self, "Error", msg)

        worker.signals.progress.connect(on_progress)
        worker.signals.finished.connect(on_finished)
        worker.signals.error.connect(on_error)

        self._current_worker = worker
        self._thread_pool.start(worker)

    def _on_cancel_clicked(self):
        if self._cancel_event is None:
            return
        self._cancel_event.set()
        self._cancel_button.setEnabled(False)
        self._progress_label.setText("Cancelling...")

    def _set_actions_enabled(self, enabled: bool):
        """Enable/disable toolbar actions and canvas editing during background work."""
        for action in (
            self.action_open_pdf, self.action_open_images,
            self.action_auto_detect, self.action_snap,
            self.action_cut, self.action_lock, self.action_add_legend,
            self.action_export,
        ):
            action.setEnabled(enabled)
        self.scene.editing_enabled = enabled

    # --- PDF / Image loading ---

    def on_open_pdf(self):
        paths, _ = QFileDialog.getOpenFileNames(
            self, "Open PDF", "", "PDF files (*.pdf)"
        )
        if not paths:
            return
        self._open_pdfs(paths)

    def _open_pdfs(self, pdf_paths: list):
        if not pdf_paths:
            return
        pdf_path = pdf_paths[0]
        remaining = pdf_paths[1:]

        if not self._input_path:
            self._input_path = pdf_path

        page_count, page_sizes = pdf_page_info(pdf_path)
        if page_count == 1:
            pages = None
        else:
            dlg = PdfImportDialog(pdf_path, page_count, page_sizes, self)
            if dlg.exec() != QDialog.DialogCode.Accepted:
                self._open_pdfs(remaining)
                return
            pages = dlg.get_pages()
        self._import_pdf(pdf_path, pages, then=remaining)

    def _import_pdf(self, pdf_path: str, pages, then: list = None):
        if self._work_dir is None:
            self._work_dir = tempfile.mkdtemp(prefix="puzzle_joiner_")

        def task(progress):
            progress.emit(2, "Computing cache key...")

            # Determine which pages are requested (1-indexed)
            if pages:
                requested = sorted(pages)
            else:
                page_count, _ = pdf_page_info(pdf_path)
                requested = list(range(1, page_count + 1))

            # Check cache for each requested page
            cached_pages = {}
            uncached_page_nums = []
            for page_num in requested:
                cp = _cached_page_path(cache_dir, page_num)
                if os.path.exists(cp) and os.path.getsize(cp) > 0:
                    cached_pages[page_num] = cp
                else:
                    uncached_page_nums.append(page_num)

            results = []
            total = len(requested)

            # Load cached pages in parallel (compute crop rect on load)
            if cached_pages:
                load_args = [(pn, cached_pages[pn], requested.index(pn))
                             for pn in requested if pn in cached_pages]
                workers = max(1, os.cpu_count() // 2)
                with concurrent.futures.ProcessPoolExecutor(max_workers=workers, initializer=_set_low_priority) as executor:
                    for i, res in enumerate(executor.map(_load_cached_page, load_args)):
                        if res is not None:
                            results.append(res)
                        progress.emit(5 + int(40 * (i + 1) / len(load_args)),
                                      f"Loading cached page {i + 1}/{len(load_args)}...")

            if uncached_page_nums:
                # Split PDF to get per-page PDFs, only for uncached pages
                progress.emit(45, "Splitting PDF...")
                page_pdfs = split_pdf_pages(pdf_path, self._work_dir, set(uncached_page_nums))
                workers = max(1, os.cpu_count() // 2)
                n_uncached = len(page_pdfs)

                # Build args for convert+process workers
                convert_args = []
                for pdf_page_num, pdf_page_path in page_pdfs:
                    idx = requested.index(pdf_page_num)
                    cp = _cached_page_path(cache_dir, pdf_page_num)
                    ac_path = _cached_autocrop_path(cache_dir, pdf_page_num)
                    convert_args.append((pdf_page_path, pdf_page_num, idx, cp, ac_path))

                completed = 0

                def on_result(res):
                    nonlocal completed
                    completed += 1
                    pct = 50 + int(45 * completed / n_uncached)
                    progress.emit(pct, f"Processing page {completed}/{n_uncached}...")
                    if res is not None:
                        results.append(res)

                with concurrent.futures.ProcessPoolExecutor(max_workers=workers, initializer=_set_low_priority) as executor:
                    render_pages(executor, convert_args, workers, on_result)

            # Sort by page index (idx is last element)
            results.sort(key=lambda r: r[-1])
            progress.emit(98, "Done.")
            return (results, requested)

        def on_done(result):
            if result is None:
                return
            results, requested = result
            pdf_stem = os.path.splitext(os.path.basename(pdf_path))[0]
            was_single = len(self._source_files) == 1
            self._source_files.append(pdf_path)
            multi = len(self._source_files) > 1
            # When going from 1→2 source files, add filename prefix to existing pieces
            if was_single and multi:
                self._add_filename_prefix_to_display_names()
            for (path, bgra, crop_rect, idx) in results:
                page_num = requested[idx]
                if multi:
                    dname = f"{pdf_stem} P{page_num}"
                else:
                    dname = f"Page {page_num}"
                self._add_piece_from_array(bgra, path, idx, crop_rect=crop_rect,
                                           display_name=dname, source_file=pdf_path)
            self._layout_dir = cache_dir
            had_layout = self._restore_layout()
            n = len(results)
            name = os.path.basename(pdf_path)
            self.status_bar.showMessage(f"Loaded {n} pages from {name}")
            self.view.fit_all()
            self._select_first_page()
            if then:
                self._open_pdfs(then)
            elif not had_layout and len(self.pieces) >= 2:
                self.on_auto_detect()

        cache_dir = _cache_dir_for_pdf(pdf_path)
        self._run_with_progress("Importing PDF", task, on_done=on_done)

    def on_open_images(self):
        paths, _ = QFileDialog.getOpenFileNames(
            self, "Open Images", "",
            "Images (*.png *.jpg *.jpeg *.tif *.tiff *.bmp *.webp)"
        )
        if not paths:
            return
        if not self._input_path:
            self._input_path = paths[0]
        self._import_images(paths)

    def _import_images(self, paths: list):
        def task(progress):
            result = []
            for idx, path in enumerate(paths):
                pct = int(90 * idx / max(len(paths), 1))
                progress.emit(pct, f"Loading {os.path.basename(path)}...")
                img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
                if img is None:
                    continue
                if img.ndim == 2:
                    img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGRA)
                elif img.shape[2] == 3:
                    img = cv2.cvtColor(img, cv2.COLOR_BGR2BGRA)
                result.append((path, img, idx))
            progress.emit(95, "Done.")
            return result

        def on_done(result):
            if not result:
                return
            was_single = len(self._source_files) == 1
            for (path, bgra, idx) in result:
                if path not in self._source_files:
                    self._source_files.append(path)
                self._add_piece_from_array(bgra, path, idx, source_file=path)
            if was_single and len(self._source_files) > 1:
                self._add_filename_prefix_to_display_names()
            self._layout_dir = _images_cache_dir(paths)
            had_layout = self._restore_layout()
            self.status_bar.showMessage(f"Loaded {len(result)} images")
            self.view.fit_all()
            self._select_first_page()
            if not had_layout and len(self.pieces) >= 2:
                self.on_auto_detect()

        self._run_with_progress("Loading images", task, on_done=on_done)

    def _select_first_page(self):
        """Select the first page once an import finishes.

        An import that lands on nothing selected leaves every page-only action
        reporting "select a page first", which is a poor thing to open on. The
        first page is the one to start from, and legends are skipped — a
        restored layout brings them back alongside the pages.
        """
        for piece in self.pieces:
            if not piece.is_legend:
                self.on_thumbnail_select(piece)
                return

    def _add_piece_from_array(self, bgra: np.ndarray, source_path: str, idx: int,
                              crop_rect: tuple = None, display_name: str = "",
                              source_file: str = ""):
        piece = PuzzlePiece()
        piece.source_path = source_path
        piece.source_file = source_file or source_path
        piece.display_name = display_name or os.path.basename(source_path)
        piece.image = bgra
        piece.layer_index = idx
        piece.crop_rect = crop_rect
        img = piece.get_cropped_image()
        h, w = img.shape[:2]
        # Default position: stacked horizontally
        piece.x = w / 2.0 + idx * (w + 20)
        piece.y = h / 2.0
        piece.rebuild_display_pixmap()
        piece.rebuild_thumbnail()
        self.pieces.append(piece)
        self.scene.add_piece(piece)
        self.thumbnail_panel.add_piece(piece)

    def _add_filename_prefix_to_display_names(self):
        """Prepend filename stem to existing pieces when a second source file is added."""
        for piece in self.pieces:
            stem = os.path.splitext(os.path.basename(piece.source_file))[0]
            m = re.match(r"^Page (\d+)$", piece.display_name)
            if m:
                piece.display_name = f"{stem} P{m.group(1)}"
        self.thumbnail_panel.update_all()

    # --- Auto-detect ---

    def on_auto_detect(self):
        if not self.pieces:
            self.status_bar.showMessage("No pieces loaded.")
            return
        # Legends hold no map content to match on, and the user positioned them
        # by hand, so they are left exactly where they are.
        map_pieces = self._map_pieces()
        if not map_pieces:
            self.status_bar.showMessage("No map pages to align — only legends.")
            return
        n_legends = len(self.pieces) - len(map_pieces)

        def task(progress):
            progress.emit(10, "Computing ORB features...")
            auto_detect_placements(map_pieces)
            progress.emit(90, "Syncing positions...")
            return True

        def on_done(result):
            self._recenter_pieces()
            self.thumbnail_panel.update_all()
            self.view.fit_all()
            self._update_snap_enabled()
            self._auto_save_layout()
            msg = "Auto-alignment complete."
            if n_legends:
                msg += (f" {n_legends} legend{'s' if n_legends > 1 else ''} kept "
                        "in place — reposition if the map moved.")
            self.status_bar.showMessage(msg)

        self._run_with_progress("Aligning all pieces", task, on_done=on_done)

    # --- Snap ---

    def _map_pieces(self) -> list:
        """Pieces that take part in matching — everything but the legends."""
        return [p for p in self.pieces if not p.is_legend]

    def on_snap(self):
        piece = self.scene.get_selected_piece()
        if piece is None:
            self._snap_all()
            return
        if piece.is_legend:
            self.status_bar.showMessage("Legends are placed by hand, not snapped.")
            return
        neighbors = self.scene.get_neighbors(piece)
        if not neighbors:
            self.status_bar.showMessage("No neighbors found for snapping.")
            return

        # Capture before states for all pieces (recursive snap may affect many)
        before = {p: (p.x, p.y, p.rotation_deg, p.scale, p.is_matched, p.is_locked)
                  for p in self.pieces}

        def task(progress):
            progress.emit(10, "Computing features...")

            # Filter out neighbors whose snap is already valid
            need_snap = [n for n in neighbors
                         if not self.scene.is_snap_valid(piece, n)]
            if not need_snap:
                progress.emit(90, "All snaps still valid.")
                return "valid"

            matched, best_nb = snap_piece_to_neighbors(piece, need_snap)
            # Include already-valid neighbors in the matched set
            already_valid = [n for n in neighbors if n not in need_snap]
            all_matched = matched + already_valid
            if not all_matched:
                return None

            ox, oy, orot, oscale = before[piece][:4]
            # Results: list of (piece, snap_pair_neighbors)
            all_results = [(piece, all_matched)]

            # BFS through overlap chain — anchor (best match) stays fixed
            processed = {piece}
            if best_nb:
                processed.add(best_nb)

            # Enqueue non-anchor neighbors of the snapped piece
            queue = []
            for n in neighbors:
                if n not in processed and not n.is_locked:
                    queue.append((n, piece, ox, oy, orot, oscale,
                                 piece.x, piece.y, piece.rotation_deg, piece.scale))
                    processed.add(n)

            step = 0
            while queue:
                step += 1
                (current, anchor,
                 ref_ox, ref_oy, ref_orot, ref_oscale,
                 ref_nx, ref_ny, ref_nrot, ref_nscale) = queue.pop(0)

                progress.emit(10 + min(70, step * 10),
                              f"Snapping chain piece {step}...")

                # Record current's position before moving it
                cur_ox, cur_oy = current.x, current.y
                cur_orot = current.rotation_deg
                cur_oscale = current.scale

                # Find current's neighbors BEFORE applying rigid delta
                cur_neighbors = self.scene.get_neighbors(current)

                # Apply rigid delta from reference piece's movement
                rot_delta = ref_nrot - ref_orot
                scale_ratio = ref_nscale / ref_oscale if abs(ref_oscale) > 1e-9 else 1.0
                dx = current.x - ref_ox
                dy = current.y - ref_oy
                rad = math.radians(rot_delta)
                cos_d = math.cos(rad)
                sin_d = math.sin(rad)
                current.x = ref_nx + scale_ratio * (cos_d * dx - sin_d * dy)
                current.y = ref_ny + scale_ratio * (sin_d * dx + cos_d * dy)
                current.rotation_deg += rot_delta
                current.scale *= scale_ratio

                # Skip ORB computation if snap to anchor is still valid
                if self.scene.is_snap_valid(current, anchor):
                    all_results.append((current, [anchor]))
                else:
                    snap_matched, _ = snap_piece_to_neighbors(current, [anchor])
                    if snap_matched:
                        all_results.append((current, snap_matched))
                    else:
                        all_results.append((current, []))

                # Enqueue current's overlapping neighbors
                for n in cur_neighbors:
                    if n not in processed and not n.is_locked:
                        queue.append((n, current,
                                     cur_ox, cur_oy, cur_orot, cur_oscale,
                                     current.x, current.y,
                                     current.rotation_deg, current.scale))
                        processed.add(n)

            progress.emit(90, "Done.")
            return all_results

        def on_done(results):
            if results == "valid":
                self.status_bar.showMessage("Already snapped — no changes needed.")
                self._update_snap_enabled()
                return
            if results is None:
                self.status_bar.showMessage("Snap found no match.")
                self._update_snap_enabled()
                return

            cmds = []
            for p, matched_nbs in results:
                ox, oy, orot, oscale, omatched, olocked = before[p]
                snap_pairs = [(p, n) for n in matched_nbs]
                cmds.append(SnapCommand(
                    p, ox, oy, orot, oscale, omatched, olocked,
                    p.x, p.y, p.rotation_deg, p.scale, True, olocked,
                    snap_pairs=snap_pairs, scene=self.scene,
                    sync_fn=self._sync_piece,
                ))

            if len(cmds) == 1:
                self.undo_stack.push(cmds[0])
            else:
                self.undo_stack.push(SnapAllCommand(cmds))

            self._recenter_pieces()
            self.thumbnail_panel.update_all()
            n = len(results)
            self.status_bar.showMessage(
                f"Snap successful ({n} piece{'s' if n > 1 else ''}).")
            self._update_snap_enabled()

        self._run_with_progress("Snapping piece", task, on_done=on_done)

    def _snap_all(self):
        # Capture before states for all pieces
        before = {p: (p.x, p.y, p.rotation_deg, p.scale, p.is_matched, p.is_locked)
                  for p in self.pieces}

        def task(progress):
            map_pieces = self._map_pieces()
            total = len(map_pieces)
            results = []  # list of (piece, matched_neighbors)
            for i, piece in enumerate(map_pieces):
                progress.emit(int(90 * i / max(total, 1)), f"Snapping piece {i+1}/{total}...")
                neighbors = self.scene.get_neighbors(piece)
                if neighbors:
                    need_snap = [n for n in neighbors
                                 if not self.scene.is_snap_valid(piece, n)]
                    if not need_snap:
                        continue
                    matched, _ = snap_piece_to_neighbors(piece, need_snap)
                    if matched:
                        already_valid = [n for n in neighbors if n not in need_snap]
                        piece.is_matched = True
                        results.append((piece, matched + already_valid))
            return results

        def on_done(results):
            if results:
                cmds = []
                for p, matched in results:
                    ox, oy, orot, oscale, omatched, olocked = before[p]
                    snap_pairs = [(p, n) for n in matched]
                    cmds.append(SnapCommand(
                        p, ox, oy, orot, oscale, omatched, olocked,
                        p.x, p.y, p.rotation_deg, p.scale, True, olocked,
                        snap_pairs=snap_pairs, scene=self.scene,
                        sync_fn=self._sync_piece,
                    ))
                cmd = SnapAllCommand(cmds)
                self.undo_stack.push(cmd)
            self._recenter_pieces()
            self.thumbnail_panel.update_all()
            self._update_snap_enabled()
            self.status_bar.showMessage("Snap all complete.")

        self._run_with_progress("Snapping all pieces", task, on_done=on_done)

    # --- Cut tool ---

    def on_cut(self):
        piece = self.scene.get_selected_piece()
        if piece is None:
            self.status_bar.showMessage("Select a piece first.")
            return
        old_crop = piece.crop_rect
        old_lasso = piece.lasso_poly
        old_holes = piece.lasso_holes
        dlg = CutToolDialog(piece, self)
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return
        new_crop = dlg.result_crop_rect
        new_lasso = dlg.result_lasso_poly
        new_holes = dlg.result_lasso_holes
        if (old_crop == new_crop and old_lasso == new_lasso
                and old_holes == new_holes):
            return
        new_x, new_y = piece.x, piece.y
        # Adjust position so the same image content stays at the same
        # world coordinates (critical for preserving snap alignment).
        if old_crop != new_crop:
            h, w = piece.image.shape[:2]
            if old_crop:
                ocx, ocy, ocw, och = old_crop
                old_cx = ocx + ocw / 2.0
                old_cy = ocy + och / 2.0
            else:
                old_cx, old_cy = w / 2.0, h / 2.0
            if new_crop:
                ncx, ncy, ncw, nch = new_crop
                new_cx = ncx + ncw / 2.0
                new_cy = ncy + nch / 2.0
            else:
                new_cx, new_cy = w / 2.0, h / 2.0
            dx = new_cx - old_cx
            dy = new_cy - old_cy
            cos_a = math.cos(math.radians(piece.rotation_deg))
            sin_a = math.sin(math.radians(piece.rotation_deg))
            new_x += piece.scale * (cos_a * dx - sin_a * dy)
            new_y += piece.scale * (sin_a * dx + cos_a * dy)
        self.undo_stack.push(CropCommand(
            piece, old_crop, old_lasso, piece.x, piece.y,
            new_crop, new_lasso, new_x, new_y,
            sync_fn=self._sync_cropped_piece,
            old_holes=old_holes, new_holes=new_holes,
        ))
        self.status_bar.showMessage("Crop applied.")

    def _sync_cropped_piece(self, piece):
        """Refresh everything that caches a piece's cropped pixels."""
        item = self.scene.piece_items.get(piece)
        if item:
            item.rebuild_pixmap()
        else:
            piece.rebuild_display_pixmap()
        piece.rebuild_thumbnail()
        self.thumbnail_panel.update_piece(piece)
        self._auto_save_layout()

    # --- Georeferencing ---

    def on_georeference(self):
        if not georef.available():
            self.status_bar.showMessage(
                "Georeferencing needs QGIS; no QGIS Python bindings were found.")
            return
        piece = self.scene.get_selected_piece()
        if piece is None:
            self.status_bar.showMessage("Select the page to georeference.")
            return
        if piece.is_legend:
            self.status_bar.showMessage("Legends carry no geography — pick a page.")
            return
        georef.initialize()
        dlg = GeorefDialog(piece, self._map_pieces(), self._georef_method, self)
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return
        if dlg.result_method != self._georef_method:
            self._georef_method = dlg.result_method
            self._auto_save_layout()
        if list(dlg.result_gcps) == list(piece.gcps):
            return
        # No sync_fn: control points change nothing that is drawn on the canvas,
        # and the undo stack already triggers the layout save.
        self.undo_stack.push(GeorefCommand(piece, piece.gcps, dlg.result_gcps))
        count = len(dlg.result_gcps)
        self.status_bar.showMessage(
            f"{count} control point{'' if count == 1 else 's'} on "
            f"{piece.display_name or os.path.basename(piece.source_path)}.")

    # --- Legends ---

    def on_add_legend(self):
        piece = self.scene.get_selected_piece()
        if piece is None:
            self.status_bar.showMessage("Select the page to take a legend from.")
            return
        if piece.is_legend:
            self.status_bar.showMessage(
                "Legends are cut from pages — select a page instead.")
            return
        self.add_legend_from_page(piece)

    def add_legend_from_page(self, page: PuzzlePiece):
        """Cut a legend out of `page` using the region the user draws."""
        dlg = CutToolDialog(page, self, mode="legend")
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return
        if dlg.result_crop_rect is None:
            return
        legend = make_legend_piece(
            page, dlg.result_crop_rect, dlg.result_lasso_poly,
            lasso_holes=dlg.result_lasso_holes,
            instance=self._next_legend_instance(),
            display_name=self._legend_display_name(page),
        )
        self._install_legend(legend, "Legend added.")

    def duplicate_legend(self, legend: PuzzlePiece):
        """Duplicate a legend, or its whole group when it belongs to one.

        A group is duplicated as a group: every member is offset by the same
        amount, so the copies keep the arrangement the originals have, and they
        get a group of their own — sharing the originals' group would mean
        dragging the copy moved the originals too.
        """
        if not legend.is_legend:
            return
        members = self._group_members(legend)
        group = self._next_legend_group() if legend.legend_group else 0
        clones = []
        for member in members:
            instance = self._next_legend_instance() + len(clones)
            name = re.sub(r" #\d+$", "", member.display_name)
            clone = clone_legend_piece(member, instance, f"{name} #{instance}")
            clone.legend_group = group
            clones.append(clone)
        # One offset for the lot, taken from the legend that was clicked, so the
        # copies sit together rather than each by its own member.
        dx = clones[members.index(legend)].x - legend.x
        dy = clones[members.index(legend)].y - legend.y
        for member, clone in zip(members, clones):
            clone.x, clone.y = member.x + dx, member.y + dy
        self._install_legends(
            clones,
            "Legend duplicated." if len(clones) == 1
            else f"Legend group duplicated ({len(clones)} legends).",
            select=clones[members.index(legend)])

    def _group_members(self, legend: PuzzlePiece) -> list:
        """The legends that move with `legend` — itself alone when ungrouped."""
        if not legend.legend_group:
            return [legend]
        return [p for p in self.pieces
                if p.is_legend and p.legend_group == legend.legend_group]

    def _next_legend_group(self) -> int:
        used = [p.legend_group for p in self.pieces if p.is_legend]
        return max(used, default=0) + 1

    def group_legends(self, legend: PuzzlePiece, other: PuzzlePiece):
        """Put two legends, and anything already grouped with either, in one group."""
        if not (legend.is_legend and other.is_legend) or legend is other:
            return
        members = self._group_members(legend) + self._group_members(other)
        group = self._next_legend_group()
        self.undo_stack.push(LegendGroupCommand(
            {p: group for p in members}, sync_fn=self._sync_grouped_legend))
        self.status_bar.showMessage(
            f"{len(members)} legends grouped as G{group}.")

    def ungroup_legend(self, legend: PuzzlePiece):
        if not legend.is_legend or not legend.legend_group:
            return
        members = self._group_members(legend)
        self.undo_stack.push(LegendGroupCommand(
            {p: 0 for p in members}, sync_fn=self._sync_grouped_legend,
            description="Ungroup Legends"))
        self.status_bar.showMessage(f"{len(members)} legends ungrouped.")

    def _sync_grouped_legend(self, piece):
        self.thumbnail_panel.update_piece(piece)
        self._auto_save_layout()

    def delete_piece(self, piece: PuzzlePiece):
        """Delete a piece chosen from the thumbnail panel rather than the canvas."""
        self.on_thumbnail_select(piece)
        self._delete_selected_piece()

    def _next_legend_instance(self) -> int:
        """Instance numbers are never reused, so layout keys stay unambiguous."""
        used = [p.legend_instance for p in self.pieces if p.is_legend]
        return max(used, default=0) + 1

    def _legend_display_name(self, page: PuzzlePiece) -> str:
        base = page.display_name or os.path.basename(page.source_path)
        return f"Legend {base}"

    def _install_legend(self, legend: PuzzlePiece, message: str):
        self._install_legends([legend], message)

    def _install_legends(self, legends: list, message: str, select=None):
        """Add legends as one undo step, so a duplicated group undoes as one."""
        for legend in legends:
            legend.rebuild_display_pixmap()
            legend.rebuild_thumbnail()
        macro = len(legends) > 1
        if macro:
            self.undo_stack.beginMacro(f"Add {len(legends)} Legends")
        for legend in legends:
            self.undo_stack.push(AddPieceCommand(
                legend, self.pieces, self.scene, self.thumbnail_panel,
                post_fn=self._auto_save_layout,
            ))
        if macro:
            self.undo_stack.endMacro()
        self.on_thumbnail_select(select or legends[0])
        self.status_bar.showMessage(message)

    # --- Lock/Unlock ---

    def on_lock_toggle(self):
        piece = self.scene.get_selected_piece()
        if piece is None:
            self.status_bar.showMessage("Select a piece first.")
            return
        if piece.is_legend:
            # Locking only ever meant "drag with the other locked pages", which
            # a legend is deliberately kept out of. Grouping is its equivalent,
            # and it needs a second legend named, so it lives in the menu.
            self.status_bar.showMessage(
                "Legends group rather than lock — right-click one in the "
                "thumbnail strip and pick Group With.")
            return
        cmd = LockCommand(piece, sync_fn=self._sync_piece)
        self.undo_stack.push(cmd)
        state = "locked" if piece.is_locked else "unlocked"
        self.status_bar.showMessage(f"Piece {state}.")

    def _delete_selected_piece(self):
        piece = self.scene.get_selected_piece()
        if piece is None:
            return
        piece_index = self.pieces.index(piece)
        snap_pairs = [(a, b) for a, b in self.scene.snap_pairs
                       if a is piece or b is piece]
        pid = id(piece)
        snap_transforms = {k: v for k, v in self.scene.snap_transforms.items()
                           if pid in k}
        def post_delete():
            self._update_snap_enabled()
            self._auto_save_layout()
        cmd = DeleteCommand(piece, piece_index, self.pieces, self.scene,
                            self.thumbnail_panel, snap_pairs, snap_transforms,
                            post_fn=post_delete)
        self.undo_stack.push(cmd)
        self.status_bar.showMessage("Piece deleted.")

    def _sync_piece(self, piece):
        """Sync piece visuals after undo/redo."""
        item = self.scene.piece_items.get(piece)
        if item:
            item.sync_from_piece()
        self.thumbnail_panel.update_piece(piece)
        self._update_snap_enabled()

    # --- Export ---

    def on_export(self):
        if not self.pieces:
            return
        gcps = canvas_gcps(self.pieces) if georef.available() else []
        method = self._georef_method
        can_warp = False
        if gcps:
            # Starting QGIS here also settles whether the points can be fitted
            # at all — too few of them, or all in one spot, and there is no
            # transform. Offering a file that cannot be written would mean an
            # export that quietly produces nothing.
            georef.initialize()
            can_warp = georef_transform(gcps, method) is not None

        # What to write is asked before where to put it, so backing out of the
        # choice costs nothing and the file dialog is the last step.
        dlg = ExportOptionsDialog(can_warp, self._export_options, self,
                                  can_veloroute=veloroute.available(),
                                  article=self._veloroute_article)
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return
        options = self._export_options = dlg.result_options
        article = dlg.result_veloroute
        overwrite = dlg.result_veloroute_overwrite
        if article:
            self._veloroute_article = article
            self._auto_save_layout()
            if not self._confirm_veloroute_build_is_free():
                return

        src = self._input_path or self.pieces[0].source_path
        default_name = os.path.splitext(src)[0] + ".tif"
        if any(options.values()):
            path, _ = QFileDialog.getSaveFileName(
                self, "Export TIFF", default_name, "TIFF (*.tif *.tiff)"
            )
            if not path:
                return
        else:
            # Nothing is being kept — the import is the whole export — so there
            # is nothing to ask about, and the names come off the input.
            path = default_name

        base, ext = os.path.splitext(path)
        layered_path = f"{base}_layered{ext}"
        flat_path = f"{base}_flat{ext}"
        uncropped_path = f"{base}_uncropped_flat{ext}"
        # The import reads the georeferenced file, which it can do without that
        # file being kept: unasked for, it is written somewhere temporary and
        # deleted once the task has had it. A real plan's raster is hundreds of
        # megabytes, so this is worth the directory.
        scratch = (tempfile.mkdtemp(prefix="puzzle-joiner-export-")
                   if article and not options["warp"] else None)
        warp_base = (os.path.join(scratch, os.path.basename(base)) if scratch
                     else base)
        warped_path = f"{warp_base}_warped{ext}"
        # Beside the raster, because the import task resolves the
        # layer source against the project's own directory.
        project_path = f"{warp_base}_warped.qgs"
        footprint_path = f"{warp_base}_warped.geojson"

        # Set by the Cancel button. Each TIFF write checks it per tile, and the
        # veloroute import stops its task on it. The file being written is
        # removed; files already finished are kept and reported.
        cancel = threading.Event()

        def task(progress):
            written = []
            imported = None     # (ok, output), or None when not asked for
            # Each export streams a canvas-sized band at a time and sizes that
            # band to the free memory, so they run one after another rather
            # than at once — two in flight would each believe they had the RAM
            # the other was using.
            try:
                if options["flat"]:
                    progress.emit(5, "Exporting flattened TIFF...")
                    export_flattened_tiff(self.pieces, flat_path, cancel=cancel)
                    written.append(flat_path)
                if options["uncropped"]:
                    progress.emit(30, "Exporting uncropped flattened TIFF...")
                    export_flattened_tiff(self.pieces, uncropped_path,
                                          uncropped=True, cancel=cancel)
                    written.append(uncropped_path)
                if options["layered"]:
                    progress.emit(50, "Exporting layered TIFF...")
                    export_layered_tiff(self.pieces, layered_path, cancel=cancel)
                    written.append(layered_path)
                if options["warp"] or article:
                    # Only the files that were asked for are reported as
                    # written; the scratch ones are gone by the time anyone
                    # reads the list.
                    keep = written.append if options["warp"] else lambda _path: None
                    progress.emit(70, "Exporting georeferenced TIFF...")
                    if export_geotiff(self.pieces, warped_path, gcps, method,
                                      cancel=cancel):
                        keep(warped_path)
                        progress.emit(90, "Writing map footprint...")
                        # Legends sit beside the map; only the export knows
                        # which pieces they are, so it states the footprint
                        # rather than leaving it to be read off the pixels.
                        if write_map_footprint(footprint_path, self.pieces,
                                               gcps, method):
                            keep(footprint_path)
                        progress.emit(93, "Writing QGIS project...")
                        if write_qgis_project(project_path, warped_path,
                                              footprint_path):
                            keep(project_path)
                            if article:
                                if cancel.is_set():
                                    raise ExportCancelled()
                                # On this thread, after the files are on disk:
                                # the task reads the project and takes minutes.
                                progress.emit(96, "Importing into veloroute...")
                                # Its own output is the only sign of life over
                                # a docker build and every zoom level, so each
                                # line goes to the progress label as it lands.
                                imported = veloroute.run_import(
                                    project_path, article, overwrite=overwrite,
                                    on_line=lambda line: progress.emit(
                                        96, f"veloroute: {line[:160]}"),
                                    cancel=cancel)
                                if cancel.is_set():
                                    raise ExportCancelled()
            except ExportCancelled:
                return tuple(written), None, True
            finally:
                if scratch:
                    shutil.rmtree(scratch, ignore_errors=True)
            progress.emit(98, "Done.")
            return tuple(written), imported, False

        def on_done(result):
            paths, imported, cancelled = result
            parts = ["Export cancelled."] if cancelled else []
            if paths:
                parts.append("Exported: " + ", ".join(paths))
            if imported is not None:
                ok, output = imported
                parts.append(f"Imported into veloroute as {article}." if ok
                             else "veloroute import failed.")
                if not ok:
                    QMessageBox.warning(
                        self, "veloroute import failed",
                        output or "the task produced no output")
            # An export that writes nothing used to report an empty list, which
            # reads as success. Say so instead.
            self.status_bar.showMessage(
                " ".join(parts) if parts else "Nothing was exported.")

        self._run_with_progress("Exporting", task, on_done=on_done,
                                cancel=cancel)

    # --- Fit View ---

    def on_fit_view(self):
        self.view.fit_all()

    # --- Selection sync ---

    def _confirm_veloroute_build_is_free(self) -> bool:
        """Ask before running mix against a checkout something else is using.

        Two mix processes share one `_build` and corrupt each other's
        artifacts, which is worth asking about before an export rather than
        discovering afterwards. Only a question: the check cannot see a dev
        server started from elsewhere, so it must not be the last word.
        """
        if not veloroute.dev_server_running():
            return True
        answer = QMessageBox.warning(
            self, "veloroute is busy",
            "Something is already running in the veloroute checkout — a dev "
            "server, most likely.\n\nTwo mix processes share one build "
            "directory and corrupt each other. Stop it first, then export "
            "again.",
            QMessageBox.StandardButton.Cancel | QMessageBox.StandardButton.Ignore,
            QMessageBox.StandardButton.Cancel)
        return answer == QMessageBox.StandardButton.Ignore

    def _update_snap_enabled(self):
        piece = self.scene.get_selected_piece()
        if piece is None:
            self.action_snap.setEnabled(False)
        else:
            self.action_snap.setEnabled(bool(self.scene.get_neighbors(piece)))
        self._update_page_actions(piece)

    def _update_page_actions(self, piece):
        """Grey out the page-only actions while a legend is selected.

        Both refuse a legend anyway — a legend is cut from a page, and carries
        no geography — so the button says as much before it is pressed.
        """
        is_legend = piece is not None and piece.is_legend
        self.action_add_legend.setEnabled(not is_legend)
        self.action_georef.setEnabled(not is_legend)

    def on_scene_selection_changed(self, piece):
        self.thumbnail_panel.select_piece(piece)
        self._update_snap_enabled()

    def on_thumbnail_select(self, piece: PuzzlePiece):
        # Clear current selection
        self.scene.clearSelection()
        item = self.scene.piece_items.get(piece)
        if item:
            item.setSelected(True)
            bb = piece.get_bounding_box()
            viewport_rect = self.view.mapToScene(self.view.viewport().rect()).boundingRect()
            if not viewport_rect.intersects(bb):
                self.view.smoothCenterOn(bb.center().x(), bb.center().y())
        self.thumbnail_panel.select_piece(piece)
        self._update_snap_enabled()

    def _select_adjacent_piece(self, forward: bool):
        if not self.pieces:
            return
        current = self.scene.get_selected_piece()
        if current is None:
            idx = 0 if forward else len(self.pieces) - 1
        else:
            try:
                cur_idx = self.pieces.index(current)
            except ValueError:
                cur_idx = 0
            idx = (cur_idx + (1 if forward else -1)) % len(self.pieces)
        self.on_thumbnail_select(self.pieces[idx])

    # --- Auto-save / restore layout ---

    def _recenter_pieces(self):
        """Shift all pieces so their centroid is at (0,0) to avoid float32 precision issues in Qt."""
        if not self.pieces:
            return
        cx = sum(p.x for p in self.pieces) / len(self.pieces)
        cy = sum(p.y for p in self.pieces) / len(self.pieces)
        if abs(cx) >= 1 or abs(cy) >= 1:
            for p in self.pieces:
                p.x -= cx
                p.y -= cy
        self.scene.sync_all_from_pieces()

    def _auto_save_layout(self):
        if self._layout_dir and self.pieces:
            save_layout(self._layout_dir, self.pieces, self.scene.snap_pairs,
                        self._georef_method, self._veloroute_article)

    def _restore_layout(self) -> bool:
        """Restore piece positions and snap pairs from cache. Returns True if applied."""
        self._restore_legends()
        self._georef_method = (load_georef_method(self._layout_dir)
                               or georef.DEFAULT_METHOD)
        self._veloroute_article = (load_veloroute_article(self._layout_dir)
                                   or self._veloroute_article)
        applied, raw_pairs = load_layout(self._layout_dir, self.pieces)
        if applied:
            for piece in self.pieces:
                piece.rebuild_display_pixmap()
                piece.rebuild_thumbnail()
            self._recenter_pieces()
            self.thumbnail_panel.update_all()
            # Restore snap pairs
            by_source = {p.layout_key(): p for p in self.pieces}
            for a_name, b_name in raw_pairs:
                a = by_source.get(a_name)
                b = by_source.get(b_name)
                if a and b:
                    self.scene.add_snap_pair(a, b)
        return applied

    def _restore_legends(self):
        """Re-cut the saved legends, so the layout pass has something to place.

        A legend whose page is not loaded is skipped rather than guessed at —
        that happens when the layout was saved alongside a second input file.
        """
        by_key = {p.layout_key(): p for p in self.pieces}
        for definition in load_legends(self._layout_dir):
            source = by_key.get(definition.get("source_key"))
            if source is None:
                continue
            instance = definition.get("instance", self._next_legend_instance())
            if any(p.is_legend and p.legend_instance == instance
                   and p.legend_source_key == definition.get("source_key")
                   for p in self.pieces):
                continue  # already restored
            legend = make_legend_piece(
                source, definition["rect"], None, instance=instance,
                display_name=definition.get("display_name", ""),
            )
            legend.legend_group = definition.get("group", 0)
            legend.rebuild_display_pixmap()
            legend.rebuild_thumbnail()
            self.pieces.append(legend)
            self.scene.add_piece(legend)
            self.thumbnail_panel.add_piece(legend)
