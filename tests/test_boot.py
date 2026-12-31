"""Smoke test: verify the app can construct its main window without crashing."""

import os
os.environ["QT_QPA_PLATFORM"] = "offscreen"

import sys
import numpy as np
import pytest
from PySide6.QtCore import QThreadPool
from PySide6.QtWidgets import QApplication
from puzzle_joiner.main_window import MainWindow
from puzzle_joiner.model import PuzzlePiece
from puzzle_joiner.__main__ import _check_external_dependencies


def test_main_window_boots():
    app = QApplication.instance() or QApplication(sys.argv)
    window = MainWindow()
    assert window.windowTitle() == "Puzzle Joiner"
    assert window.pieces == []
    window.close()


def test_check_deps_passes_when_all_present():
    # On a dev machine with all deps installed, should return None
    result = _check_external_dependencies()
    assert result is None


def test_recenter_syncs_scene_when_already_centered():
    """Layout restore must sync scene items even when centroid is near zero."""
    app = QApplication.instance() or QApplication(sys.argv)
    window = MainWindow()

    # Create two pieces whose positions average to (0, 0)
    for i, (x, y, rot) in enumerate([(-100, -50, 30), (100, 50, -30)]):
        p = PuzzlePiece()
        p.source_path = f"/tmp/page_{i}.png"
        p.image = np.zeros((100, 100, 4), dtype=np.uint8)
        p.x = x
        p.y = y
        p.rotation_deg = rot
        p.rebuild_display_pixmap()
        p.rebuild_thumbnail()
        window.pieces.append(p)
        window.scene.add_piece(p)

    # Simulate load_layout updating model to new (still centered) positions
    window.pieces[0].x = -500.0
    window.pieces[0].y = -300.0
    window.pieces[0].rotation_deg = 45.0
    window.pieces[1].x = 500.0
    window.pieces[1].y = 300.0
    window.pieces[1].rotation_deg = -45.0

    # Centroid is (0, 0), so the early-return bug would skip syncing
    window._recenter_pieces()

    item0 = window.scene.piece_items[window.pieces[0]]
    item1 = window.scene.piece_items[window.pieces[1]]
    assert item0.rotation() == 45.0
    assert item1.rotation() == -45.0
    window.close()


def _window_with_page(tmp_path):
    """A window holding one page, with layout autosave pointed at tmp_path."""
    QApplication.instance() or QApplication(sys.argv)
    window = MainWindow()
    page = PuzzlePiece()
    page.source_path = "/tmp/page_0001.png"
    page.display_name = "Page 1"
    rng = np.random.default_rng(3)
    page.image = rng.integers(0, 256, (300, 400, 4), dtype=np.uint8)
    page.image[:, :, 3] = 255
    page.crop_rect = (0, 0, 200, 300)
    page.x, page.y = 100, 150
    page.rebuild_display_pixmap()
    page.rebuild_thumbnail()
    window.pieces.append(page)
    window.scene.add_piece(page)
    window.thumbnail_panel.add_piece(page)
    window._layout_dir = str(tmp_path)
    return window, page


def _stub_legend_dialog(monkeypatch, rect, lasso=None, holes=None):
    """Make the cut dialog accept immediately with a fixed region."""
    from PySide6.QtWidgets import QDialog

    class FakeDialog:
        def __init__(self, piece, parent=None, mode="crop"):
            assert mode == "legend"
            self.result_crop_rect = rect
            self.result_lasso_poly = lasso
            self.result_lasso_holes = holes

        def exec(self):
            return QDialog.DialogCode.Accepted

    monkeypatch.setattr("puzzle_joiner.main_window.CutToolDialog", FakeDialog)


def test_adding_a_legend_is_undoable(tmp_path, monkeypatch):
    window, page = _window_with_page(tmp_path)
    _stub_legend_dialog(monkeypatch, (300, 20, 80, 60))

    window.add_legend_from_page(page)
    assert len(window.pieces) == 2
    legend = window.pieces[1]
    assert legend.is_legend
    assert legend.layout_key() == "page_0001.png#legend1"
    assert legend in window.scene.piece_items
    assert legend in window.thumbnail_panel.thumb_widgets

    window.undo_stack.undo()
    assert window.pieces == [page]
    assert legend not in window.scene.piece_items
    assert legend not in window.thumbnail_panel.thumb_widgets

    window.undo_stack.redo()
    assert window.pieces[1] is legend
    window.close()


def test_duplicating_a_legend_gets_a_fresh_instance(tmp_path, monkeypatch):
    window, page = _window_with_page(tmp_path)
    _stub_legend_dialog(monkeypatch, (300, 20, 80, 60))
    window.add_legend_from_page(page)
    window.duplicate_legend(window.pieces[1])

    first, second = window.pieces[1], window.pieces[2]
    assert second.is_legend
    assert first.layout_key() != second.layout_key()
    assert second.legend_rect == first.legend_rect
    window.close()


def test_legends_survive_a_layout_round_trip(tmp_path, monkeypatch):
    window, page = _window_with_page(tmp_path)
    _stub_legend_dialog(monkeypatch, (300, 20, 80, 60))
    window.add_legend_from_page(page)
    legend = window.pieces[1]
    legend.x, legend.y = 777.0, -888.0
    legend.rotation_deg = 31.0
    window._auto_save_layout()
    window.close()

    # A fresh session loading the same page must rebuild the legend.
    reopened, _ = _window_with_page(tmp_path)
    assert reopened._restore_layout()
    assert len(reopened.pieces) == 2
    restored = reopened.pieces[1]
    assert restored.is_legend
    assert restored.legend_rect == (300, 20, 80, 60)
    # Positions come back relative to the centroid recentring.
    assert restored.rotation_deg == 31.0
    assert restored.image.shape == (60, 80, 4)
    reopened.close()


def test_restoring_twice_does_not_duplicate_legends(tmp_path, monkeypatch):
    window, page = _window_with_page(tmp_path)
    _stub_legend_dialog(monkeypatch, (300, 20, 80, 60))
    window.add_legend_from_page(page)
    window._auto_save_layout()
    window._restore_layout()
    window._restore_layout()
    assert sum(1 for p in window.pieces if p.is_legend) == 1
    window.close()


def test_auto_align_leaves_legends_alone(tmp_path, monkeypatch):
    window, page = _window_with_page(tmp_path)
    _stub_legend_dialog(monkeypatch, (300, 20, 80, 60))
    window.add_legend_from_page(page)
    legend = window.pieces[1]
    legend.x, legend.y = 900.0, 50.0
    offset = (legend.x - page.x, legend.y - page.y)

    seen = {}

    def fake_detect(pieces):
        seen["pieces"] = list(pieces)

    monkeypatch.setattr("puzzle_joiner.main_window.auto_detect_placements",
                        fake_detect)
    window.on_auto_detect()
    # The alignment runs on the thread pool; wait for it before reading back.
    assert QThreadPool.globalInstance().waitForDone(10000)
    QApplication.processEvents()
    assert seen.get("pieces") == [page], "legends must be kept out of matching"
    # Measured against the page: the pass recentres the whole assembly on the
    # origin, so what must not change is where the legend sits on the map.
    assert (legend.x - page.x, legend.y - page.y) == offset
    window.close()


def test_check_deps_reports_missing(monkeypatch):
    original_which = os.path.exists.__class__  # unused, just for clarity
    import shutil
    real_which = shutil.which

    def fake_which(name):
        if name in ("pdfseparate", "convert"):
            return None
        return real_which(name)

    monkeypatch.setattr("shutil.which", fake_which)
    result = _check_external_dependencies()
    assert result is not None
    assert "poppler-utils" in result
    assert "imagemagick" in result
    assert "sudo apt-get install" in result
    assert "pdfseparate" in result
    assert "convert" in result


def test_page_actions_are_refused_while_a_legend_is_selected(tmp_path, monkeypatch):
    window, page = _window_with_page(tmp_path)
    _stub_legend_dialog(monkeypatch, (300, 20, 80, 60))
    window.add_legend_from_page(page)
    legend = window.pieces[1]

    window.on_thumbnail_select(legend)
    assert not window.action_add_legend.isEnabled()
    assert not window.action_georef.isEnabled()

    window.on_thumbnail_select(page)
    assert window.action_add_legend.isEnabled()
    assert window.action_georef.isEnabled()
    window.close()


def _two_legends(tmp_path, monkeypatch):
    window, page = _window_with_page(tmp_path)
    _stub_legend_dialog(monkeypatch, (300, 20, 80, 60))
    window.add_legend_from_page(page)
    window.add_legend_from_page(page)
    first, second = window.pieces[1], window.pieces[2]
    first.x, first.y = 1000.0, 100.0
    second.x, second.y = 1000.0, 200.0
    return window, page, first, second


class TestLegendGroups:
    """Grouped legends move and duplicate together."""

    def test_locking_a_legend_is_refused(self, tmp_path, monkeypatch):
        """It would do nothing at all, so it says what to use instead."""
        window, _page, first, _second = _two_legends(tmp_path, monkeypatch)
        window.on_thumbnail_select(first)
        window.on_lock_toggle()
        assert not first.is_locked
        assert "Group With" in window.status_bar.currentMessage()
        window.close()

    def test_grouping_puts_both_in_one_group(self, tmp_path, monkeypatch):
        window, _page, first, second = _two_legends(tmp_path, monkeypatch)
        window.group_legends(first, second)
        assert first.legend_group == second.legend_group != 0
        window.close()

    def test_grouping_is_undoable(self, tmp_path, monkeypatch):
        window, _page, first, second = _two_legends(tmp_path, monkeypatch)
        window.group_legends(first, second)
        window.undo_stack.undo()
        assert (first.legend_group, second.legend_group) == (0, 0)
        window.undo_stack.redo()
        assert first.legend_group == second.legend_group != 0
        window.close()

    def test_a_group_drags_as_one(self, tmp_path, monkeypatch):
        window, page, first, second = _two_legends(tmp_path, monkeypatch)
        assert window.scene.get_drag_group(first) == [first]
        window.group_legends(first, second)
        group = window.scene.get_drag_group(first)
        assert set(group) == {first, second}
        assert page not in group, "a legend never drags the map"
        window.close()

    def test_a_locked_page_does_not_drag_a_grouped_legend(self, tmp_path,
                                                          monkeypatch):
        window, page, first, second = _two_legends(tmp_path, monkeypatch)
        window.group_legends(first, second)
        page.is_locked = True
        first.is_locked = True
        assert window.scene.get_drag_group(page) == [page]
        window.close()

    def test_ungrouping_clears_every_member(self, tmp_path, monkeypatch):
        window, _page, first, second = _two_legends(tmp_path, monkeypatch)
        window.group_legends(first, second)
        window.ungroup_legend(second)
        assert (first.legend_group, second.legend_group) == (0, 0)
        window.close()

    def test_grouping_merges_existing_groups(self, tmp_path, monkeypatch):
        window, page, first, second = _two_legends(tmp_path, monkeypatch)
        window.add_legend_from_page(page)
        third = window.pieces[3]
        window.group_legends(first, second)
        window.group_legends(second, third)
        assert first.legend_group == second.legend_group == third.legend_group
        window.close()

    def test_duplicating_a_group_copies_every_member(self, tmp_path, monkeypatch):
        window, _page, first, second = _two_legends(tmp_path, monkeypatch)
        window.group_legends(first, second)
        window.duplicate_legend(first)
        legends = [p for p in window.pieces if p.is_legend]
        assert len(legends) == 4
        window.close()

    def test_the_copies_keep_the_arrangement(self, tmp_path, monkeypatch):
        window, _page, first, second = _two_legends(tmp_path, monkeypatch)
        window.group_legends(first, second)
        window.duplicate_legend(first)
        clones = [p for p in window.pieces if p.is_legend
                  and p not in (first, second)]
        offsets = {(c.x - o.x, c.y - o.y)
                   for c, o in zip(clones, (first, second))}
        assert len(offsets) == 1, "every member must move by the same amount"
        window.close()

    def test_the_copies_form_their_own_group(self, tmp_path, monkeypatch):
        """Sharing the originals' group would drag them along with the copy."""
        window, _page, first, second = _two_legends(tmp_path, monkeypatch)
        window.group_legends(first, second)
        window.duplicate_legend(first)
        clones = [p for p in window.pieces if p.is_legend
                  and p not in (first, second)]
        assert clones[0].legend_group == clones[1].legend_group
        assert clones[0].legend_group != first.legend_group
        window.close()

    def test_duplicating_a_group_undoes_as_one_step(self, tmp_path, monkeypatch):
        window, _page, first, second = _two_legends(tmp_path, monkeypatch)
        window.group_legends(first, second)
        before = window.undo_stack.count()
        window.duplicate_legend(first)
        assert window.undo_stack.count() == before + 1
        window.undo_stack.undo()
        assert sum(1 for p in window.pieces if p.is_legend) == 2
        window.close()

    def test_an_ungrouped_legend_duplicates_alone(self, tmp_path, monkeypatch):
        window, _page, first, _second = _two_legends(tmp_path, monkeypatch)
        window.duplicate_legend(first)
        assert sum(1 for p in window.pieces if p.is_legend) == 3
        assert all(p.legend_group == 0 for p in window.pieces if p.is_legend)
        window.close()

    def test_a_group_survives_a_reload(self, tmp_path, monkeypatch):
        window, _page, first, second = _two_legends(tmp_path, monkeypatch)
        window.group_legends(first, second)
        group = first.legend_group
        window._auto_save_layout()

        reloaded, _page2 = _window_with_page(tmp_path)
        reloaded._restore_layout()
        legends = [p for p in reloaded.pieces if p.is_legend]
        assert len(legends) == 2
        assert all(p.legend_group == group for p in legends)
        window.close()
        reloaded.close()


class TestFirstPageSelection:
    """An import that selects nothing opens on every page action refusing."""

    def test_the_first_page_is_selected(self, tmp_path):
        window, page = _window_with_page(tmp_path)
        window.scene.clearSelection()
        window._select_first_page()
        assert window.scene.get_selected_piece() is page
        window.close()

    def test_a_legend_is_never_the_one_picked(self, tmp_path, monkeypatch):
        window, page = _window_with_page(tmp_path)
        _stub_legend_dialog(monkeypatch, (300, 20, 80, 60))
        window.add_legend_from_page(page)
        window.scene.clearSelection()
        window._select_first_page()
        assert window.scene.get_selected_piece() is page
        window.close()

    def test_an_empty_window_is_survived(self, tmp_path):
        QApplication.instance() or QApplication(sys.argv)
        window = MainWindow()
        window._select_first_page()
        assert window.scene.get_selected_piece() is None
        window.close()


def test_the_article_is_remembered_across_a_reload(tmp_path):
    window, _page = _window_with_page(tmp_path)
    window._veloroute_article = "2023-10-28-eppendorfer-marktplatz"
    window._auto_save_layout()
    window.close()

    reloaded, _page2 = _window_with_page(tmp_path)
    reloaded._restore_layout()
    assert reloaded._veloroute_article == "2023-10-28-eppendorfer-marktplatz"
    reloaded.close()


class TestLegendRotationSnap:
    """A legend reads properly at a right angle, so it is magnetic about them."""

    def _snap(self, piece, start, delta):
        from puzzle_joiner.widgets import _snapped_rotation_delta
        return _snapped_rotation_delta(piece, start, delta)

    def _legend(self):
        piece = PuzzlePiece()
        piece.is_legend = True
        return piece

    def test_a_near_right_angle_lands_on_it(self):
        assert self._snap(self._legend(), 0.0, 87.0) == pytest.approx(90.0)

    def test_zero_is_one_of_them(self):
        assert self._snap(self._legend(), 0.0, -3.0) == pytest.approx(0.0)

    def test_every_quarter_turn_attracts(self):
        for target in (0.0, 90.0, 180.0, 270.0, 360.0):
            assert self._snap(self._legend(), 0.0, target - 4.0) == \
                pytest.approx(target)

    def test_a_deliberate_angle_is_left_alone(self):
        assert self._snap(self._legend(), 0.0, 60.0) == pytest.approx(60.0)

    def test_it_measures_from_where_the_drag_started(self):
        """The delta is applied on top of the piece's existing rotation."""
        assert self._snap(self._legend(), 30.0, 57.0) == pytest.approx(60.0)

    def test_a_page_is_never_snapped(self):
        """Matching needs the fine control."""
        page = PuzzlePiece()
        assert self._snap(page, 0.0, 87.0) == pytest.approx(87.0)


class TestVelorouteOnlyExport:
    """The import can be the whole export, with nothing kept behind."""

    def _export(self, tmp_path, monkeypatch, keep_warp=False,
                cancel_during_geotiff=False):
        """Run on_export with the veloroute import asked for. Returns the log."""
        import puzzle_joiner.main_window as mw

        window, _page = _window_with_page(tmp_path)
        log = {"geotiff": [], "imported": None, "asked_for_a_path": False}

        class FakeOptions:
            def __init__(self, *_args, **_kwargs):
                self.result_options = {"flat": False, "uncropped": False,
                                       "layered": False, "warp": keep_warp}
                self.result_veloroute = "an-article"
                self.result_veloroute_overwrite = False

            def exec(self):
                from PySide6.QtWidgets import QDialog
                return QDialog.DialogCode.Accepted

        def fake_geotiff(pieces, path, gcps, method, cancel=None):
            log["geotiff"].append(path)
            if cancel_during_geotiff:
                # What the Cancel button does, then what the writer does.
                cancel.set()
                raise mw.ExportCancelled()
            open(path, "w").close()
            return True

        def fake_save_name(*_args, **_kwargs):
            log["asked_for_a_path"] = True
            return (str(tmp_path / "chosen.tif"), "")

        monkeypatch.setattr(mw, "ExportOptionsDialog", FakeOptions)
        # Otherwise this asks, modally, on a machine where the dev server
        # happens to be up — and the test has nobody to answer it.
        monkeypatch.setattr(mw.veloroute, "dev_server_running", lambda: False)
        monkeypatch.setattr(mw, "export_geotiff", fake_geotiff)
        monkeypatch.setattr(mw, "write_map_footprint",
                            lambda path, *a, **k: open(path, "w").close() or True)
        monkeypatch.setattr(mw, "write_qgis_project",
                            lambda path, *a, **k: open(path, "w").close() or True)
        monkeypatch.setattr(mw.QFileDialog, "getSaveFileName", fake_save_name)

        def fake_import(project, article, **kwargs):
            log["imported"] = (project, article, os.path.exists(project))
            return True, "output written"

        monkeypatch.setattr(mw.veloroute, "run_import", fake_import)

        window.on_export()
        log["cancel_button_shown"] = window._cancel_button.isVisibleTo(window)
        assert QThreadPool.globalInstance().waitForDone(10000)
        QApplication.processEvents()
        log["status"] = window.status_bar.currentMessage()
        log["cancel_button_hidden_after"] = not window._cancel_button.isVisibleTo(window)
        window.close()
        return log

    def test_no_path_is_asked_for_when_nothing_is_kept(self, tmp_path, monkeypatch):
        log = self._export(tmp_path, monkeypatch)
        assert not log["asked_for_a_path"]

    def test_the_georeferenced_file_goes_somewhere_temporary(self, tmp_path,
                                                             monkeypatch):
        log = self._export(tmp_path, monkeypatch)
        assert log["geotiff"], "the import needs that file written"
        assert "puzzle-joiner-export-" in log["geotiff"][0]

    def test_the_import_sees_the_project_before_it_is_cleaned_up(self, tmp_path,
                                                                 monkeypatch):
        log = self._export(tmp_path, monkeypatch)
        project, article, existed = log["imported"]
        assert article == "an-article"
        assert project.endswith("_warped.qgs")
        assert existed, "the task must have a project to read"

    def test_the_temporary_files_are_deleted_afterwards(self, tmp_path, monkeypatch):
        log = self._export(tmp_path, monkeypatch)
        scratch = os.path.dirname(log["geotiff"][0])
        assert not os.path.exists(scratch)

    def test_nothing_lands_beside_the_input(self, tmp_path, monkeypatch):
        self._export(tmp_path, monkeypatch)
        assert not os.path.exists("/tmp/page_0001_warped.tif")

    def test_a_cancel_button_shows_while_exporting(self, tmp_path, monkeypatch):
        log = self._export(tmp_path, monkeypatch)
        assert log["cancel_button_shown"]
        assert log["cancel_button_hidden_after"]

    def test_a_cancelled_export_skips_the_import_and_cleans_up(self, tmp_path,
                                                             monkeypatch):
        log = self._export(tmp_path, monkeypatch, cancel_during_geotiff=True)
        assert log["imported"] is None
        assert not os.path.exists(os.path.dirname(log["geotiff"][0]))
        assert "cancelled" in log["status"]

    def test_keeping_the_file_puts_it_where_it_was_asked_for(self, tmp_path,
                                                             monkeypatch):
        log = self._export(tmp_path, monkeypatch, keep_warp=True)
        assert log["asked_for_a_path"]
        assert log["geotiff"][0] == str(tmp_path / "chosen_warped.tif")
        assert os.path.exists(log["geotiff"][0]), "asked for, so kept"


def _entry_script_path():
    return os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                        "puzzle-joiner")


def test_entry_points_guard_their_main_call():
    """Neither entry point may call main() while merely being imported.

    Python 3.14 starts pool workers with forkserver, which rebuilds the main
    module by re-running it — the launcher by path as "__mp_main__", the
    package module by name. An unguarded call there starts a second copy of
    the whole app inside every worker.
    """
    import ast

    for path in (_entry_script_path(),
                 os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                              "puzzle_joiner", "__main__.py")):
        tree = ast.parse(open(path).read())
        # Other top-level calls are fine — the launcher has to fix up sys.path
        # before anything can be imported, re-run or not. Only main() must wait.
        unguarded = [ast.unparse(node) for node in tree.body
                     if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call)
                     and "main" in ast.unparse(node.value.func)]
        assert unguarded == [], f"{os.path.basename(path)} calls {unguarded} at import"

        guarded = [node for node in tree.body
                   if isinstance(node, ast.If) and "__main__" in ast.unparse(node.test)
                   and "main()" in ast.unparse(node)]
        assert guarded, f"{os.path.basename(path)} never calls main() under a guard"
