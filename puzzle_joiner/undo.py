from PySide6.QtGui import QUndoCommand


class TransformCommand(QUndoCommand):
    """Undoable move/rotate/scale/snap operation on a single piece."""

    def __init__(self, piece, old_x, old_y, old_rot, old_scale,
                 new_x, new_y, new_rot, new_scale,
                 sync_fn=None, description="Transform"):
        super().__init__(description)
        self.piece = piece
        self.old_x = old_x
        self.old_y = old_y
        self.old_rot = old_rot
        self.old_scale = old_scale
        self.new_x = new_x
        self.new_y = new_y
        self.new_rot = new_rot
        self.new_scale = new_scale
        self.sync_fn = sync_fn

    def redo(self):
        self.piece.x = self.new_x
        self.piece.y = self.new_y
        self.piece.rotation_deg = self.new_rot
        self.piece.scale = self.new_scale
        if self.sync_fn:
            self.sync_fn(self.piece)

    def undo(self):
        self.piece.x = self.old_x
        self.piece.y = self.old_y
        self.piece.rotation_deg = self.old_rot
        self.piece.scale = self.old_scale
        if self.sync_fn:
            self.sync_fn(self.piece)


class SnapCommand(QUndoCommand):
    """Undoable snap operation — may change position/rotation/scale, is_matched, is_locked,
    and snap pair relationships."""

    def __init__(self, piece, old_x, old_y, old_rot, old_scale, old_matched, old_locked,
                 new_x, new_y, new_rot, new_scale, new_matched, new_locked,
                 snap_pairs=None, scene=None, sync_fn=None):
        super().__init__("Snap")
        self.piece = piece
        self.old_x = old_x
        self.old_y = old_y
        self.old_rot = old_rot
        self.old_scale = old_scale
        self.old_matched = old_matched
        self.old_locked = old_locked
        self.new_x = new_x
        self.new_y = new_y
        self.new_rot = new_rot
        self.new_scale = new_scale
        self.new_matched = new_matched
        self.new_locked = new_locked
        self.snap_pairs = snap_pairs or []  # list of (piece, neighbor) tuples
        self.scene = scene
        self.sync_fn = sync_fn

    def redo(self):
        self.piece.x = self.new_x
        self.piece.y = self.new_y
        self.piece.rotation_deg = self.new_rot
        self.piece.scale = self.new_scale
        self.piece.is_matched = self.new_matched
        self.piece.is_locked = self.new_locked
        if self.scene:
            for pair in self.snap_pairs:
                self.scene.add_snap_pair(*pair)
        if self.sync_fn:
            self.sync_fn(self.piece)

    def undo(self):
        if self.scene:
            for pair in self.snap_pairs:
                self.scene.remove_snap_pair(*pair)
        self.piece.x = self.old_x
        self.piece.y = self.old_y
        self.piece.rotation_deg = self.old_rot
        self.piece.scale = self.old_scale
        self.piece.is_matched = self.old_matched
        self.piece.is_locked = self.old_locked
        if self.sync_fn:
            self.sync_fn(self.piece)


class SnapAllCommand(QUndoCommand):
    """Undoable snap-all — wraps multiple SnapCommands as children."""

    def __init__(self, snap_commands):
        super().__init__("Snap All")
        self._commands = snap_commands

    def redo(self):
        for cmd in self._commands:
            cmd.redo()

    def undo(self):
        for cmd in reversed(self._commands):
            cmd.undo()


class GroupTransformCommand(QUndoCommand):
    """Undoable transform of multiple pieces (snap group movement)."""

    def __init__(self, commands, description="Group Transform"):
        super().__init__(description)
        self._commands = commands

    def redo(self):
        for cmd in self._commands:
            cmd.redo()

    def undo(self):
        for cmd in reversed(self._commands):
            cmd.undo()


class DeleteCommand(QUndoCommand):
    """Undoable piece deletion."""

    def __init__(self, piece, piece_index, pieces_list, scene, thumbnail_panel,
                 snap_pairs, snap_transforms, post_fn=None):
        super().__init__("Delete")
        self.piece = piece
        self.piece_index = piece_index
        self.pieces_list = pieces_list
        self.scene = scene
        self.thumbnail_panel = thumbnail_panel
        self.saved_snap_pairs = snap_pairs
        self.saved_snap_transforms = snap_transforms
        self.post_fn = post_fn

    def redo(self):
        self.pieces_list.remove(self.piece)
        self.scene.remove_piece(self.piece)
        self.thumbnail_panel.remove_piece(self.piece)
        if self.post_fn:
            self.post_fn()

    def undo(self):
        self.pieces_list.insert(self.piece_index, self.piece)
        self.scene.add_piece(self.piece)
        item = self.scene.piece_items.get(self.piece)
        if item:
            item.sync_from_piece()
        self.thumbnail_panel.add_piece(self.piece)
        for pair in self.saved_snap_pairs:
            self.scene.snap_pairs.append(pair)
        self.scene.snap_transforms.update(self.saved_snap_transforms)
        if self.post_fn:
            self.post_fn()


class AddPieceCommand(QUndoCommand):
    """Undoable piece addition — used for adding and duplicating legends."""

    def __init__(self, piece, pieces_list, scene, thumbnail_panel,
                 post_fn=None, description="Add Legend"):
        super().__init__(description)
        self.piece = piece
        self.pieces_list = pieces_list
        self.scene = scene
        self.thumbnail_panel = thumbnail_panel
        self.post_fn = post_fn

    def redo(self):
        self.pieces_list.append(self.piece)
        self.scene.add_piece(self.piece)
        item = self.scene.piece_items.get(self.piece)
        if item:
            item.sync_from_piece()
        self.thumbnail_panel.add_piece(self.piece)
        if self.post_fn:
            self.post_fn()

    def undo(self):
        self.pieces_list.remove(self.piece)
        self.scene.remove_piece(self.piece)
        self.thumbnail_panel.remove_piece(self.piece)
        if self.post_fn:
            self.post_fn()


class CropCommand(QUndoCommand):
    """Undoable crop/lasso change on a single piece.

    Carries the position too: changing the crop moves the piece's local origin,
    and the cut tool compensates for that to keep image content at the same
    world coordinates.
    """

    def __init__(self, piece, old_crop, old_lasso, old_x, old_y,
                 new_crop, new_lasso, new_x, new_y, sync_fn=None,
                 old_holes=None, new_holes=None):
        super().__init__("Crop")
        self.piece = piece
        self.old_crop = old_crop
        self.old_lasso = old_lasso
        self.old_holes = old_holes
        self.old_x = old_x
        self.old_y = old_y
        self.new_crop = new_crop
        self.new_lasso = new_lasso
        self.new_holes = new_holes
        self.new_x = new_x
        self.new_y = new_y
        self.sync_fn = sync_fn

    def _apply(self, crop, lasso, holes, x, y):
        self.piece.apply_crop(crop, lasso, holes)
        self.piece.x = x
        self.piece.y = y
        if self.sync_fn:
            self.sync_fn(self.piece)

    def redo(self):
        self._apply(self.new_crop, self.new_lasso, self.new_holes,
                    self.new_x, self.new_y)

    def undo(self):
        self._apply(self.old_crop, self.old_lasso, self.old_holes,
                    self.old_x, self.old_y)


class LockCommand(QUndoCommand):
    """Undoable lock/unlock toggle."""

    def __init__(self, piece, sync_fn=None):
        state = "Unlock" if piece.is_locked else "Lock"
        super().__init__(state)
        self.piece = piece
        self.sync_fn = sync_fn

    def redo(self):
        self.piece.is_locked = not self.piece.is_locked
        if self.sync_fn:
            self.sync_fn(self.piece)

    def undo(self):
        self.piece.is_locked = not self.piece.is_locked
        if self.sync_fn:
            self.sync_fn(self.piece)


class LegendGroupCommand(QUndoCommand):
    """Undoable change to which group a set of legends belongs to.

    Takes the whole assignment rather than a toggle, because grouping two
    legends that each already belong to a group has to merge both lots into one
    and undo has to put every one of them back where it was.
    """

    def __init__(self, assignments, sync_fn=None, description="Group Legends"):
        super().__init__(description)
        self.assignments = dict(assignments)
        self.previous = {piece: piece.legend_group for piece in self.assignments}
        self.sync_fn = sync_fn

    def _apply(self, groups):
        for piece, group in groups.items():
            piece.legend_group = group
            if self.sync_fn:
                self.sync_fn(piece)

    def redo(self):
        self._apply(self.assignments)

    def undo(self):
        self._apply(self.previous)


class GeorefCommand(QUndoCommand):
    """Undoable replacement of a page's ground control points."""

    def __init__(self, piece, old_gcps, new_gcps, sync_fn=None):
        super().__init__("Georeference")
        self.piece = piece
        self.old_gcps = list(old_gcps)
        self.new_gcps = list(new_gcps)
        self.sync_fn = sync_fn

    def _set(self, gcps):
        self.piece.gcps = list(gcps)
        if self.sync_fn:
            self.sync_fn(self.piece)

    def redo(self):
        self._set(self.new_gcps)

    def undo(self):
        self._set(self.old_gcps)
