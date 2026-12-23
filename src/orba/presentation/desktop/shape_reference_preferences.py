"""Desktop-only display preferences, independent of scientific project storage."""
from PySide6.QtCore import QSettings


class QtShapeReferencePreferences:
    PREFIX = "shape-reference/overlay/v1"

    def __init__(self, settings=None):
        self.settings = settings if settings is not None else QSettings("DNA Origami Analysis", "DNA Origami Analysis")

    def load(self):
        raw = self.settings.value(f"{self.PREFIX}/visible", True)
        visible = str(raw).lower() in {"true", "1"} if isinstance(raw, (str, bool, int)) else True
        if str(raw).lower() not in {"true", "false", "1", "0"}:
            visible = True
        try:
            opacity = int(self.settings.value(f"{self.PREFIX}/opacity", 45))
        except (TypeError, ValueError, OverflowError):
            opacity = 45
        return visible, opacity if 0 <= opacity <= 100 else 45

    def save(self, visible, opacity):
        self.settings.setValue(f"{self.PREFIX}/visible", bool(visible))
        self.settings.setValue(f"{self.PREFIX}/opacity", int(opacity))
