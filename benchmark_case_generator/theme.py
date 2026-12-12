"""Centralized visual identity, dark palette, and Qt stylesheet for CaseForge."""

from __future__ import annotations

from PySide6.QtCore import QPointF, Qt
from PySide6.QtGui import QColor, QFontDatabase, QPainter, QPalette, QPolygonF
from PySide6.QtWidgets import QApplication, QProxyStyle, QStyle, QWidget


# Preserved TaskPuppyKreations brand identity tokens.
BRANDING_GREEN = "#4CAF50"
BRANDING_GREEN_HOVER = "#45A049"
BRANDING_PURPLE = "#B48CFF"

# Cohesive dark workspace palette (AuditPup-inspired charcoal + lavender).
BG_APP = "#15151B"
BG_SIDEBAR = "#1B1B23"
BG_PANEL = "#22222C"
BG_ELEVATED = "#292934"
BG_INPUT = "#181820"
BG_HOVER = "#31313E"
BG_DISABLED = "#1E1E26"

BORDER = "#363642"
BORDER_SUBTLE = "#2A2A35"
BORDER_STRONG = "#4A4A5C"

ACCENT_PRIMARY = "#A78BFA"
ACCENT_SECONDARY = "#7E62C4"
ACCENT_SECONDARY_HOVER = "#9175D6"
ACCENT_SECONDARY_PRESSED = "#6B50AD"
ACCENT_SOFT_BG = "#2A233D"

TEXT_PRIMARY = "#F1F1F5"
TEXT_SECONDARY = "#B0B0BF"
TEXT_MUTED = "#8B8B9E"
TEXT_DISABLED = "#646478"

SUCCESS = "#55B98A"
SUCCESS_BG = "#1D3329"
SUCCESS_BORDER = "#2F5E48"

WARNING = "#E0B35B"
WARNING_BG = "#342B1C"
WARNING_BORDER = "#665028"

ERROR = "#E57373"
ERROR_BG = "#371F24"
ERROR_BORDER = "#753841"
ERROR_HOVER = "#4B2830"

INFO = "#A78BFA"
INFO_BG = "#27213A"
INFO_BORDER = "#53447E"


def taskpuppy_brand_html() -> str:
    """Return the two-color TaskPuppyKreations wordmark markup."""
    return (
        f'<span style="color: {BRANDING_PURPLE};">TaskPuppy</span>'
        f'<span style="color: {BRANDING_GREEN};">Kreations</span>'
    )


def fixed_width_font(point_size: int = 10):
    """Return a cross-platform monospace font for prompt previews."""
    font = QFontDatabase.systemFont(QFontDatabase.FixedFont)
    font.setPointSize(point_size)
    return font


def build_dark_palette() -> QPalette:
    """Construct a consistent Fusion dark QPalette for windows and native dialogs."""
    palette = QPalette()
    palette.setColor(QPalette.Window, QColor(BG_APP))
    palette.setColor(QPalette.WindowText, QColor(TEXT_PRIMARY))
    palette.setColor(QPalette.Base, QColor(BG_INPUT))
    palette.setColor(QPalette.AlternateBase, QColor(BG_PANEL))
    palette.setColor(QPalette.ToolTipBase, QColor(BG_ELEVATED))
    palette.setColor(QPalette.ToolTipText, QColor(TEXT_PRIMARY))
    palette.setColor(QPalette.Text, QColor(TEXT_PRIMARY))
    palette.setColor(QPalette.Button, QColor(BG_ELEVATED))
    palette.setColor(QPalette.ButtonText, QColor(TEXT_PRIMARY))
    palette.setColor(QPalette.BrightText, QColor("#FFFFFF"))
    palette.setColor(QPalette.Link, QColor(ACCENT_PRIMARY))
    palette.setColor(QPalette.Highlight, QColor(ACCENT_SECONDARY))
    palette.setColor(QPalette.HighlightedText, QColor("#FFFFFF"))
    palette.setColor(QPalette.PlaceholderText, QColor(TEXT_MUTED))

    palette.setColor(QPalette.Disabled, QPalette.WindowText, QColor(TEXT_DISABLED))
    palette.setColor(QPalette.Disabled, QPalette.Text, QColor(TEXT_DISABLED))
    palette.setColor(QPalette.Disabled, QPalette.ButtonText, QColor(TEXT_DISABLED))
    palette.setColor(QPalette.Disabled, QPalette.Base, QColor(BG_DISABLED))
    palette.setColor(QPalette.Disabled, QPalette.Button, QColor(BG_DISABLED))
    return palette


def build_stylesheet() -> str:
    """Return the cohesive cross-platform dark stylesheet for CaseForge."""
    return f"""
    QMainWindow, QDialog {{
        background-color: {BG_APP};
        color: {TEXT_PRIMARY};
    }}

    QWidget {{
        color: {TEXT_PRIMARY};
    }}

    QWidget#centralWorkspace {{
        background-color: {BG_APP};
    }}

    /* Persistent navigation sidebar */
    QFrame#sidebar {{
        background-color: {BG_SIDEBAR};
        border-right: 1px solid {BORDER_SUBTLE};
    }}

    QFrame#sidebarDivider {{
        background-color: {BORDER_SUBTLE};
        max-height: 1px;
        min-height: 1px;
        border: none;
    }}

    QFrame#sidebarStatusCard {{
        background-color: {BG_PANEL};
        border: 1px solid {BORDER};
        border-radius: 10px;
    }}

    QLabel#brandTitle {{
        color: {TEXT_PRIMARY};
        font-size: 15pt;
        font-weight: 700;
    }}

    QLabel#versionBadge {{
        background-color: {ACCENT_SOFT_BG};
        color: {ACCENT_PRIMARY};
        border: 1px solid {INFO_BORDER};
        border-radius: 9px;
        padding: 1px 8px;
        font-size: 8.5pt;
        font-weight: 600;
    }}

    QLabel#sidebarCaption {{
        color: {TEXT_MUTED};
        font-size: 8.5pt;
    }}

    QPushButton[variant="nav"] {{
        background-color: transparent;
        color: {TEXT_SECONDARY};
        border: 1px solid transparent;
        border-left: 3px solid transparent;
        border-radius: 8px;
        padding: 9px 12px;
        text-align: left;
        font-size: 10pt;
        font-weight: 500;
    }}

    QPushButton[variant="nav"]:hover {{
        background-color: {BG_PANEL};
        color: {TEXT_PRIMARY};
    }}

    QPushButton[variant="nav"]:checked {{
        background-color: {BG_ELEVATED};
        color: {TEXT_PRIMARY};
        border: 1px solid {BORDER};
        border-left: 3px solid {ACCENT_PRIMARY};
        font-weight: 600;
    }}

    QPushButton[variant="nav"]:focus {{
        outline: 1px dotted {ACCENT_PRIMARY};
    }}

    QPushButton[variant="nav"]:checked:focus {{
        border: 1px solid {ACCENT_PRIMARY};
        border-left: 3px solid {ACCENT_PRIMARY};
        outline: none;
    }}

    /* Page headers and cards */
    QLabel#pageTitle {{
        color: {TEXT_PRIMARY};
        font-size: 17pt;
        font-weight: 700;
    }}

    QLabel#pageSubtitle {{
        color: {TEXT_SECONDARY};
        font-size: 9.5pt;
    }}

    QLabel#cardTitle {{
        color: {TEXT_PRIMARY};
        font-size: 11pt;
        font-weight: 600;
    }}

    QLabel#sectionLabel {{
        color: {TEXT_SECONDARY};
        font-size: 9pt;
        font-weight: 600;
    }}

    QLabel#helperText {{
        color: {TEXT_SECONDARY};
        font-size: 9pt;
    }}

    QLabel#mutedText {{
        color: {TEXT_MUTED};
        font-size: 9pt;
    }}

    QLabel#metricValue {{
        color: {TEXT_PRIMARY};
        font-size: 13pt;
        font-weight: 700;
    }}

    QFrame#card, QGroupBox {{
        background-color: {BG_PANEL};
        border: 1px solid {BORDER};
        border-radius: 10px;
    }}

    QGroupBox {{
        margin-top: 10px;
        padding: 14px 14px 12px 14px;
        font-weight: 600;
        color: {TEXT_PRIMARY};
    }}

    QGroupBox::title {{
        subcontrol-origin: margin;
        subcontrol-position: top left;
        left: 12px;
        padding: 0 6px;
        color: {ACCENT_PRIMARY};
    }}

    QFrame#surfacePanel {{
        background-color: {BG_INPUT};
        border: 1px solid {BORDER_SUBTLE};
        border-radius: 8px;
    }}

    QLabel#statusSurface {{
        background-color: {BG_INPUT};
        border: 1px solid {BORDER_SUBTLE};
        border-radius: 8px;
        padding: 8px 10px;
        color: {TEXT_SECONDARY};
        font-size: 9pt;
    }}

    QFrame#emptyStateCard {{
        background-color: {BG_PANEL};
        border: 1px dashed {BORDER_STRONG};
        border-radius: 10px;
    }}

    /* Semantic badges (text + subtle tint, never color-only) */
    QLabel[badge="true"] {{
        border-radius: 9px;
        padding: 3px 10px;
        font-size: 8.5pt;
        font-weight: 600;
        background-color: {BG_ELEVATED};
        color: {TEXT_SECONDARY};
        border: 1px solid {BORDER};
    }}

    QLabel[badge="true"][tone="neutral"] {{
        background-color: {BG_ELEVATED};
        color: {TEXT_SECONDARY};
        border: 1px solid {BORDER};
    }}

    QLabel[badge="true"][tone="active"] {{
        background-color: {INFO_BG};
        color: {ACCENT_PRIMARY};
        border: 1px solid {INFO_BORDER};
    }}

    QLabel[badge="true"][tone="success"] {{
        background-color: {SUCCESS_BG};
        color: {SUCCESS};
        border: 1px solid {SUCCESS_BORDER};
    }}

    QLabel[badge="true"][tone="warning"] {{
        background-color: {WARNING_BG};
        color: {WARNING};
        border: 1px solid {WARNING_BORDER};
    }}

    QLabel[badge="true"][tone="error"] {{
        background-color: {ERROR_BG};
        color: {ERROR};
        border: 1px solid {ERROR_BORDER};
    }}

    /* Buttons */
    QPushButton {{
        background-color: {BG_ELEVATED};
        color: {TEXT_PRIMARY};
        border: 1px solid {BORDER_STRONG};
        border-radius: 7px;
        padding: 7px 14px;
        font-weight: 500;
        min-height: 18px;
    }}

    QPushButton:hover {{
        background-color: {BG_HOVER};
        border-color: {ACCENT_PRIMARY};
    }}

    QPushButton:pressed {{
        background-color: {BG_PANEL};
    }}

    QPushButton:focus {{
        border: 1.5px solid {ACCENT_PRIMARY};
    }}

    QPushButton:disabled {{
        background-color: {BG_DISABLED};
        color: {TEXT_DISABLED};
        border-color: {BORDER_SUBTLE};
    }}

    QPushButton[variant="primary"] {{
        background-color: {ACCENT_SECONDARY};
        color: #FFFFFF;
        border: 1px solid {ACCENT_PRIMARY};
        font-weight: 600;
        padding: 8px 18px;
    }}

    QPushButton[variant="primary"]:hover {{
        background-color: {ACCENT_SECONDARY_HOVER};
        border-color: #C4B5FD;
    }}

    QPushButton[variant="primary"]:pressed {{
        background-color: {ACCENT_SECONDARY_PRESSED};
    }}

    QPushButton[variant="primary"]:focus {{
        border: 2px solid #D8CCFF;
    }}

    QPushButton[variant="primary"]:disabled {{
        background-color: {BG_DISABLED};
        color: {TEXT_DISABLED};
        border: 1px solid {BORDER_SUBTLE};
    }}

    QPushButton[variant="resume"] {{
        background-color: {SUCCESS_BG};
        color: #DDF7EA;
        border: 1px solid {SUCCESS_BORDER};
        font-weight: 600;
        padding: 8px 16px;
    }}

    QPushButton[variant="resume"]:hover {{
        background-color: #264538;
        border-color: {SUCCESS};
    }}

    QPushButton[variant="resume"]:pressed {{
        background-color: #192E25;
    }}

    QPushButton[variant="resume"]:focus {{
        border: 1.5px solid {SUCCESS};
    }}

    QPushButton[variant="resume"]:disabled {{
        background-color: {BG_DISABLED};
        color: {TEXT_DISABLED};
        border: 1px solid {BORDER_SUBTLE};
    }}

    QPushButton[variant="danger"] {{
        background-color: #4A232B;
        color: #FFE4E6;
        border: 1px solid {ERROR};
        font-weight: 600;
        padding: 8px 16px;
    }}

    QPushButton[variant="danger"]:hover {{
        background-color: #612D38;
        border-color: #F29494;
    }}

    QPushButton[variant="danger"]:pressed {{
        background-color: #2E191D;
    }}

    QPushButton[variant="danger"]:focus {{
        border: 1.5px solid {ERROR};
    }}

    QPushButton[variant="danger"]:disabled {{
        background-color: {BG_DISABLED};
        color: {TEXT_DISABLED};
        border: 1px solid {BORDER_SUBTLE};
    }}

    QPushButton[variant="subtle"] {{
        background-color: {BG_PANEL};
        color: {TEXT_SECONDARY};
        border: 1px solid {BORDER};
        padding: 6px 12px;
    }}

    QPushButton[variant="subtle"]:hover {{
        background-color: {BG_ELEVATED};
        color: {TEXT_PRIMARY};
        border-color: {ACCENT_PRIMARY};
    }}

    QPushButton[variant="subtle"]:pressed {{
        background-color: {BG_INPUT};
    }}

    QPushButton[variant="subtle"]:focus {{
        border: 1.5px solid {ACCENT_PRIMARY};
    }}

    QPushButton[variant="subtle"]:disabled {{
        background-color: {BG_DISABLED};
        color: {TEXT_DISABLED};
        border-color: {BORDER_SUBTLE};
    }}

    /* Inputs */
    QLineEdit, QComboBox, QSpinBox, QTextEdit, QListWidget {{
        background-color: {BG_INPUT};
        color: {TEXT_PRIMARY};
        border: 1px solid {BORDER};
        border-radius: 7px;
        padding: 6px 9px;
        selection-background-color: {ACCENT_SECONDARY};
        selection-color: #FFFFFF;
    }}

    QLineEdit:focus, QComboBox:focus, QSpinBox:focus, QTextEdit:focus, QListWidget:focus, QTableWidget:focus {{
        border: 1.5px solid {ACCENT_PRIMARY};
    }}

    QLineEdit:disabled, QComboBox:disabled, QSpinBox:disabled, QListWidget:disabled {{
        background-color: {BG_DISABLED};
        color: {TEXT_DISABLED};
        border-color: {BORDER_SUBTLE};
    }}

    QComboBox {{
        padding-right: 24px;
    }}

    QComboBox QLineEdit {{
        border: none;
        border-radius: 0px;
        background-color: transparent;
        padding: 0px;
    }}

    QComboBox QLineEdit:focus {{
        border: none;
    }}

    QComboBox QAbstractItemView {{
        background-color: {BG_ELEVATED};
        color: {TEXT_PRIMARY};
        border: 1px solid {BORDER_STRONG};
        selection-background-color: {ACCENT_SECONDARY};
        selection-color: #FFFFFF;
        outline: 0;
        padding: 4px;
    }}

    QSpinBox {{
        padding-right: 18px;
    }}

    QListWidget {{
        padding: 4px;
        outline: 0;
    }}

    QListWidget::item {{
        padding: 0px 8px;
        border: 1px solid transparent;
        border-radius: 5px;
        color: {TEXT_PRIMARY};
    }}

    QListWidget::item:hover {{
        background-color: {BG_ELEVATED};
    }}

    QListWidget::item:selected {{
        background-color: {ACCENT_SOFT_BG};
        color: #FFFFFF;
        border: 1px solid {ACCENT_PRIMARY};
    }}

    QListWidget::item:selected:hover {{
        background-color: #352B4D;
        border: 1px solid {ACCENT_PRIMARY};
    }}

    /* Checkboxes — let Fusion paint crisp native checkmarks over the dark palette */
    QCheckBox {{
        spacing: 8px;
        color: {TEXT_PRIMARY};
        padding: 2px 0;
    }}

    QCheckBox:disabled {{
        color: {TEXT_DISABLED};
    }}

    QCheckBox:focus {{
        color: {ACCENT_PRIMARY};
    }}

    /* Progress bars */
    QProgressBar {{
        background-color: {BG_INPUT};
        border: 1px solid {BORDER};
        border-radius: 7px;
        text-align: center;
        color: {TEXT_PRIMARY};
        font-weight: 600;
        font-size: 9pt;
        min-height: 22px;
    }}

    QProgressBar::chunk {{
        background-color: {ACCENT_SECONDARY};
        border-radius: 6px;
    }}

    /* Darker semantic chunk fills keep centered #F1F1F5 text >= 4.5:1 WCAG AA */
    QProgressBar[tone="success"]::chunk {{
        background-color: #2C7A58;
    }}

    QProgressBar[tone="warning"]::chunk {{
        background-color: #8A641B;
    }}

    QProgressBar[tone="error"]::chunk {{
        background-color: #A13C43;
    }}

    /* Generated cases table */
    QTableWidget {{
        background-color: {BG_PANEL};
        alternate-background-color: #1D1D26;
        color: {TEXT_PRIMARY};
        gridline-color: {BORDER_SUBTLE};
        border: 1px solid {BORDER};
        border-radius: 10px;
        selection-background-color: #362C54;
        selection-color: #FFFFFF;
        outline: 0;
    }}

    QTableWidget::item {{
        padding: 6px 10px;
        border-bottom: 1px solid {BORDER_SUBTLE};
    }}

    QTableWidget::item:selected {{
        background-color: #362C54;
        color: #FFFFFF;
    }}

    QHeaderView::section {{
        background-color: {BG_ELEVATED};
        color: {TEXT_SECONDARY};
        padding: 8px 10px;
        border: none;
        border-bottom: 1px solid {BORDER};
        border-right: 1px solid {BORDER_SUBTLE};
        font-weight: 600;
        font-size: 9pt;
    }}

    QHeaderView::section:last {{
        border-right: none;
    }}

    QTableCornerButton::section {{
        background-color: {BG_ELEVATED};
        border: none;
    }}

    /* Scroll areas and scrollbars */
    QScrollArea {{
        background-color: transparent;
        border: none;
    }}

    QScrollArea > QWidget > QWidget {{
        background-color: transparent;
    }}

    QScrollBar:vertical {{
        background: transparent;
        width: 10px;
        margin: 2px;
    }}

    QScrollBar::handle:vertical {{
        background: {BORDER_STRONG};
        border-radius: 4px;
        min-height: 28px;
    }}

    QScrollBar::handle:vertical:hover {{
        background: {ACCENT_PRIMARY};
    }}

    QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical,
    QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {{
        background: none;
        height: 0px;
    }}

    QScrollBar:horizontal {{
        background: transparent;
        height: 10px;
        margin: 2px;
    }}

    QScrollBar::handle:horizontal {{
        background: {BORDER_STRONG};
        border-radius: 4px;
        min-width: 28px;
    }}

    QScrollBar::handle:horizontal:hover {{
        background: {ACCENT_PRIMARY};
    }}

    QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal,
    QScrollBar::add-page:horizontal, QScrollBar::sub-page:horizontal {{
        background: none;
        width: 0px;
    }}

    /* Status bar, tooltips, and dialogs */
    QStatusBar {{
        background-color: {BG_SIDEBAR};
        color: {TEXT_SECONDARY};
        border-top: 1px solid {BORDER_SUBTLE};
        padding: 2px 8px;
        font-size: 9pt;
    }}

    QToolTip {{
        background-color: {BG_ELEVATED};
        color: {TEXT_PRIMARY};
        border: 1px solid {ACCENT_PRIMARY};
        border-radius: 6px;
        padding: 5px 8px;
    }}

    QMessageBox {{
        background-color: {BG_APP};
    }}

    QMessageBox QLabel {{
        color: {TEXT_PRIMARY};
    }}
    """


class CaseForgeStyle(QProxyStyle):
    """Fusion proxy style that paints high-contrast spinbox arrow indicators."""

    def drawPrimitive(self, element, option, painter, widget=None):
        if element in (
            QStyle.PrimitiveElement.PE_IndicatorSpinUp,
            QStyle.PrimitiveElement.PE_IndicatorSpinDown,
        ):
            painter.save()
            painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            enabled = bool(option.state & QStyle.StateFlag.State_Enabled)
            highlighted = enabled and bool(
                option.state
                & (QStyle.StateFlag.State_MouseOver | QStyle.StateFlag.State_Sunken)
            )
            if not enabled:
                color = QColor(TEXT_DISABLED)
            elif highlighted:
                color = QColor(ACCENT_PRIMARY)
            else:
                color = QColor(TEXT_PRIMARY)

            rect = option.rect
            cx = rect.left() + rect.width() / 2.0
            cy = rect.top() + rect.height() / 2.0
            half_w = 3.75
            half_h = 2.5
            if element == QStyle.PrimitiveElement.PE_IndicatorSpinUp:
                polygon = QPolygonF(
                    [
                        QPointF(cx, cy - half_h),
                        QPointF(cx + half_w, cy + half_h),
                        QPointF(cx - half_w, cy + half_h),
                    ]
                )
            else:
                polygon = QPolygonF(
                    [
                        QPointF(cx - half_w, cy - half_h),
                        QPointF(cx + half_w, cy - half_h),
                        QPointF(cx, cy + half_h),
                    ]
                )
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(color)
            painter.drawPolygon(polygon)
            painter.restore()
            return
        super().drawPrimitive(element, option, painter, widget)


def apply_theme(target: QApplication | QWidget) -> None:
    """Apply the cohesive dark palette, proxy style, and stylesheet to an app or widget."""
    palette = build_dark_palette()
    app = target if isinstance(target, QApplication) else QApplication.instance()
    if isinstance(app, QApplication) and not app.property("_caseforge_style_applied"):
        app.setStyle(CaseForgeStyle("Fusion"))
        app.setProperty("_caseforge_style_applied", True)
    target.setPalette(palette)
    target.setStyleSheet(build_stylesheet())
