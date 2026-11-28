"""Reusable Tkinter widgets: theme, scrolling pages, tables, charts, strips."""
from __future__ import annotations

import tkinter as tk
from tkinter import filedialog, ttk
from tkinter.scrolledtext import ScrolledText

import matplotlib

matplotlib.use("TkAgg")
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk  # noqa: E402

import pandas as pd  # noqa: E402

from . import charts as C  # noqa: E402

# ---------------------------------------------------------------- design tokens
# Palette: UI UX Pro Max "LMS (Learning Management System)" palette (education teal +
# amber), adjusted only where a pair failed WCAG 4.5:1 for text (see charts.py).
INK, MUTED, PAPER, PANEL, RULE = C.INK, C.MUTED, C.PAPER, "#FFFFFF", C.RULE
SUCCESS, CONCERN = C.SUCCESS, C.CONCERN
SURFACE_MUTED = C.SURFACE_MUTED          # table headings, inactive tabs
CARD_RULE = C.RULE                        # card and table outlines
RING = C.RING                             # keyboard focus ring
HOVER = "#E3F2EF"
SIDEBAR = "#134E4A"                       # skill foreground teal, used as the shell
SIDEBAR_TEXT = "#CCFBF1"                  # 8.4:1 on SIDEBAR
SIDEBAR_LABEL = "#99D5CC"                 # 5.8:1 on SIDEBAR
SIDEBAR_HOVER = "#1B5F59"
SIDEBAR_RING = "#5EEAD4"                  # skill border teal as focus ring on the dark shell

# Typography: Montserrat (geometric display face) for headings, key figures and the app
# title; Fira Sans (UI UX Pro Max "Dashboard Data" body font) for body text, tables and
# charts, where Montserrat's wide letters would crowd dense columns. Set
# MONTSERRAT_EVERYWHERE = True to use Montserrat for body text as well.
# All fonts ship in desktop/assets/fonts (SIL Open Font Licence) and are loaded privately
# at start-up; Segoe UI is the fallback.
MONTSERRAT_EVERYWHERE = False
SANS, SANS_MED, SANS_SEMI, MONO = "Segoe UI", "Segoe UI Semibold", "Segoe UI Semibold", "Consolas"
DISPLAY_SEMI = "Segoe UI Semibold"
BODY = (SANS, 10)
BODY_B = (SANS_SEMI, 10)
SMALL = (SANS, 9)
TITLE = (SANS_SEMI, 20)
H2 = (SANS_SEMI, 13)
H3 = (SANS_SEMI, 11)
KPI_FONT = (SANS_SEMI, 22)
LEDE = (SANS, 11)
PROSE_MAX = 680                           # ~75-85 characters per line at 100% scaling
LEVEL_COLORS = {"Priority contact": "#9A3412", "Check in": "#B45309", "No action indicated": "#475569"}


def _load_bundled_fonts() -> None:
    """Make the bundled Fira Sans files available to this process only (Windows)."""
    import sys
    from pathlib import Path
    if not sys.platform.startswith("win"):
        return
    try:
        import ctypes
        from .paths import resource_root
        folder = resource_root() / "desktop" / "assets" / "fonts"
        if not folder.exists():
            folder = Path(__file__).resolve().parent / "assets" / "fonts"
        for f in folder.glob("*.ttf"):
            ctypes.windll.gdi32.AddFontResourceExW(str(f), 0x10, 0)   # FR_PRIVATE
    except Exception:
        pass


def init_fonts(root: tk.Tk) -> None:
    """Choose Montserrat for headings and Fira Sans for text if available, else Segoe UI."""
    global SANS, SANS_MED, SANS_SEMI, MONO, DISPLAY_SEMI
    global BODY, BODY_B, SMALL, TITLE, H2, H3, KPI_FONT, LEDE
    _load_bundled_fonts()
    try:
        from tkinter import font as tkfont
        fams = set(tkfont.families(root))
    except Exception:
        fams = set()
    if "Fira Sans" in fams:
        SANS = "Fira Sans"
        SANS_MED = "Fira Sans Medium" if "Fira Sans Medium" in fams else SANS
        SANS_SEMI = "Fira Sans SemiBold" if "Fira Sans SemiBold" in fams else SANS
    DISPLAY_SEMI = SANS_SEMI
    if "Montserrat" in fams:
        DISPLAY_SEMI = "Montserrat SemiBold" if "Montserrat SemiBold" in fams else "Montserrat"
        if MONTSERRAT_EVERYWHERE:
            SANS = "Montserrat"
            SANS_MED = "Montserrat Medium" if "Montserrat Medium" in fams else SANS
            SANS_SEMI = DISPLAY_SEMI
    for m in ("Fira Code", "Cascadia Mono", "Consolas"):
        if m in fams:
            MONO = m
            break
    BODY, BODY_B, SMALL = (SANS, 10), (SANS_SEMI, 10), (SANS, 9)
    LEDE = (SANS, 11)
    # Montserrat is wide, so display sizes are a step smaller than before
    TITLE, H2, H3 = (DISPLAY_SEMI, 19), (DISPLAY_SEMI, 13), (SANS_SEMI, 11)
    KPI_FONT = (DISPLAY_SEMI, 21)


SCALE = 1.0


def set_scale(root: tk.Tk) -> None:
    """Windows display scaling (125%, 150%...) enlarges fonts; pixel sizes must
    grow by the same factor or text is cut off. 96 dpi = 100%."""
    global SCALE
    try:
        SCALE = min(3.0, max(1.0, float(root.winfo_fpixels("1i")) / 96.0))
    except Exception:
        SCALE = 1.0


def px(n: float) -> int:
    """Convert a size designed at 100% scaling to whole screen pixels."""
    return max(1, int(round(n * SCALE)))


def apply_theme(root: tk.Tk) -> None:
    init_fonts(root)
    st = ttk.Style(root)
    st.theme_use("clam")
    st.configure(".", font=BODY, background=PAPER, foreground=INK, focuscolor=RING)
    st.configure("TFrame", background=PAPER)
    st.configure("Panel.TFrame", background=PANEL)
    st.configure("TLabel", background=PAPER, foreground=INK)
    st.configure("Panel.TLabel", background=PANEL)
    st.configure("Muted.TLabel", foreground=MUTED)
    st.configure("TCheckbutton", background=PAPER, focuscolor=RING, indicatorsize=px(13))
    st.configure("TRadiobutton", background=PAPER, focuscolor=RING, indicatorsize=px(13))
    st.map("TCheckbutton", background=[("active", PAPER)], indicatorcolor=[("selected", SUCCESS)])
    st.map("TRadiobutton", background=[("active", PAPER)], indicatorcolor=[("selected", SUCCESS)])
    st.configure("Panel.TCheckbutton", background=PANEL)
    st.configure("Panel.TRadiobutton", background=PANEL)
    st.configure("TNotebook", background=PAPER, borderwidth=0, tabmargins=(0, 0, 0, 0))
    st.configure("TNotebook.Tab", padding=(16, 8), font=BODY, background=SURFACE_MUTED,
                 foreground=MUTED, bordercolor=CARD_RULE, focuscolor=RING)
    st.map("TNotebook.Tab", background=[("selected", PANEL), ("active", HOVER)],
           foreground=[("selected", SUCCESS)], font=[("selected", BODY_B)])
    st.configure("Treeview", font=SMALL, rowheight=px(30), background=PANEL, fieldbackground=PANEL,
                 foreground=INK, bordercolor=CARD_RULE, borderwidth=0)
    st.configure("Treeview.Heading", font=(SANS_SEMI, 9), background=SURFACE_MUTED,
                 foreground=INK, relief="flat", padding=(6, 7), bordercolor=CARD_RULE)
    st.map("Treeview.Heading", background=[("active", HOVER)])
    st.map("Treeview", background=[("selected", "#CCEFE9")], foreground=[("selected", INK)])
    st.configure("Accent.TButton", font=BODY_B, background=SUCCESS, foreground="white",
                 padding=(16, 9), borderwidth=0, focuscolor="white", focusthickness=1)
    st.map("Accent.TButton", background=[("active", "#115E59"), ("pressed", "#134E4A"),
                                         ("disabled", "#9FC9C3")])
    st.configure("TButton", font=BODY, padding=(14, 8), background=PANEL, foreground=INK,
                 bordercolor=CARD_RULE, lightcolor=PANEL, darkcolor=PANEL, borderwidth=1,
                 focuscolor=RING, focusthickness=1)
    st.map("TButton", background=[("active", HOVER), ("pressed", "#D5ECE8")],
           bordercolor=[("focus", RING), ("active", "#9ED9CF")])
    st.configure("Horizontal.TProgressbar", background=SUCCESS, troughcolor=SURFACE_MUTED)
    st.configure("TCombobox", padding=5, arrowsize=14)
    st.configure("TEntry", padding=5)
    root.configure(bg=PAPER)
    root.option_add("*TCombobox*Listbox.font", BODY)
    root.option_add("*Font", BODY)


def on_mousewheel(event):
    """Application-wide wheel handler: scroll the page under the pointer,
    unless the pointer is over a widget that scrolls by itself."""
    try:
        widget = event.widget.winfo_containing(event.x_root, event.y_root)
    except Exception:
        return
    w = widget
    while w is not None:
        if w.winfo_class() in ("Treeview", "Text", "Listbox", "TCombobox"):
            return
        if isinstance(w, ScrollFrame):
            w.scroll(event.delta)
            return
        w = getattr(w, "master", None)


class ScrollFrame(ttk.Frame):
    """A vertically scrolling container; put content in `.body`."""

    def __init__(self, parent, **kw):
        super().__init__(parent, **kw)
        self.canvas = tk.Canvas(self, bg=PAPER, highlightthickness=0, bd=0)
        self.vsb = ttk.Scrollbar(self, orient="vertical", command=self.canvas.yview)
        self.body = ttk.Frame(self.canvas, padding=(28, 20, 28, 28))
        self.body.bind("<Configure>", lambda e: self.canvas.configure(
            scrollregion=self.canvas.bbox("all")))
        self._win = self.canvas.create_window((0, 0), window=self.body, anchor="nw")
        self.canvas.bind("<Configure>", lambda e: self.canvas.itemconfigure(self._win, width=e.width))
        self.canvas.configure(yscrollcommand=self.vsb.set)
        self.canvas.pack(side="left", fill="both", expand=True)
        self.vsb.pack(side="right", fill="y")

    def scroll(self, delta: int):
        self.canvas.yview_scroll(int(-delta / 120) or (-1 if delta > 0 else 1), "units")

    def scroll_top(self):
        self.canvas.yview_moveto(0)


def autowrap(label, parent, margin: int = 12, cap: int | None = None) -> None:
    """Re-wrap a label to the width of its container, so text never runs off the edge
    on narrow windows or at 125-150% Windows scaling. `cap` keeps prose to a readable
    line length on wide screens."""
    def _fit(e, lab=label):
        try:
            if e.width > 50:
                w = max(px(200), e.width - px(margin))
                if cap:
                    w = min(w, px(cap))
                lab.configure(wraplength=w)
        except Exception:
            pass
    try:
        parent.bind("<Configure>", _fit, add="+")
    except Exception:
        pass


def header(parent, title: str, lede: str, tag: str | None = None) -> None:
    if tag:
        tk.Label(parent, text=f" {tag} ", font=(SANS_SEMI, 9), fg=SUCCESS, bg=PAPER,
                 highlightbackground=SUCCESS, highlightthickness=1).pack(anchor="w")
    t = ttk.Label(parent, text=title, font=TITLE, wraplength=px(980), justify="left")
    t.pack(anchor="w", pady=(4, 4))
    autowrap(t, parent, margin=48)
    lab = ttk.Label(parent, text=lede, style="Muted.TLabel", wraplength=px(PROSE_MAX), justify="left",
                    font=LEDE)
    lab.pack(anchor="w", pady=(0, 18))
    autowrap(lab, parent, margin=40, cap=PROSE_MAX + 60)


def note(parent, text: str, kind: str = "note") -> tk.Frame:
    bar, bg = (CONCERN, "#FEF3E6") if kind == "caution" else (SUCCESS, "#E6F4F1")
    f = tk.Frame(parent, bg=bg)
    tk.Frame(f, bg=bar, width=4).pack(side="left", fill="y")
    lab = tk.Label(f, text=text, bg=bg, fg=INK, font=BODY, wraplength=px(900), justify="left",
                   padx=14, pady=10)
    lab.pack(side="left", fill="x", expand=True, anchor="w")
    f.pack(fill="x", pady=(2, 14))
    autowrap(lab, parent, margin=40)
    return f


def section(parent, text: str) -> None:
    ttk.Label(parent, text=text, font=H2).pack(anchor="w", pady=(22, 8))


def para(parent, text: str, muted: bool = False, width: int = 920) -> ttk.Label:
    lab = ttk.Label(parent, text=text, wraplength=px(min(width, PROSE_MAX)), justify="left",
                    style="Muted.TLabel" if muted else "TLabel")
    lab.pack(anchor="w", pady=(0, 8))
    autowrap(lab, parent, margin=12, cap=min(width, PROSE_MAX))
    return lab


class KpiRow(ttk.Frame):
    """Key figures: label, big number, one line of context. Only changes (+/-) are
    coloured; plain context stays neutral, so colour always means something."""

    def __init__(self, parent, items: list[tuple[str, str, str]]):
        super().__init__(parent)
        for i, (label, value, sub) in enumerate(items):
            card = tk.Frame(self, bg=PANEL, highlightbackground=CARD_RULE, highlightthickness=1)
            card.grid(row=0, column=i, sticky="nsew", padx=(0 if i == 0 else 12, 0))
            self.columnconfigure(i, weight=1, uniform="kpi")
            tk.Label(card, text=label, bg=PANEL, fg=MUTED, font=SMALL, anchor="w").pack(
                fill="x", padx=16, pady=(14, 2))
            tk.Label(card, text=value, bg=PANEL, fg=INK, font=KPI_FONT, anchor="w").pack(
                fill="x", padx=16)
            sub = str(sub or " ")
            col = SUCCESS if sub.startswith("+") else (CONCERN if sub.startswith("-") else MUTED)
            sl = tk.Label(card, text=sub, bg=PANEL, fg=col, font=SMALL, anchor="w", justify="left",
                          wraplength=px(260))
            sl.pack(fill="x", padx=16, pady=(2, 14))
            autowrap(sl, card, margin=34)
        self.pack(fill="x", pady=(0, 18))


def settle_charts(widget) -> None:
    """Render every chart inside `widget` at its final width now (used before a page is
    shown, so charts never redraw visibly after the page appears)."""
    stack = [widget]
    while stack:
        w = stack.pop()
        try:
            stack.extend(w.winfo_children())
        except Exception:
            continue
        if isinstance(w, ChartPanel) and getattr(w, "_fig", None) is not None:
            try:
                if not w._laid_out():
                    continue          # hidden tab: drawn later, when it is opened
                if w._pending is not None:
                    w.after_cancel(w._pending)
                    w._pending = None
                tw = w._target_width()
                if getattr(w, "_needs_render", False) or abs(tw - w._last_w) > px(4):
                    w._render(tw)
            except Exception:
                pass


class ChartPanel(ttk.Frame):
    """Shows one Matplotlib figure as a picture rendered at exactly the page width.

    Drawing the picture ourselves, instead of embedding a live Matplotlib canvas, means
    Windows display scaling (125%, 150%) can never squash or clip a chart: text and shapes
    are always scaled together. The picture is redrawn when the window is resized, and a
    labelled button saves the chart as an image."""

    def __init__(self, parent, toolbar: bool = True):
        super().__init__(parent, style="Panel.TFrame")
        self._toolbar = toolbar
        self._fig = None
        self._img = None
        self._label = None
        self._bar = None
        self._last_w = 0
        self._pending = None
        self._needs_render = False
        self.pack(fill="x", pady=(0, 12))
        try:
            parent.bind("<Configure>", self._on_resize, add="+")
        except Exception:
            pass

    def _target_width(self) -> int:
        w = 0
        try:
            w = self.master.winfo_width()
            if w < 300:   # page not laid out yet: estimate cautiously (sidebar, margins, scrollbar)
                w = self.winfo_toplevel().winfo_width() - px(300) - px(140)
        except Exception:
            pass
        if w < 300:
            w = px(1000)
        return int(w - px(8))

    def _laid_out(self) -> bool:
        try:
            return bool(self.winfo_ismapped()) and self.master.winfo_width() > 300
        except Exception:
            return False

    def show(self, fig) -> None:
        """Draw lazily: a chart is rendered once, at its real width, when it is first
        visible (charts on hidden tabs wait until the tab is opened)."""
        self._fig = fig
        self._needs_render = True
        C.apply_display_titles(fig)
        if self._laid_out():
            self._render(self._target_width())
        else:
            try:
                self.bind("<Map>", lambda e: self._render_if_needed(), add="+")
            except Exception:
                pass
        if self._toolbar and self._bar is None:
            self._bar = ttk.Frame(self, style="Panel.TFrame")
            ttk.Button(self._bar, text="Save chart as image", command=self._save).pack(side="left")
            ttk.Button(self._bar, text="Open zoomable view", command=self._zoom).pack(side="left", padx=8)
            self._bar.pack(side="bottom", anchor="w", pady=(6, 0))

    def _render_if_needed(self) -> None:
        if getattr(self, "_needs_render", False) and self._fig is not None:
            if self._pending is not None:
                try:
                    self.after_cancel(self._pending)
                except Exception:
                    pass
            self._pending = self.after_idle(lambda: self._render(self._target_width()))

    def _render(self, width: int) -> None:
        import base64
        import io
        self._pending = None
        if self._fig is None or width < 100:
            return
        self._needs_render = False
        dpi = max(50.0, min(300.0, width / float(self._fig.get_size_inches()[0])))
        buf = io.BytesIO()
        self._fig.savefig(buf, format="png", dpi=dpi, facecolor="white")
        img = tk.PhotoImage(master=self, data=base64.b64encode(buf.getvalue()).decode("ascii"))
        if self._label is None:
            self._label = tk.Label(self, image=img, bg="white", bd=0, highlightthickness=0,
                                   anchor="w")   # if ever too wide, never crop the left (titles)
            self._label.pack(side="top", anchor="w")
            self._label.bind("<Motion>", self._on_motion)
            self._label.bind("<Leave>", lambda e: self._hide_tip())
        else:
            self._label.configure(image=img)
        self._img = img          # keep a reference, or Tk discards the picture
        self._last_w = width
        self._scale = dpi / float(self._fig.get_dpi())   # picture pixels per figure pixel
        self._img_h = img.height()

    def _on_motion(self, event) -> None:
        """Tooltip with exact values for charts that provide them (e.g. the state donut)."""
        if self._fig is None or not hasattr(self._fig, "_lp_hover"):
            return
        try:
            x = event.x / self._scale
            y = (self._img_h - event.y) / self._scale
            text = C.hover_text(self._fig, x, y)
        except Exception:
            text = None
        if not text:
            self._hide_tip()
            return
        if getattr(self, "_tip", None) is None:
            self._tip = tk.Label(self, text="", bg=INK, fg="white", font=SMALL, padx=10, pady=5)
        self._tip.configure(text=text)
        self._tip.place(in_=self._label, x=event.x + px(14), y=event.y + px(10))
        self._tip.lift()

    def _hide_tip(self) -> None:
        tip = getattr(self, "_tip", None)
        if tip is not None:
            tip.place_forget()

    def _on_resize(self, event) -> None:
        if self._fig is None:
            return
        if getattr(self, "_needs_render", False):
            if self._laid_out():
                self._render_if_needed()
            return
        avail = event.width - px(8)
        # redraw whenever the picture is wider than the space (even slightly), or the
        # window has changed width noticeably
        if self._last_w <= avail and abs(avail - self._last_w) < px(40):
            return
        if self._pending is not None:
            try:
                self.after_cancel(self._pending)
            except Exception:
                pass
        self._pending = self.after(150, lambda: self._render(self._target_width()))

    def _zoom(self) -> None:
        """Open the chart in its own window with Matplotlib's full toolbar
        (zoom, pan, back/forward, layout, save)."""
        if self._fig is None:
            return
        try:
            import pickle
            fig = pickle.loads(pickle.dumps(self._fig))   # independent copy for the window
            win = tk.Toplevel(self)
            win.title("Learn-Pathway: chart")
            win.configure(bg=PANEL)
            screen = max(96.0, float(win.winfo_fpixels("1i")))
            wi, hi = fig.get_size_inches()
            # size the window to the chart at its natural size, within the screen
            maxw = int(win.winfo_screenwidth() * 0.85)
            dpi = min(screen, maxw / wi)
            fig.set_dpi(dpi)
            canvas = FigureCanvasTkAgg(fig, master=win)
            canvas.draw()
            tb = NavigationToolbar2Tk(canvas, win, pack_toolbar=False)
            tb.update()
            tb.pack(side="bottom", fill="x")
            canvas.get_tk_widget().pack(fill="both", expand=True)
            win.geometry(f"{int(wi * dpi)}x{int(hi * dpi) + px(48)}")
        except Exception:
            pass

    def _save(self) -> None:
        path = filedialog.asksaveasfilename(defaultextension=".png", initialfile="chart.png",
                                            filetypes=[("PNG image", "*.png")])
        if path and self._fig is not None:
            self._fig.savefig(path, dpi=200, facecolor="white")


Col = tuple  # (key, heading, width, formatter or None)


def fmt_pct(v):
    return "" if pd.isna(v) else f"{v:.0%}"


def fmt_f3(v):
    return "" if pd.isna(v) else f"{v:.3f}"


def fmt_f2(v):
    return "" if pd.isna(v) else f"{v:.2f}"


def fmt_int(v):
    return "" if pd.isna(v) else f"{int(v):,}"


class DataTable(ttk.Frame):
    """Sortable Treeview over a DataFrame, with optional CSV export."""

    def __init__(self, parent, columns: list[Col], height: int = 12, export_name: str | None = None):
        super().__init__(parent, style="Panel.TFrame")
        # a column may carry an optional 5th item: its alignment ("w", "center", "e")
        anchors = {c[0]: c[4] for c in columns if len(c) > 4}
        columns = [tuple(c[:4]) for c in columns]
        self.columns = columns
        self.df = pd.DataFrame()
        keys = [c[0] for c in columns]
        self.tree = ttk.Treeview(self, columns=keys, show="headings", height=height,
                                 selectmode="browse")
        numeric = (fmt_int, fmt_f2, fmt_f3, fmt_pct)
        self._anc = {}
        self._heads = {}
        last = columns[-1][0] if columns else None
        for key, head, width, fmt in columns:
            # Headings line up with their content: text left, numbers right. Columns never
            # shrink below their designed width (text is not silently cut); the table
            # scrolls sideways instead, and only the last column absorbs spare space.
            anc = anchors.get(key, "e" if fmt in numeric else "w")
            self._anc[key] = anc
            self._heads[key] = head
            self.tree.heading(key, text=self._pad(head, anc), anchor=anc,
                              command=lambda k=key: self._sort(k))
            self.tree.column(key, width=px(width), minwidth=px(width), stretch=(key == last),
                             anchor=anc)
        vsb = ttk.Scrollbar(self, orient="vertical", command=self.tree.yview)
        hsb = ttk.Scrollbar(self, orient="horizontal", command=self.tree.xview)
        # Scrollbars appear only when there is more to see; a scrollbar on a table that
        # already shows everything suggests hidden rows that do not exist.
        def _auto(sb):
            def setter(lo, hi):
                try:
                    if float(lo) <= 0.0 and float(hi) >= 1.0:
                        sb.grid_remove()
                    else:
                        sb.grid()
                except Exception:
                    pass
                sb.set(lo, hi)
            return setter
        self.tree.configure(yscrollcommand=_auto(vsb), xscrollcommand=_auto(hsb))
        self.tree.grid(row=0, column=0, sticky="nsew")
        vsb.grid(row=0, column=1, sticky="ns")
        hsb.grid(row=1, column=0, sticky="ew")
        self.columnconfigure(0, weight=1)
        self.rowconfigure(0, weight=1)
        self.tree.tag_configure("odd", background="#F6FBFA")
        self._sort_state: dict[str, bool] = {}
        if export_name:
            ttk.Button(self, text="Export table to CSV",
                       command=lambda: self.export(export_name)).grid(row=2, column=0, sticky="w", pady=(6, 0))
        self.pack(fill="both", expand=True, pady=(0, 12))

    @staticmethod
    def _pad(text, anchor: str) -> str:
        """Cell padding: Treeview has none, so neighbouring columns would touch."""
        t = "" if text is None else str(text)
        if anchor == "e":
            return t + "   "
        if anchor == "w":
            return "  " + t
        return t

    def load(self, df: pd.DataFrame) -> None:
        self.df = df.reset_index(drop=True)
        self.tree.delete(*self.tree.get_children())
        for i, row in self.df.iterrows():
            vals = []
            for key, _, _, fmt in self.columns:
                v = row.get(key, "")
                v = fmt(v) if fmt else ("" if (not isinstance(v, str) and pd.isna(v)) else v)
                vals.append(self._pad(v, self._anc.get(key, "w")))
            self.tree.insert("", "end", iid=str(i), values=vals, tags=("odd",) if i % 2 else ())

    def _sort(self, key: str) -> None:
        if key not in self.df.columns:
            return
        asc = not self._sort_state.get(key, False)
        self._sort_state[key] = asc
        # show which column is sorted, and which way: up = smallest first, down = largest first
        for k, h in self._heads.items():
            txt = h + ("  \u2191" if asc else "  \u2193") if k == key else h
            self.tree.heading(k, text=self._pad(txt, self._anc.get(k, "w")))
        self.load(self.df.sort_values(key, ascending=asc, kind="mergesort"))

    def selected(self) -> pd.Series | None:
        sel = self.tree.selection()
        return self.df.loc[int(sel[0])] if sel else None

    def on_double(self, fn) -> None:
        self.tree.bind("<Double-1>", lambda e: fn())

    def export(self, name: str) -> None:
        path = filedialog.asksaveasfilename(defaultextension=".csv", initialfile=f"{name}.csv",
                                            filetypes=[("CSV file", "*.csv")])
        if path:
            self.df.to_csv(path, index=False)


class PathwayStrip(tk.Canvas):
    """Week-by-week tiles coloured by engagement state, with hover names."""

    def __init__(self, parent, short: list[str]):
        self.TILE, self.GAP = px(26), px(3)
        super().__init__(parent, height=px(74), bg=PAPER, highlightthickness=0)
        self.short = short
        self.colors = C.state_colors(len(short))
        self.tip = self.create_text(0, px(66), text="", anchor="w", font=SMALL, fill=MUTED)
        self.pack(fill="x", pady=(2, 6))

    def draw(self, states: list[int]) -> None:
        self.delete("tile")
        for w, s in enumerate(states):
            x = w * (self.TILE + self.GAP)
            col = self.colors[int(s)] if s is not None and int(s) >= 0 else RULE
            name = self.short[int(s)] if s is not None and int(s) >= 0 else "no data"
            tag = f"t{w}"
            self.create_rectangle(x, px(8), x + self.TILE, px(8) + self.TILE, fill=col, outline="",
                                  tags=("tile", tag))
            self.create_text(x + self.TILE // 2, px(46), text=str(w), font=(SANS, 8),
                             fill=MUTED, tags="tile")
            self.tag_bind(tag, "<Enter>", lambda e, w=w, n=name, s=s:
                          self.itemconfigure(self.tip, text=f"Week {w}: S{int(s) + 1} {n}"))
            self.tag_bind(tag, "<Leave>", lambda e: self.itemconfigure(self.tip, text=""))


def legend(parent, short: list[str]) -> None:
    f = ttk.Frame(parent)
    for i, (c, s) in enumerate(zip(C.state_colors(len(short)), short)):
        tk.Label(f, bg=c, width=2).pack(side="left", padx=(0 if i == 0 else 12, 4))
        ttk.Label(f, text=f"S{i + 1} {s}", font=SMALL).pack(side="left")
    f.pack(anchor="w", pady=(0, 4))


def text_block(parent, height: int = 8) -> ScrolledText:
    t = ScrolledText(parent, height=height, font=(MONO, 9), bg=PANEL, fg=INK, relief="flat",
                     wrap="word", highlightthickness=1, highlightbackground=RULE)
    t.pack(fill="both", expand=True, pady=(0, 10))
    return t


def labeled_combo(parent, label: str, values: list, width: int = 18, default=None) -> ttk.Combobox:
    f = ttk.Frame(parent)
    ttk.Label(f, text=label, font=SMALL, style="Muted.TLabel").pack(anchor="w")
    cb = ttk.Combobox(f, values=values, state="readonly", width=width)
    if values:
        cb.set(default if default is not None else values[0])
    cb.pack(anchor="w")
    f.pack(side="left", padx=(0, 18))
    return cb


def radio_row(parent, label: str, options: list[tuple[str, object]], var: tk.Variable,
              command=None) -> ttk.Frame:
    f = ttk.Frame(parent)
    ttk.Label(f, text=label, font=SMALL, style="Muted.TLabel").pack(anchor="w")
    inner = ttk.Frame(f)
    for text, value in options:
        ttk.Radiobutton(inner, text=text, value=value, variable=var, command=command).pack(
            side="left", padx=(0, 10))
    inner.pack(anchor="w")
    f.pack(side="left", padx=(0, 18))
    return f


def badge(parent, level: str) -> tk.Label:
    return tk.Label(parent, text=f"  {level}  ", bg=LEVEL_COLORS.get(level, MUTED), fg="white",
                    font=(SANS_SEMI, 9))
