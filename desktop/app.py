"""Learn-Pathway Desktop: main window, navigation and page management."""
from __future__ import annotations

import os
import subprocess
import sys
import tkinter as tk
from pathlib import Path
from tkinter import messagebox, ttk

from pathways.artifacts import ArtifactStore, _load

from . import widgets as W
from .paths import artifacts_dir, icon_path, user_root

APP_NAME = "Learn-Pathway"
APP_SUBTITLE = "Early detection of ineffective learning pathways"

# Three groups instead of six: what tutors use, what the research found, and the study/data.
# Every page is still listed; only the grouping and order changed.
NAV = [
    ("Tutor workspace", [("overview", "Overview"), ("support", "Learners to support"),
                         ("profile", "Learner profile")]),
    ("Research findings", [("pathways", "Learning pathways (RQ1)"),
                           ("states", "Engagement states (RQ2)"),
                           ("detection", "Early detection (RQ3)"),
                           ("fairness", "Fairness audit"),
                           ("evaluation", "Usability and usefulness (RQ4)")]),
    ("Study and data", [("import", "Import data and run"), ("data", "Data and method"),
                        ("about", "Ethics and limitations")]),
]
NAV_SELECTED = "#1D6A63"      # white text 6.4:1
NAV_ACCENT = "#5EEAD4"        # accent bar 4.3:1 on the selected row
BADGE_BG, BADGE_FG = "#FBBF24", "#422006"   # 5.7:1 against the sidebar, text 8.7:1


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        W.set_scale(self)
        self.title(f"{APP_NAME}  |  {APP_SUBTITLE}")
        sw, sh = self.winfo_screenwidth(), self.winfo_screenheight()
        w, h = min(W.px(1400), int(sw * 0.94)), min(W.px(880), int(sh * 0.88))
        self.geometry(f"{w}x{h}+{max(0, (sw - w) // 2)}+{max(0, (sh - h) // 3)}")
        self.minsize(min(W.px(1000), sw), min(W.px(640), sh))
        try:
            self.iconbitmap(default=str(icon_path()))
        except Exception:
            pass
        W.apply_theme(self)
        self.store = ArtifactStore(artifacts_dir())
        self.session: dict = {}            # e.g. selected learner for the profile page
        self.pages: dict[str, tk.Widget] = {}
        self.nav_buttons: dict[str, tk.Label] = {}
        self.current: str | None = None
        self._build_shell()
        self.bind_all("<MouseWheel>", W.on_mousewheel)
        self.protocol("WM_DELETE_WINDOW", self._on_close)
        self.show("overview" if self.store.ready() else "import")

    # ------------------------------------------------------------- layout --
    def _build_shell(self):
        side = tk.Frame(self, bg=W.SIDEBAR, width=W.px(300))
        side.pack(side="left", fill="y")
        side.pack_propagate(False)
        self._icons = {}
        brand = tk.Frame(side, bg=W.SIDEBAR)
        brand.pack(fill="x", padx=18, pady=(20, 6))
        try:  # app logo beside the name
            import base64
            import io
            from PIL import Image
            from .paths import resource_root
            lp = resource_root() / "desktop" / "assets" / "learn-pathway.png"
            if not lp.exists():
                lp = Path(__file__).resolve().parent / "assets" / "learn-pathway.png"
            im = Image.open(lp).convert("RGBA").resize((W.px(36), W.px(36)), Image.LANCZOS)
            buf = io.BytesIO()
            im.save(buf, format="PNG")
            self._logo = tk.PhotoImage(master=self, data=base64.b64encode(buf.getvalue()).decode("ascii"))
            tk.Label(brand, image=self._logo, bg=W.SIDEBAR).pack(side="left", padx=(0, 10))
        except Exception:
            pass
        words = tk.Frame(brand, bg=W.SIDEBAR)
        words.pack(side="left", fill="x")
        tk.Label(words, text=APP_NAME, bg=W.SIDEBAR, fg="white", font=(W.DISPLAY_SEMI, 15),
                 anchor="w").pack(fill="x")
        tk.Label(words, text="Early detection of ineffective\nlearning pathways", bg=W.SIDEBAR,
                 fg=W.SIDEBAR_LABEL, font=W.SMALL, anchor="w", justify="left").pack(fill="x")
        for section, items in NAV:
            tk.Label(side, text=section.upper(), bg=W.SIDEBAR, fg=W.SIDEBAR_LABEL,
                     font=(W.SANS_SEMI, 8), anchor="w").pack(fill="x", padx=22, pady=(16, 4))
            for key, label in items:
                try:
                    from . import icons as I
                    self._icons[key] = (I.photo(self, key, W.px(18), W.SIDEBAR_TEXT),
                                        I.photo(self, key, W.px(18), "#FFFFFF"))
                except Exception:
                    self._icons[key] = (None, None)
                # A label that behaves like a button: reachable with Tab, visible focus ring,
                # activated with Enter or Space as well as the mouse.
                b = tk.Label(side, text="  " + label, bg=W.SIDEBAR, fg=W.SIDEBAR_TEXT, font=W.BODY,
                             anchor="w", padx=14, pady=8, cursor="hand2", takefocus=1,
                             highlightthickness=2, highlightbackground=W.SIDEBAR,
                             highlightcolor=W.SIDEBAR_RING)
                if self._icons[key][0] is not None:
                    b.configure(image=self._icons[key][0], compound="left")
                b.pack(fill="x", padx=10, pady=1)
                b.bind("<Button-1>", lambda e, k=key: self.show(k))
                b.bind("<Return>", lambda e, k=key: self.show(k))
                b.bind("<space>", lambda e, k=key: self.show(k))
                b.bind("<Enter>", lambda e, k=key: self._hover(k, True))
                b.bind("<Leave>", lambda e, k=key: self._hover(k, False))
                self.nav_buttons[key] = b
        self.nav_accent = tk.Frame(side, bg=NAV_ACCENT, width=W.px(4))
        # Count badge on "Learners to support": how many need priority contact at week 8
        self.badge = tk.Label(side, text="", bg=BADGE_BG, fg=BADGE_FG, font=(W.SANS_SEMI, 8),
                              padx=7, pady=1, cursor="hand2")
        self.badge.bind("<Button-1>", lambda e: self.show("support"))
        self.status = tk.Label(side, text="", bg=W.SIDEBAR, fg=W.SIDEBAR_LABEL, font=(W.SANS, 8),
                               wraplength=W.px(250), justify="left", anchor="w")
        self.status.pack(side="bottom", fill="x", padx=22, pady=(10, 16))
        tk.Frame(side, bg="#2A6B65", height=1).pack(side="bottom", fill="x", padx=22)
        self.main = ttk.Frame(self)
        self.main.pack(side="left", fill="both", expand=True)
        self.update_status()

    def _hover(self, key, on):
        if key != self.current:
            self.nav_buttons[key].configure(bg=W.SIDEBAR_HOVER if on else W.SIDEBAR,
                                            highlightbackground=W.SIDEBAR_HOVER if on else W.SIDEBAR)

    def _update_badge(self):
        try:
            nav = self.nav_buttons.get("support")
            n = 0
            if self.store.ready():
                sl = self.store.table("support_list")
                weeks = sorted(sl["cutoff_week"].unique())
                wk = 8 if 8 in weeks else weeks[len(weeks) // 2]
                n = int(((sl["cutoff_week"] == wk) & (sl["support_level"] == "Priority contact")).sum())
            if nav is not None and n > 0:
                self.badge.configure(text=str(n))
                self.badge.place(in_=nav, relx=1.0, x=-W.px(10), rely=0.5, anchor="e")
                self.badge.lift()
            else:
                self.badge.place_forget()
        except Exception:
            try:
                self.badge.place_forget()
            except Exception:
                pass

    def update_status(self):
        self._update_badge()
        if self.store.ready():
            m = self.store.manifest()
            src = m["data_source"]
            extra = "\nDemo data: not research findings." if src.startswith("Demonstration") else ""
            self.status.configure(text=f"Data: {src}\nResults: {m['created_at'].replace('T', ' ')}"
                                       f"\nConfig {m['config_hash']}{extra}")
        else:
            self.status.configure(text="No results yet.\nStart with 'Import data and run'.")

    # ---------------------------------------------------------- navigation --
    def show(self, key: str):
        from . import pages
        imp = self.pages.get("import")
        if key != "import" and imp is not None and getattr(imp, "running", False):
            messagebox.showinfo(APP_NAME, "The analysis is still running. When it finishes, "
                                          "every results page shows the new results.")
            return
        if key != "import" and not self.store.ready():
            key = "import"
        for k, b in self.nav_buttons.items():
            on = k == key
            b.configure(bg=NAV_SELECTED if on else W.SIDEBAR,
                        fg="white" if on else W.SIDEBAR_TEXT,
                        highlightbackground=NAV_SELECTED if on else W.SIDEBAR,
                        font=W.BODY_B if on else W.BODY)
            ic = self._icons.get(k, (None, None))
            if ic[0] is not None:
                b.configure(image=ic[1] if on else ic[0])
        try:  # accent bar on the left edge of the selected item
            sel = self.nav_buttons.get(key)
            if sel is not None:
                self.nav_accent.place(in_=sel, x=0, rely=0.15, relheight=0.7, width=W.px(4))
                self.nav_accent.lift()
        except Exception:
            pass
        # Smooth switching: the current page stays visible while the next one is built
        # and laid out underneath it at its real size; then it is raised in one step.
        old = self.pages.get(self.current) if self.current else None
        if key not in self.pages or key == "profile":
            if key in self.pages:
                if self.pages[key] is old:
                    old = None
                self.pages[key].destroy()
            try:
                self.configure(cursor="watch")
                self.update_idletasks()
                self.pages[key] = pages.PAGES[key](self.main, self)
            except Exception as exc:  # show a readable error instead of a blank screen
                import traceback
                traceback.print_exc()
                messagebox.showerror(APP_NAME, f"Could not open this page:\n{exc}")
                return
            finally:
                self.configure(cursor="")
        new = self.pages[key]
        try:
            new.place(in_=self.main, x=0, y=0, relwidth=1, relheight=1)
            if old is not None and old is not new:
                new.lower(old)
            self.update_idletasks()
            W.settle_charts(new)          # redraw charts at the real width before showing
            self.update_idletasks()
        except Exception:
            pass
        new.lift()
        if old is not None and old is not new:
            try:
                old.place_forget()
                old.pack_forget()
            except Exception:
                pass
        self.current = key

    def results_changed(self):
        """Called after a new analysis: drop cached tables and rebuild pages."""
        _load.cache_clear()
        for k, p in list(self.pages.items()):
            if k != "import":
                p.destroy()
                del self.pages[k]
        self.session.clear()
        self.update_status()

    def open_folder(self, path=None):
        path = str(path or user_root())
        if sys.platform.startswith("win"):
            os.startfile(path)  # noqa: S606
        elif sys.platform == "darwin":
            subprocess.Popen(["open", path])
        else:
            subprocess.Popen(["xdg-open", path])

    def _on_close(self):
        imp = self.pages.get("import")
        if imp is not None and getattr(imp, "running", False):
            if not messagebox.askyesno(APP_NAME, "An analysis is still running. Stop it and quit?"):
                return
            imp.runner.cancel()
        self.destroy()


def main():
    try:  # crisp text on high-DPI Windows screens
        import ctypes
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        pass
    app = App()
    app.mainloop()
