"""The rules every tab follows (mixin of gui.app.App).

Long computations (tasks)
  * run in a background thread: the window stays responsive;
  * one task at a time; starting another while one runs is refused with a message
    (a replay is stopped instead);
  * progress and elapsed time are shown in the status bar;
  * every tab's  ■ Stop  stops the running task (computations stop after the current
    step, replays at once);
  * while a task runs, every action button is disabled except  ■ Stop.

Action rows
  One row per section, built by _actions(), always in this order:
      ▶ <main action>   ■ Stop   Replay   Joint plot   Export ...   Clear
  (only the buttons a section needs; "..." = opens a dialog).

Settings sections (Tube Config, Model, Insertion channel)
  Apply   Defaults   [● not applied]  - the marker shows after an edit until Apply.

Layout of every tab
  input sections -> options -> action row -> result text -> help text (gray).
"""
from __future__ import annotations

import threading
import time
import tkinter as tk
from tkinter import messagebox, ttk

from gui.common import GRAY

RESULT_FONT = ("Consolas", 9)
DIRTY_COLOR = "#e8590c"


class Task:
    """A running task: `stop` is set by ■ Stop; report() hands progress to the GUI
    thread (thread-safe: the GUI thread only reads)."""

    def __init__(self, name: str, animation: bool = False):
        self.name = name
        self.animation = animation
        self.stop = threading.Event()
        self.t0 = time.perf_counter()
        self.text = ""
        self.data: dict = {}
        self.ver = 0
        self.job = None              # pending Tk after() of an animation

    def report(self, text: str | None = None, **data):
        if text is not None:
            self.text = text
        self.data.update(data)
        self.ver += 1

    @property
    def stopped(self) -> bool:
        return self.stop.is_set()

    @property
    def elapsed(self) -> float:
        return time.perf_counter() - self.t0


class TaskMixin:
    def _task_setup(self):
        self.task: Task | None = None
        self._action_buttons: list[tuple[ttk.Button, str]] = []   # (button, kind)

    # ------------------------------------------------------------ tasks
    def busy(self, quiet: bool = False) -> bool:
        """True (and a message, unless quiet) if a computation is running.
        A running replay does not count: starting something stops it."""
        t = self.task
        if t is None:
            return False
        if t.animation:
            self.stop_task()
            return False
        if not quiet:
            messagebox.showinfo("Busy", f"'{t.name}' is still running.\n"
                                        "Press  ■ Stop  or wait until it has finished.")
        return True

    def start_task(self, name: str, work, on_progress=None, on_done=None,
                   interval: int = 60) -> Task | None:
        """Run work(task) in a background thread.
        on_progress(task): GUI thread, whenever task.report() was called.
        on_done(task, result, error): GUI thread, at the end (also after Stop or an
        error; error is None or the exception, already shown to the user).
        Returns the task, or None if another computation is running."""
        if self.busy():
            return None
        task = self.task = Task(name)
        self._set_busy(True)
        box: dict = {}

        def target():
            try:
                box["result"] = work(task)
            except Exception as e:      # reported in the GUI thread
                box["error"] = e

        th = threading.Thread(target=target, daemon=True)
        seen = {"ver": -1}

        def progress():
            if task.ver != seen["ver"]:
                seen["ver"] = task.ver
                if on_progress is not None:
                    on_progress(task)
            self.status.set(f"{name}: {task.text or 'running'} ... ({task.elapsed:.0f} s)")

        def poll():
            alive = th.is_alive()       # read first: no progress can be missed at the end
            progress()
            if alive:
                self.root.after(interval, poll)
                return
            self.task = None
            self._set_busy(False)
            err = box.get("error")
            dt = task.elapsed
            if err is not None:
                self.status.set(f"{name} failed ({dt:.1f} s).")
                messagebox.showerror(name, str(err))
            elif task.stopped:
                self.status.set(f"{name} stopped ({dt:.1f} s).")
            else:
                self.status.set(f"{name} finished ({dt:.1f} s).")
            if on_done is not None:
                on_done(task, box.get("result"), err)

        th.start()
        self.root.after(interval, poll)
        return task

    def start_animation(self, name: str, frames, show, interval: int = 60) -> Task | None:
        """Replay: show(frame) for every frame, in the GUI thread, `interval` ms apart.
        Counts as a task (■ Stop ends it)."""
        if self.busy():
            return None
        frames = list(frames)
        task = self.task = Task(name, animation=True)
        self._set_busy(True)

        def step(k):
            task.job = None
            if task.stopped or k >= len(frames):
                if self.task is task:
                    self.task = None
                    self._set_busy(False)
                self.status.set(f"{name} {'stopped' if task.stopped else 'finished'}.")
                return
            show(frames[k])
            self.status.set(f"{name}: {k + 1}/{len(frames)}")
            task.job = self.root.after(interval, step, k + 1)

        step(0)
        return task

    def stop_task(self):
        """■ Stop: ask the running task to stop (a replay stops at once)."""
        t = self.task
        if t is None:
            return
        t.stop.set()
        if t.animation:
            if t.job is not None:
                self.root.after_cancel(t.job)
                t.job = None
            self.task = None
            self._set_busy(False)
            self.status.set(f"{t.name} stopped.")
        else:
            self.status.set(f"{t.name}: stopping after the current step ...")

    def _set_busy(self, on: bool):
        for b, kind in self._action_buttons:
            try:
                if kind == "stop":
                    b.configure(state="normal" if on else "disabled")
                else:
                    b.configure(state="disabled" if on else "normal")
            except tk.TclError:          # widget destroyed
                pass
        self.root.config(cursor="watch" if on and self.task and not self.task.animation
                         else "")

    # ------------------------------------------------------------ layout helpers
    def _actions(self, parent, row: int, buttons, columnspan: int = 4, per_row: int = 3):
        """The action row of a section.  buttons: (text, command[, kind]) with kind
        'run' (default; disabled while a task runs) or 'stop'.  A text starting with
        '▶' is the main action; 'Stop' gets the shared stop command if command is None.
        Returns the frame."""
        f = ttk.Frame(parent)
        f.grid(row=row, column=0, columnspan=columnspan, sticky="w", pady=(8, 0))
        for k, spec in enumerate(buttons):
            text, cmd = spec[0], spec[1]
            kind = spec[2] if len(spec) > 2 else ("stop" if text.endswith("Stop") else "run")
            if kind == "stop" and cmd is None:
                cmd = self.stop_task
            b = ttk.Button(f, text=text, command=cmd, width=max(9, len(text) + 1))
            b.grid(row=k // per_row, column=k % per_row, padx=2, pady=1, sticky="ew")
            if kind == "stop":
                b.configure(state="disabled" if self.task is None else "normal")
            self._action_buttons.append((b, kind))
        return f

    def _result(self, parent, row: int, columnspan: int = 4) -> tk.StringVar:
        """The result text of a section (monospace)."""
        var = tk.StringVar()
        ttk.Label(parent, textvariable=var, font=RESULT_FONT, justify="left").grid(
            row=row, column=0, columnspan=columnspan, sticky="w", pady=(8, 0))
        return var

    @staticmethod
    def _help(parent, row: int, text: str, columnspan: int = 4):
        """Gray help text (at the bottom of a section / tab)."""
        ttk.Label(parent, text=text, foreground=GRAY, justify="left").grid(
            row=row, column=0, columnspan=columnspan, sticky="w", pady=(8, 0))

    def _settings_actions(self, parent, row: int, apply, defaults, vars_=(), extra=(),
                          columnspan: int = 4, per_row: int = 3):
        """Apply / Defaults (+ extra buttons) and the '● not applied' marker, which
        shows when one of vars_ (tk variables) changes and hides after a successful
        Apply (apply() returning False = invalid input: the marker stays) or Defaults.
        Returns (frame, mark_dirty, mark_clean)."""
        def do_apply():
            if apply() is not False:
                clean()

        def do_defaults():
            if defaults() is not False:
                clean()

        f = self._actions(parent, row, [("Apply", do_apply), ("Defaults", do_defaults),
                                        *extra], columnspan, per_row)
        mark = tk.Label(f, text="", fg=DIRTY_COLOR, font=("Segoe UI", 9, "bold"))
        n = 2 + len(extra)
        mark.grid(row=(n - 1) // per_row, column=per_row if n > per_row else n, padx=(6, 0),
                  sticky="w")

        def dirty(*_):
            mark.configure(text="● not applied")

        def clean():
            mark.configure(text="")

        for v in vars_:
            v.trace_add("write", dirty)
        return f, dirty, clean
