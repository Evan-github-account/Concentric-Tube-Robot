"""
Concentric Tube Robot (3 tubes, 6 DOF) - entry point.

Project layout (details in README.md)
  core/    kinematics: forward model + stability (ctr_model), inverse kinematics (ctr_ik),
           confined-space insertion (ctr_insert)
  neural/  neural-network forward / inverse kinematics (ctr_nn)
  gui/     Tkinter interface (app = main window, tabs/ = one module per tab)
  data/    settings written by the programs (tubes.json, model.json, channel.json, ...)
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

if __name__ == "__main__":
    # Everything below runs only in the GUI process. Worker processes for the data
    # generation (multiprocessing, spawn) also import this file, as __mp_main__:
    # they must not load the GUI / torch or reopen the log file.
    import multiprocessing
    multiprocessing.freeze_support()

    # Under pythonw.exe there is no console: send output/errors to a log file
    if sys.stderr is None:
        _log = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "main.log"),
                    "w", encoding="utf-8", buffering=1)
        sys.stdout = sys.stderr = _log

    from gui.app import main

    main()
