"""Entry point of the motor control window (run_motor.bat starts this).
Separate from the simulator (main.py)."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Under pythonw.exe there is no console: send output/errors to a log file
if sys.stderr is None:
    _log = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "motor_ui.log"),
                "w", encoding="utf-8", buffering=1)
    sys.stdout = sys.stderr = _log

from motor.ui import main  # noqa: E402

if __name__ == "__main__":
    main()
