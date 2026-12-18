#!/usr/bin/env python3
"""Translate the game executable or a game DLL with the preserved MT8 AVX/EVEX translator."""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
candidates = [ROOT / "framework", ROOT.parent, Path("/Users/crimson/Documents/MacTech8/AVXDevelopment/Reports/MT8_V14A168/framework-integration/MacTech-8-Recomp")]
framework = next((path for path in candidates if (path / "win64/tools/mt8/recomp64.py").is_file()), None)
if framework is None:
    sys.exit("error: could not locate framework/win64/tools/mt8/recomp64.py beside the project")
translator = framework / "win64/tools/mt8/recomp64.py"
os.execv(sys.executable, [sys.executable, str(translator), *sys.argv[1:]])
