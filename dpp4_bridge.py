#!/usr/bin/env python3
"""
Canon Digital Photo Professional 4 (DPP 4) Native SDK & Automation Bridge.

Uses dpp4_bridge.ps1 -> Canon DapServiceFramework.dll on Windows to:
1. Write genuine binary Canon `.dr4` recipe files alongside Top Picks photos.
2. Apply the AI/user recipe directly via Canon's image processing pipeline,
   embed the recipe into a working copy (`<stem>_DPP4.<ext>`), and batch-render
   a full Canon-developed output JPEG (`DPP4_Edited_<stem>.JPG`).
3. Detect hung windowless `Dpp4Main.exe` background instances that hold Canon's
   single-instance mutex and block `Dpp4.exe` windows from opening, and
   safely launch `Dpp4.exe` when requested.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any


BRIDGE_SCRIPT_PATH = Path(__file__).resolve().parent / "dpp4_bridge.ps1"


def _normalize_recipe(recipe: dict[str, Any] | None) -> dict[str, Any]:
    r = recipe or {}
    return {
        "brightness": float(r.get("brightness", 0.0) or 0.0),
        "pictureStyle": str(r.get("pictureStyle", "Fine Detail") or "Fine Detail"),
        "whiteBalanceMode": str(r.get("whiteBalanceMode", "Color Temperature") or "Color Temperature"),
        "colorTempK": float(r.get("colorTempK", 5400) or 5400),
        "wbShiftAB": float(r.get("wbShiftAB", 0) or 0),
        "wbShiftGM": float(r.get("wbShiftGM", 0) or 0),
        "contrast": float(r.get("contrast", 0) or 0),
        "shadow": float(r.get("shadow", 0) or 0),
        "highlight": float(r.get("highlight", 0) or 0),
        "colorTone": float(r.get("colorTone", 0) or 0),
        "colorSaturation": float(r.get("colorSaturation", 0) or 0),
        "alo": str(r.get("alo", "Standard") or "Standard"),
        "unsharpStrength": float(r.get("unsharpStrength", 5) or 5),
        "unsharpFineness": float(r.get("unsharpFineness", 3) or 3),
        "unsharpThreshold": float(r.get("unsharpThreshold", 2) or 2),
        "nrLuminance": float(r.get("nrLuminance", 1) or 1),
        "nrChrominance": float(r.get("nrChrominance", 2) or 2),
    }


def _parse_bridge_stdout(stdout: str) -> dict[str, Any] | None:
    for line in reversed((stdout or "").splitlines()):
        stripped = line.strip()
        if stripped.startswith("DPP4_BRIDGE_JSON:"):
            payload = stripped[len("DPP4_BRIDGE_JSON:"):].strip()
            try:
                return json.loads(payload)
            except Exception:
                return None
    return None


def execute_dpp4_bridge(
    dpp4_exe: Path | None,
    source_path: Path | None,
    top_dir: Path | None,
    recipe: dict[str, Any] | None,
    apply_engine: bool = True,
    open_gui: bool = True,
    restart_hung_dpp4: bool = False,
    gui_target: str | None = None,
    timeout_sec: int = 45,
) -> dict[str, Any]:
    """
    Runs `dpp4_bridge.ps1` with a structured JSON config file and returns parsed status.
    Safe cross-platform: returns structured error/mock info when not running on Windows.
    """
    if sys.platform != "win32":
        return {
            "success": False,
            "platformSupported": False,
            "error": "Canon DPP 4 SDK automation is only available on Windows.",
            "engine": {"attempted": False, "succeeded": False},
            "guiOpened": False,
            "blockedByHungProcess": False,
            "hungPids": [],
        }

    if not dpp4_exe or not dpp4_exe.exists():
        return {
            "success": False,
            "platformSupported": True,
            "error": "Canon Digital Photo Professional 4 (Dpp4.exe) was not found on this PC.",
            "engine": {"attempted": False, "succeeded": False},
            "guiOpened": False,
            "blockedByHungProcess": False,
            "hungPids": [],
        }

    if not BRIDGE_SCRIPT_PATH.exists():
        return {
            "success": False,
            "platformSupported": True,
            "error": f"Bridge script missing: {BRIDGE_SCRIPT_PATH}",
            "engine": {"attempted": False, "succeeded": False},
            "guiOpened": False,
            "blockedByHungProcess": False,
            "hungPids": [],
        }

    dr4_path = ""
    embedded_copy_path = ""
    rendered_jpg_path = ""
    if source_path and top_dir:
        stem = source_path.stem
        dr4_path = str(top_dir / f"{stem}.dr4")
        embedded_copy_path = str(top_dir / f"{stem}_DPP4{source_path.suffix}")
        rendered_jpg_path = str(top_dir / f"DPP4_Edited_{stem}.JPG")

    cfg = {
        "dppDir": str(dpp4_exe.parent),
        "sourcePath": str(source_path) if source_path else "",
        "dr4Path": dr4_path,
        "embeddedCopyPath": embedded_copy_path,
        "renderedJpgPath": rendered_jpg_path,
        "applyEngine": bool(apply_engine and source_path),
        "openGui": bool(open_gui),
        "restartHungDpp4": bool(restart_hung_dpp4),
        "guiTarget": gui_target or (str(source_path) if source_path else (str(top_dir) if top_dir else "")),
        "recipe": _normalize_recipe(recipe),
    }

    tmp_cfg = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            suffix="_dpp4_cfg.json",
            delete=False,
            encoding="utf-8",
        ) as tf:
            json.dump(cfg, tf, indent=2)
            tmp_cfg = tf.name

        proc = subprocess.run(
            [
                "powershell",
                "-NoProfile",
                "-STA",
                "-ExecutionPolicy",
                "Bypass",
                "-File",
                str(BRIDGE_SCRIPT_PATH),
                "-ConfigPath",
                tmp_cfg,
            ],
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        parsed = _parse_bridge_stdout(proc.stdout)
        if parsed is None:
            return {
                "success": False,
                "platformSupported": True,
                "error": (proc.stderr or proc.stdout or f"Bridge exited with code {proc.returncode}").strip()[:600],
                "engine": {"attempted": bool(apply_engine), "succeeded": False},
                "guiOpened": False,
                "blockedByHungProcess": False,
                "hungPids": [],
            }
        parsed["platformSupported"] = True
        return parsed
    except subprocess.TimeoutExpired:
        return {
            "success": False,
            "platformSupported": True,
            "error": f"Canon DPP 4 bridge timed out after {timeout_sec}s.",
            "engine": {"attempted": bool(apply_engine), "succeeded": False},
            "guiOpened": False,
            "blockedByHungProcess": False,
            "hungPids": [],
        }
    except Exception as exc:
        return {
            "success": False,
            "platformSupported": True,
            "error": str(exc),
            "engine": {"attempted": bool(apply_engine), "succeeded": False},
            "guiOpened": False,
            "blockedByHungProcess": False,
            "hungPids": [],
        }
    finally:
        if tmp_cfg and os.path.exists(tmp_cfg):
            try:
                os.unlink(tmp_cfg)
            except Exception:
                pass
