# Photo Organizer App (Expert Focus Engine & RAW/JPG Deduplicator)

A local Windows desktop web application for photographers to automatically deduplicate `RAW + JPG` shoots, evaluate optical focus and edge acutance like a human expert, pick the sharpest winner from continuous drive-mode bursts, and stage curated keepers for Google Photos.

---

## ✨ Key Features

1. **Expert Out-of-Focus & Optical Acutance Engine (`app.py`)**
   - **Inverse PSF Edge Acutance ($\frac{|\nabla^2 I|}{|\nabla I|} \propto \frac{1}{\sigma}$)**: Distinguishes razor-sharp 1–2px optical focus from smeared defocus blur regardless of edge contrast.
   - **ISO / Sensor Noise-Floor Subtraction**: Estimates high-ISO sensor grain via a $3\times 3$ median residual and subtracts it before scoring focus so grainy out-of-focus photos never fake sharpness.
   - **64-Tile ($8\times 8$) Bokeh-Safe Subject Grid**: Isolates small in-focus subjects (portraits, wildlife, macro) against $85\%+$ creamy background bokeh.
   - **Portrait Face & Eye Priority Focus**: Uses OpenCV Haar Cascades to verify foreground face and eye sharpness, catching back-focused portraits where the background is sharp but the subject's face is soft.
   - **Shutter Shake & Exposure Rules**: Cross-checks EXIF shutter speed against lens focal length ($1/\text{focal length}$ rule), directional motion smear, blackouts, and blown highlights.

2. **Full EXIF Sub-IFD & Pure-Python RAW Preview Decoder**
   - Reads EXIF Sub-IFD (`0x8769`) tags (`DateTimeOriginal`, `SubsecTimeOriginal`, `ExposureTime`, `FNumber`, `ISOSpeedRatings`, `FocalLength`, `LensModel`).
   - Extracts full-size embedded JPEG previews directly from `.CR3`, `.CR2`, `.NEF`, `.ARW`, and `.DNG` files without requiring external binary codecs.

3. **6-Step Curated Workflow**
   - **Step 1 — Folder Selection**: Native Windows Explorer folder picker + strictness profile (`Lenient`, `Balanced`, `Strict`).
   - **Step 2 — RAW + JPG Deduplication**: Links identical `.CR3`/`.NEF`/`.ARW` + `.JPG` captures so they are never double-counted as fake bursts.
   - **Step 3 — Burst & Focus Analysis**: Groups sub-second continuous bursts, highlights the single sharpest `★ BEST SHOT`, and flags out-of-focus standalone shots for `Needs_Review/`. Includes a click-to-zoom **Focus Inspector Lightbox** and one-click `☆ Copy to Top Picks` / `🎨 Edit in DPP 4`.
   - **Step 4 — Safe Quarantine & Cleanup**: Moves duplicate formats and burst rejects into `.trash_quarantine/` and flawed shots into `Needs_Review/`—never permanently deleting files without your confirmation.
   - **Step 5 — Google Photos Staging & Upload**: Zero-setup local album folder staging (`Ready_For_Google_Photos/`) or direct Google Photos Library API OAuth2 upload.
   - **Step 6 — Top Picks Studio & Canon DPP 4 Engine Automation (`dpp4_bridge.py` / `dpp4_bridge.ps1`)**:
     - Automatically populates `<folder>/Top Picks/` with top-scoring keepers and burst winners (copying companion RAW+JPG pairs safely even if already moved to review/quarantine).
     - Analyzes scene histograms/color casts + live online reference photography looks to compute a matched Canon DPP 4 recipe (Brightness EV, White Balance K + A/B & G/M shifts, Picture Style, Contrast/Highlight/Shadow, Saturation, ALO, Noise Reduction, and Unsharp Mask) with live Before/After preview and EXIF-preserving JPEG export.
     - Directly drives Canon Digital Photo Professional 4's native `DapServiceFramework.dll` SDK on Windows to write binary `.dr4` recipe files, embed recipes into working copies (`<stem>_DPP4.<ext>`), render `DPP4_Edited_<stem>.JPG` via `DSFBatchProcess`, and detect/recover stuck background `Dpp4Main.exe` instances when launching the DPP 4 GUI.

---

## 🚀 Quick Start (Windows)

### Option 1: One-Click Launcher
Double-click **`Start_Photo_Organizer.bat`**.
- Automatically installs required Python packages if missing, starts the local engine on `http://127.0.0.1:5000`, and opens your browser.

### Option 2: Terminal / PowerShell
```powershell
pip install -r requirements.txt
python app.py
```
Then open **http://127.0.0.1:5000** in your browser.
