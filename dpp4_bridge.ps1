param(
    [Parameter(Mandatory = $true)]
    [string]$ConfigPath
)

$ErrorActionPreference = "Stop"

if (-not (Test-Path -LiteralPath $ConfigPath)) {
    $errObj = @{
        success = $false
        error   = "Config file not found: $ConfigPath"
    } | ConvertTo-Json -Compress
    Write-Output "DPP4_BRIDGE_JSON:$errObj"
    exit 1
}

$cfg = Get-Content -LiteralPath $ConfigPath -Raw -Encoding UTF8 | ConvertFrom-Json
$dppDir = [string]$cfg.dppDir
if (-not $dppDir -or -not (Test-Path -LiteralPath $dppDir)) {
    $dppDir = "C:\Program Files\Canon\Digital Photo Professional 4"
}

$dsfPath = Join-Path $dppDir "DapServiceFramework.dll"
$dcfPath = Join-Path $dppDir "DapCommonFramework.dll"
$dpp4Exe = Join-Path $dppDir "Dpp4.exe"

$hungPids = @()
$livePids = @()
$guiOpened = $false
$guiPid = $null
$guiWindowTitle = ""
$blockedByHung = $false
$restartRequested = [bool]$cfg.restartHungDpp4

function Get-Dpp4ProcessState {
    $procs = @(Get-Process -Name "Dpp4Main" -ErrorAction SilentlyContinue)
    $hung = @()
    $live = @()
    foreach ($p in $procs) {
        if ($p.MainWindowHandle -eq [IntPtr]::Zero) {
            $hung += [int]$p.Id
        } else {
            $live += $p
        }
    }
    return @{
        hung = $hung
        live = $live
    }
}

# Handle optional user-requested restart of hung windowless Dpp4Main background processes
$procState = Get-Dpp4ProcessState
if ($restartRequested -and $procState.hung.Count -gt 0 -and $procState.live.Count -eq 0) {
    foreach ($hpid in $procState.hung) {
        try {
            Stop-Process -Id $hpid -Force -ErrorAction SilentlyContinue
        } catch {}
    }
    Start-Sleep -Milliseconds 700
    $procState = Get-Dpp4ProcessState
}

$hungPids = @($procState.hung)
$livePids = @($procState.live | ForEach-Object { [int]$_.Id })

$engineResult = @{
    attempted         = $false
    succeeded         = $false
    dr4Written        = $false
    dr4Path           = ""
    embeddedSaved     = $false
    embeddedCopyPath  = ""
    renderedSaved     = $false
    renderedJpgPath   = ""
    isRawSource       = $false
    batchSucceeded    = $false
    warnings          = @()
    error             = ""
}

$sourcePath = [string]$cfg.sourcePath
$dr4Path = [string]$cfg.dr4Path
$embeddedCopyPath = [string]$cfg.embeddedCopyPath
$renderedJpgPath = [string]$cfg.renderedJpgPath
$applyEngine = [bool]$cfg.applyEngine

if ($applyEngine -and (Test-Path -LiteralPath $dsfPath)) {
    $engineResult.attempted = $true
    $env:PATH = "$dppDir;$env:PATH"
    [System.Environment]::CurrentDirectory = $dppDir

    Add-Type -AssemblyName System.Windows.Forms
    Add-Type -AssemblyName WindowsBase
    $wbPath = [System.Windows.Threading.DispatcherObject].Assembly.Location

    [System.Reflection.Assembly]::LoadFrom($dsfPath) | Out-Null
    [System.Reflection.Assembly]::LoadFrom($dcfPath) | Out-Null

    $script:dppResolveDir = $dppDir
    [System.AppDomain]::CurrentDomain.add_AssemblyResolve({
        param($s, $e)
        $name = ($e.Name -split ',')[0]
        $cand = Join-Path $script:dppResolveDir ($name + ".dll")
        if (Test-Path -LiteralPath $cand) {
            return [System.Reflection.Assembly]::LoadFrom($cand)
        }
        return $null
    })

    $csCode = @"
using System;
using System.Collections.Generic;
using System.IO;
using System.Reflection;
using System.Threading;
using System.Windows.Forms;
using Canon.Dpp.Dsf;
using Canon.Dpp.Dsf.Batch;
using Canon.Dpp.Dsf.Image;

public sealed class Dpp4ExecutionReport {
    public bool Succeeded;
    public bool Dr4Written;
    public string Dr4Path = "";
    public bool EmbeddedSaved;
    public string EmbeddedCopyPath = "";
    public bool RenderedSaved;
    public string RenderedJpgPath = "";
    public bool IsRawSource;
    public bool BatchSucceeded;
    public List<string> Warnings = new List<string>();
    public string Error = "";
}

public static class PhotoOrganizerDpp4Engine {
    private static uint MapPictureStyle(string name) {
        if (string.IsNullOrEmpty(name)) return 136u;
        switch (name.Trim().ToLowerInvariant()) {
            case "auto": return 135u;
            case "standard": return 129u;
            case "portrait": return 130u;
            case "landscape": return 131u;
            case "neutral": return 132u;
            case "faithful": return 133u;
            case "monochrome": return 134u;
            case "fine detail":
            case "finedetail":
            default: return 136u;
        }
    }

    private static uint MapWhiteBalanceMode(string wbMode) {
        if (string.IsNullOrEmpty(wbMode)) return 9u;
        string lower = wbMode.ToLowerInvariant();
        if (lower.Contains("auto")) return 0u;
        if (lower.Contains("daylight")) return 1u;
        if (lower.Contains("cloudy")) return 2u;
        if (lower.Contains("tungsten")) return 3u;
        if (lower.Contains("fluorescent")) return 4u;
        if (lower.Contains("flash") || lower.Contains("strobe")) return 5u;
        if (lower.Contains("shade")) return 8u;
        return 9u; // Color Temperature
    }

    private static int MapAlo(string alo) {
        if (string.IsNullOrEmpty(alo)) return 1;
        switch (alo.Trim().ToLowerInvariant()) {
            case "off": return -1;
            case "low": return 0;
            case "strong": return 2;
            case "standard":
            default: return 1;
        }
    }

    private static uint SetProp<T>(MethodInfo setGen, IntPtr handle, ulong tid, uint propId, T val) {
        MethodInfo gm = setGen.MakeGenericMethod(typeof(T));
        return (uint)gm.Invoke(null, new object[] { handle, tid, propId, 0, val });
    }

    private static void ApplyRecipeProperties(
        MethodInfo setGen,
        MethodInfo setState,
        IntPtr handle,
        ulong tid,
        bool useRawControls,
        double brightness,
        string pictureStyle,
        string wbMode,
        double colorTempK,
        double wbShiftAB,
        double wbShiftGM,
        double contrast,
        double shadow,
        double highlight,
        double colorTone,
        double colorSaturation,
        string alo,
        double unsharpStrength,
        double unsharpFineness,
        double unsharpThreshold,
        double nrLum,
        double nrChr,
        List<string> warnings
    ) {
        if (useRawControls) {
            SetProp<double>(setGen, handle, tid, 0x20001u, brightness);
            uint wbCode = MapWhiteBalanceMode(wbMode);
            if (colorTempK > 0) wbCode = 9u;
            SetProp<uint>(setGen, handle, tid, 0x20101u, wbCode);
            if (colorTempK > 0) {
                SetProp<double>(setGen, handle, tid, 0x20102u, Math.Max(2500.0, Math.Min(10000.0, colorTempK)));
            }
            SetProp<double>(setGen, handle, tid, 0x20106u, wbShiftAB);
            SetProp<double>(setGen, handle, tid, 0x20105u, wbShiftGM);
            SetProp<uint>(setGen, handle, tid, 0x20301u, MapPictureStyle(pictureStyle));
            SetProp<double>(setGen, handle, tid, 0x20303u, contrast);
            SetProp<double>(setGen, handle, tid, 0x2030Bu, shadow);
            SetProp<double>(setGen, handle, tid, 0x2030Cu, highlight);
            SetProp<double>(setGen, handle, tid, 0x20304u, colorTone);
            SetProp<double>(setGen, handle, tid, 0x20305u, colorSaturation);
            SetProp<uint>(setGen, handle, tid, 0x20310u, 1u); // UnsharpMask
            SetProp<double>(setGen, handle, tid, 0x20308u, unsharpStrength);
            SetProp<double>(setGen, handle, tid, 0x20309u, unsharpFineness);
            SetProp<double>(setGen, handle, tid, 0x2030Au, unsharpThreshold);
        } else {
            // JPEG / RGB pipeline properties verified on DapServiceFramework v4.22
            if (setState != null) {
                setState.Invoke(null, new object[] { handle, tid, 0x20410u, DPPMWare.DppState.On });
                setState.Invoke(null, new object[] { handle, tid, 0x20311u, DPPMWare.DppState.On });
            }
            // Tone curve / brightness / contrast on RGB tab
            SetProp<double>(setGen, handle, tid, 0x20410u, brightness * 2.5);
            SetProp<double>(setGen, handle, tid, 0x20411u, contrast * 8.0 + (shadow * 1.5) - (highlight * 1.0));
            // TotalColorSaturation baseline in Canon DPP4 is 100.0
            double satTotal = Math.Max(0.0, Math.Min(200.0, 100.0 + colorSaturation * 8.0));
            SetProp<double>(setGen, handle, tid, 0x20901u, satTotal);
            SetProp<double>(setGen, handle, tid, 0x20900u, colorTone * 2.5 + wbShiftAB * 1.2);
            SetProp<double>(setGen, handle, tid, 0x20311u, Math.Max(0.0, Math.Min(10.0, unsharpStrength)));
            warnings.Add("Source is JPEG: applied Canon DPP4 RGB Tone/Color/ALO/NR/Sharpness pipeline (RAW-only White Balance K & Highlight/Shadow sliders apply automatically to .CR2/.CR3 RAW files and standalone .dr4 recipe).");
        }

        // Auto Lighting Optimizer (works on both RAW and JPEG)
        int aloLevel = MapAlo(alo);
        if (setState != null) {
            setState.Invoke(null, new object[] {
                handle, tid, 0x20500u,
                aloLevel < 0 ? DPPMWare.DppState.Off : DPPMWare.DppState.On
            });
        }
        if (aloLevel >= 0) {
            SetProp<uint>(setGen, handle, tid, 0x20500u, (uint)aloLevel);
        }

        // Noise Reduction (works on both RAW and JPEG)
        SetProp<double>(setGen, handle, tid, 0x20600u, Math.Max(0.0, Math.Min(20.0, nrLum)));
        SetProp<double>(setGen, handle, tid, 0x20601u, Math.Max(0.0, Math.Min(20.0, nrChr)));
    }

    public static Dpp4ExecutionReport Run(
        string sourcePath,
        string dr4Path,
        string embeddedCopyPath,
        string renderedJpgPath,
        double brightness,
        string pictureStyle,
        string wbMode,
        double colorTempK,
        double wbShiftAB,
        double wbShiftGM,
        double contrast,
        double shadow,
        double highlight,
        double colorTone,
        double colorSaturation,
        string alo,
        double unsharpStrength,
        double unsharpFineness,
        double unsharpThreshold,
        double nrLum,
        double nrChr
    ) {
        var report = new Dpp4ExecutionReport();
        Type mwType = typeof(DSF).Assembly.GetType("Canon.Dpp.Dsf.DPPMWare");
        MethodInfo setGen = null, getGen = null, setState = null;
        foreach (var m in mwType.GetMethods(BindingFlags.Public | BindingFlags.NonPublic | BindingFlags.Static)) {
            if (m.Name == "DppMWSetPropertyDataWithID" && m.IsGenericMethodDefinition) setGen = m;
            if (m.Name == "DppMWGetPropertyDataWithID" && m.IsGenericMethodDefinition) getGen = m;
            if (m.Name == "DppMWSetPropertyStateWithID") setState = m;
        }

        DSF dsf = new DSF();
        uint initErr = dsf.Initialize();
        if (initErr != 0u) {
            report.Error = "DSF.Initialize failed with error 0x" + initErr.ToString("X");
            return report;
        }

        DSFImageListManager mgr = null;
        string tempBatchScript = null;
        try {
            // 1. Always write standalone binary .dr4 recipe with full RAW+RGB parameters
            if (!string.IsNullOrEmpty(dr4Path)) {
                DSFRecipe standaloneRecipe = null;
                uint rcErr = DSFRecipe.Create(out standaloneRecipe);
                if (rcErr == 0u && standaloneRecipe != null) {
                    IntPtr rHandle = (IntPtr)typeof(DSFRecipe).GetField("procHandle", BindingFlags.NonPublic | BindingFlags.Instance).GetValue(standaloneRecipe);
                    var dummyWarnings = new List<string>();
                    ApplyRecipeProperties(
                        setGen, setState, rHandle, 0UL, true,
                        brightness, pictureStyle, wbMode, colorTempK, wbShiftAB, wbShiftGM,
                        contrast, shadow, highlight, colorTone, colorSaturation, alo,
                        unsharpStrength, unsharpFineness, unsharpThreshold, nrLum, nrChr, dummyWarnings
                    );
                    SetProp<double>(setGen, rHandle, 0UL, 0x20410u, brightness * 2.5);
                    SetProp<double>(setGen, rHandle, 0UL, 0x20411u, contrast * 8.0);
                    SetProp<double>(setGen, rHandle, 0UL, 0x20901u, 100.0);

                    string dr4Dir = Path.GetDirectoryName(dr4Path);
                    if (!string.IsNullOrEmpty(dr4Dir)) Directory.CreateDirectory(dr4Dir);
                    uint wfErr = standaloneRecipe.WriteFileData(dr4Path);
                    if (wfErr == 0u && File.Exists(dr4Path)) {
                        report.Dr4Written = true;
                        report.Dr4Path = dr4Path;
                    } else {
                        report.Warnings.Add("DSFRecipe.WriteFileData returned 0x" + wfErr.ToString("X"));
                    }
                }
            }

            // 2. Load the image into Canon's DSFImageListManager if source exists
            if (!string.IsNullOrEmpty(sourcePath) && File.Exists(sourcePath)) {
                string folder = Path.GetDirectoryName(sourcePath);
                string targetFileName = Path.GetFileName(sourcePath);

                mgr = new DSFImageListManager();
                mgr.Initialize();
                mgr.CreateThumbnailList(folder, false, true);
                IntPtr hThumb = (IntPtr)typeof(DSFImageListManager).GetField("thumbnailProcessHandle", BindingFlags.NonPublic | BindingFlags.Instance).GetValue(mgr);

                MethodInfo getCount = mwType.GetMethod("DppMWGetThumbnailCount", BindingFlags.Public | BindingFlags.NonPublic | BindingFlags.Static);
                MethodInfo createArr = mwType.GetMethod("DppMWCreateNumber64Array", BindingFlags.Public | BindingFlags.NonPublic | BindingFlags.Static);
                MethodInfo getIdList = mwType.GetMethod("DppMWGetThumbnailIDList", BindingFlags.Public | BindingFlags.NonPublic | BindingFlags.Static);
                MethodInfo getItem = mwType.GetMethod("DppMWGetNumber64ArrayItem", BindingFlags.Public | BindingFlags.NonPublic | BindingFlags.Static);
                MethodInfo getPathWithId = mwType.GetMethod("DppMWThumbnailProcessGetThumbnailPathAndExtensionTypeWithID", BindingFlags.Public | BindingFlags.NonPublic | BindingFlags.Static);

                ulong matchedTid = 0UL;
                bool foundTid = false;
                for (int attempt = 0; attempt < 80; attempt++) {
                    Application.DoEvents();
                    Thread.Sleep(50);
                    object[] cArgs = new object[] { hThumb, (uint)0 };
                    getCount.Invoke(null, cArgs);
                    uint count = (uint)cArgs[1];
                    if (count == 0u) continue;

                    object[] a1 = new object[] { IntPtr.Zero };
                    createArr.Invoke(null, a1);
                    IntPtr arr = (IntPtr)a1[0];
                    getIdList.Invoke(null, new object[] { hThumb, arr });

                    for (int idx = 0; idx < (int)count; idx++) {
                        object[] a2 = new object[] { arr, idx, (ulong)0 };
                        getItem.Invoke(null, a2);
                        ulong tidCandidate = (ulong)a2[2];

                        object[] pArgs = new object[] { hThumb, tidCandidate, 0, "", (ulong)0 };
                        getPathWithId.Invoke(null, pArgs);
                        string foundPath = pArgs[3] as string;
                        if (!string.IsNullOrEmpty(foundPath) &&
                            string.Equals(Path.GetFileName(foundPath), targetFileName, StringComparison.OrdinalIgnoreCase)) {
                            matchedTid = tidCandidate;
                            foundTid = true;
                            break;
                        }
                        if (!foundTid && count == 1u && idx == 0) {
                            matchedTid = tidCandidate;
                            foundTid = true;
                        }
                    }
                    if (foundTid) break;
                }

                if (!foundTid) {
                    report.Error = "Could not locate '" + targetFileName + "' in Canon DPP 4 thumbnail enumerator.";
                    report.Succeeded = report.Dr4Written;
                    return report;
                }

                mwType.GetMethod("DppMWRequestProperty", BindingFlags.Public | BindingFlags.NonPublic | BindingFlags.Static)
                    .Invoke(null, new object[] { hThumb, matchedTid });
                MethodInfo canRet = mwType.GetMethod("DppMWCanReturnProperty", BindingFlags.Public | BindingFlags.NonPublic | BindingFlags.Static);
                for (int i = 0; i < 80; i++) {
                    Application.DoEvents();
                    Thread.Sleep(50);
                    object[] cr = new object[] { hThumb, matchedTid, false };
                    canRet.Invoke(null, cr);
                    if ((bool)cr[2]) break;
                }

                // Check whether Canon sees this file as RAW (0x20001 supported) or JPEG/RGB
                object[] probeArgs = new object[] { hThumb, matchedTid, 0x20001u, 0, (double)0.0 };
                uint probeErr = (uint)getGen.MakeGenericMethod(typeof(double)).Invoke(null, probeArgs);
                bool isRaw = (probeErr == 0u);
                report.IsRawSource = isRaw;

                ApplyRecipeProperties(
                    setGen, setState, hThumb, matchedTid, isRaw,
                    brightness, pictureStyle, wbMode, colorTempK, wbShiftAB, wbShiftGM,
                    contrast, shadow, highlight, colorTone, colorSaturation, alo,
                    unsharpStrength, unsharpFineness, unsharpThreshold, nrLum, nrChr, report.Warnings
                );

                DSFProcessObject proc = new DSFProcessObject(hThumb, matchedTid);
                DSFRecipe imgRecipe = null;
                proc.GetRecipe(out imgRecipe);

                // Save recipe-embedded working copy via DppMWSaveImageFileAs if requested
                if (!string.IsNullOrEmpty(embeddedCopyPath)) {
                    try {
                        string embDir = Path.GetDirectoryName(embeddedCopyPath);
                        if (!string.IsNullOrEmpty(embDir)) Directory.CreateDirectory(embDir);
                        if (File.Exists(embeddedCopyPath)) File.Delete(embeddedCopyPath);
                        MethodInfo saveAs = mwType.GetMethod("DppMWSaveImageFileAs", BindingFlags.Public | BindingFlags.NonPublic | BindingFlags.Static);
                        uint saErr = (uint)saveAs.Invoke(null, new object[] { hThumb, matchedTid, embeddedCopyPath });
                        if (saErr == 0u && File.Exists(embeddedCopyPath)) {
                            report.EmbeddedSaved = true;
                            report.EmbeddedCopyPath = embeddedCopyPath;
                        } else {
                            report.Warnings.Add("DppMWSaveImageFileAs returned 0x" + saErr.ToString("X"));
                        }
                    } catch (Exception exSave) {
                        report.Warnings.Add("Embedded save note: " + exSave.Message);
                    }
                }

                // Execute Canon's real DSFBatchProcess render to produce DPP4_Edited_<stem>.JPG
                if (!string.IsNullOrEmpty(renderedJpgPath) && imgRecipe != null) {
                    string outDir = Path.GetDirectoryName(renderedJpgPath);
                    if (!string.IsNullOrEmpty(outDir)) Directory.CreateDirectory(outDir);
                    if (File.Exists(renderedJpgPath)) File.Delete(renderedJpgPath);

                    DSFBatchScript bs = null;
                    DSFBatchScript.Create(out bs);
                    bs.SetJpegQuality(10u);
                    bs.SetImageResolution(300u);
                    bs.AddFile(sourcePath, renderedJpgPath, DPPMWare.DppImageType.Jpeg, imgRecipe);

                    tempBatchScript = Path.Combine(Path.GetTempPath(), "dpp4_batch_" + Guid.NewGuid().ToString("N") + ".bin");
                    bs.SaveScriptFile(tempBatchScript);

                    DSFBatchProcess bp = null;
                    uint bpc = DSFBatchProcess.Create(tempBatchScript, out bp);
                    if (bpc == 0u && bp != null) {
                        var done = new ManualResetEventSlim(false);
                        bp.NotifyBatchCompleted += delegate { done.Set(); };
                        uint bpe = bp.Execute(false);
                        for (int w = 0; w < 300; w++) {
                            if (done.IsSet) break;
                            Application.DoEvents();
                            Thread.Sleep(50);
                        }
                        report.BatchSucceeded = bp.Succeeded && File.Exists(renderedJpgPath);
                        if (report.BatchSucceeded) {
                            report.RenderedSaved = true;
                            report.RenderedJpgPath = renderedJpgPath;
                        } else {
                            report.Warnings.Add("DSFBatchProcess completed without output (Execute=0x" + bpe.ToString("X") + ", Succeeded=" + bp.Succeeded + ")");
                        }
                    } else {
                        report.Warnings.Add("DSFBatchProcess.Create returned 0x" + bpc.ToString("X"));
                    }
                }
            }

            report.Succeeded = report.RenderedSaved || report.Dr4Written || report.EmbeddedSaved;
            return report;
        } finally {
            try { if (mgr != null) mgr.Terminate(); } catch {}
            try { dsf.Terminate(); } catch {}
            try { if (!string.IsNullOrEmpty(tempBatchScript) && File.Exists(tempBatchScript)) File.Delete(tempBatchScript); } catch {}
        }
    }
}
"@

    try {
        Add-Type -TypeDefinition $csCode -ReferencedAssemblies @($dsfPath, $dcfPath, "System.Drawing.dll", "System.Windows.Forms.dll", $wbPath)
        $r = $cfg.recipe
        $resObj = [PhotoOrganizerDpp4Engine]::Run(
            [string]$sourcePath,
            [string]$dr4Path,
            [string]$embeddedCopyPath,
            [string]$renderedJpgPath,
            [double]($r.brightness),
            [string]($r.pictureStyle),
            [string]($r.whiteBalanceMode),
            [double]($r.colorTempK),
            [double]($r.wbShiftAB),
            [double]($r.wbShiftGM),
            [double]($r.contrast),
            [double]($r.shadow),
            [double]($r.highlight),
            [double]($r.colorTone),
            [double]($r.colorSaturation),
            [string]($r.alo),
            [double]($r.unsharpStrength),
            [double]($r.unsharpFineness),
            [double]($r.unsharpThreshold),
            [double]($r.nrLuminance),
            [double]($r.nrChrominance)
        )
        $engineResult.succeeded = [bool]$resObj.Succeeded
        $engineResult.dr4Written = [bool]$resObj.Dr4Written
        $engineResult.dr4Path = [string]$resObj.Dr4Path
        $engineResult.embeddedSaved = [bool]$resObj.EmbeddedSaved
        $engineResult.embeddedCopyPath = [string]$resObj.EmbeddedCopyPath
        $engineResult.renderedSaved = [bool]$resObj.RenderedSaved
        $engineResult.renderedJpgPath = [string]$resObj.RenderedJpgPath
        $engineResult.isRawSource = [bool]$resObj.IsRawSource
        $engineResult.batchSucceeded = [bool]$resObj.BatchSucceeded
        $engineResult.warnings = @($resObj.Warnings)
        $engineResult.error = [string]$resObj.Error
    } catch {
        $engineResult.error = $_.Exception.Message
    }
}

$openGui = [bool]$cfg.openGui
$guiTarget = [string]$cfg.guiTarget
if ($engineResult.embeddedSaved -and (Test-Path -LiteralPath $engineResult.embeddedCopyPath)) {
    $guiTarget = $engineResult.embeddedCopyPath
} elseif (-not $guiTarget) {
    $guiTarget = $sourcePath
}

if ($openGui) {
    $procState = Get-Dpp4ProcessState
    $hungPids = @($procState.hung)
    $livePids = @($procState.live | ForEach-Object { [int]$_.Id })

    if ($hungPids.Count -gt 0 -and $livePids.Count -eq 0) {
        $blockedByHung = $true
    } elseif (Test-Path -LiteralPath $dpp4Exe) {
        if ($guiTarget) {
            Start-Process -FilePath $dpp4Exe -ArgumentList "`"$guiTarget`"" | Out-Null
        } else {
            Start-Process -FilePath $dpp4Exe | Out-Null
        }

        for ($i = 0; $i -lt 24; $i++) {
            Start-Sleep -Milliseconds 300
            $afterState = Get-Dpp4ProcessState
            if ($afterState.live.Count -gt 0) {
                $liveProc = $afterState.live[0]
                $guiOpened = $true
                $guiPid = [int]$liveProc.Id
                $guiWindowTitle = [string]$liveProc.MainWindowTitle
                try {
                    Add-Type -Namespace Win32 -Name NativeFocus -MemberDefinition @"
[System.Runtime.InteropServices.DllImport("user32.dll")]
public static extern bool ShowWindow(System.IntPtr hWnd, int nCmdShow);
[System.Runtime.InteropServices.DllImport("user32.dll")]
public static extern bool SetForegroundWindow(System.IntPtr hWnd);
"@ -ErrorAction SilentlyContinue
                    [Win32.NativeFocus]::ShowWindow($liveProc.MainWindowHandle, 9) | Out-Null
                    [Win32.NativeFocus]::SetForegroundWindow($liveProc.MainWindowHandle) | Out-Null
                } catch {}
                break
            }
        }
        $finalState = Get-Dpp4ProcessState
        $hungPids = @($finalState.hung)
        if (-not $guiOpened -and $hungPids.Count -gt 0) {
            $blockedByHung = $true
        }
    }
}

$output = @{
    success              = $true
    engine               = $engineResult
    guiOpened            = $guiOpened
    guiPid               = $guiPid
    guiWindowTitle       = $guiWindowTitle
    guiTarget            = $guiTarget
    blockedByHungProcess = $blockedByHung
    hungPids             = $hungPids
    livePids             = $livePids
} | ConvertTo-Json -Depth 5 -Compress

Write-Output "DPP4_BRIDGE_JSON:$output"
exit 0
