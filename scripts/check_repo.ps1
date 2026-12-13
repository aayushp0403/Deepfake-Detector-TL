# Run from the repo root:  .\scripts\check_repo.ps1
$fail = 0

# (path, text that must appear in it; "" = file must exist)
$required = @(
    @("src\__init__.py", ""),
    @("src\envsetup.py", "PIP_CACHE_DIR"),
    @("src\config.py", "detect_frames"),
    @("src\config.py", "y_shift"),
    @("src\config.py", "track_solo_affinity"),
    @("src\config.py", "MODEL_MARGIN"),
    @("src\config.py", "def margin_for"),
    @("src\config.py", "YUNET_BOX_RATIO"),
    @("src\pipeline\__init__.py", ""),
    @("src\pipeline\errors.py", "MediaError"),
    @("src\pipeline\profiling.py", "peak_memory_mb"),
    @("src\pipeline\media.py", "min(lim.detect_frames, n)"),
    @("src\pipeline\faces.py", "class YuNetFaceDetector"),
    @("src\pipeline\faces.py", 'name = "blazeface"'),
    @("src\pipeline\faces.py", 'name = "yunet"'),
    @("src\pipeline\faces.py", "y_shift: float = 0.0"),
    @("src\pipeline\tracking.py", "solo_affinity"),
    @("src\pipeline\aggregate.py", 'mode="edge"'),
    @("src\pipeline\aggregate.py", "DEFAULT_AGGREGATOR"),
    @("src\pipeline\extract.py", "def extract_with_fallback"),
    @("src\pipeline\extract.py", "frame_fn"),
    @("src\models\__init__.py", ""),
    @("src\models\base.py", "DeepfakeModel"),
    @("src\models\effnet.py", "fake_idx: int = 0"),
    @("src\models\vit_hf.py", "id2label"),
    @("src\eval\__init__.py", ""),
    @("src\eval\metrics.py", "def auc_ci"),
    @("src\eval\metrics.py", "def delta_auc_ci"),
    @("src\eval\degradations.py", "CONDITIONS"),
    @("scripts\env.ps1", "HF_HOME"),
    @("scripts\profile_extraction.py", "--proxy-infer"),
    @("scripts\debug_tracks.py", "link_tracks"),
    @("scripts\sanity_check_models.py", "def method_of"),
    @("scripts\compare_aggregation.py", "df['clip']"),
    @("scripts\plot_timeline.py", "timeline"),
    @("scripts\compare_detectors.py", "box_width_ratio"),
    @("scripts\check_fallback.py", "extract_with_fallback"),
    @("scripts\stress_test.py", "def reencode"),
    @("tests\test_tracking.py", "test_solo_fast_motion_links"),
    @("tests\test_aggregate.py", "test_smooth_does_not_leak_neighbour_into_boundary"),
    @("tests\test_config.py", "margin_for"),
    @("tests\test_degradations.py", "CONDITIONS"),
    @("requirements.txt", "imageio-ffmpeg"),
    @("scripts\build_crop_cache.py", "is_calib"),
    @("scripts\export_onnx.py", "quantize_static"),
    @("scripts\benchmark_edge.py", "--child"),
    @("requirements.txt", "onnxruntime"),
    @("scripts\eval_zero_shot.py", "dev_threshold"),
    @("scripts\calibrate_uncertain.py", "GroupKFold"),
    @("src\explain\__init__.py", ""),
    @("src\explain\gradcam.py", "class GradCAM"),
    @("src\pipeline\decision.py", "def decide"),
    @("src\pipeline\analyze.py", "class Analyzer"),
    @("scripts\check_gradcam.py", "def top_mask"),
    @("scripts\analyze_media.py", "Analyzer"),
    @("tests\test_decision.py", "test_bands"),
    @("tests\test_gradcam.py", "test_gradcam_shape_range"),
    @("docs\phase3c_calibration.md", "Brier"),
    @("scripts\check_explainers.py", "def occlusion_maps"),
    @("scripts\score_celebdf_frames.py", "celebdf_frame_scores"),
    @("scripts\calibrate_frames.py", "cluster_boot"),
    @("docs\phase4_explainability.md", "faithfulness"),
    @("src\pipeline\quality.py", "def crop_quality"),
    @("src\pipeline\decision.py", "def band_cutoffs"),
    @("src\pipeline\analyze.py", "IMAGE_VERDICT"),
    @("scripts\calibrate_quality.py", "enabled_blur"),
    @("app\app.py", "gr.Blocks"),
    @("tests\test_quality.py", "crop_quality"),
    @("docs\phase4_image_mode_calibration.md", "NOT ASSESSED"),
    @("configs\quality_thresholds.json", "sharpness_min"),
    @("requirements.txt", "gradio"),
    @(".gitignore", "*.onnx")
)
foreach ($c in $required) {
    $path, $text = $c
    if (-not (Test-Path $path)) { Write-Host "MISSING FILE  $path" -ForegroundColor Red; $fail++; continue }
    if ($text -and -not (Select-String -Path $path -Pattern $text -SimpleMatch -Quiet)) {
        Write-Host "MISSING TEXT  $path  ->  $text" -ForegroundColor Red; $fail++
    }
}

# optional edits (cosmetic)
$optional = @(
    @("scripts\profile_extraction.py", "agg_crops"),
    @("scripts\env.ps1", "HF_HUB_DISABLE_SYMLINKS_WARNING")
)
foreach ($c in $optional) {
    $path, $text = $c
    if ((Test-Path $path) -and -not (Select-String -Path $path -Pattern $text -SimpleMatch -Quiet)) {
        Write-Host "optional (not applied)  $path  ->  $text" -ForegroundColor Yellow
    }
}

# nothing that must stay local may be tracked
$bad = git ls-files samples data outputs .cache models_cache .kaggle
if ($bad) { Write-Host "TRACKED but should be ignored:" -ForegroundColor Red; $bad | ForEach-Object { "  $_" }; $fail++ }
$big = git ls-files | Where-Object { (Get-Item $_ -ErrorAction SilentlyContinue).Length -gt 1MB }
if ($big) { Write-Host "TRACKED files over 1 MB:" -ForegroundColor Red; $big | ForEach-Object { "  $_" }; $fail++ }

python -m pytest tests -q
if ($LASTEXITCODE -ne 0) { $fail++ }

git status -sb
if ($fail -eq 0) { Write-Host "`nALL CHECKS PASSED - safe to push" -ForegroundColor Green }
else { Write-Host "`n$fail problem(s) - fix before pushing" -ForegroundColor Red; exit 1 }







