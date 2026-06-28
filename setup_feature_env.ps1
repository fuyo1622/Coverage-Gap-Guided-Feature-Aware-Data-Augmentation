param(
    [string]$PythonExe = "",
    [string]$VenvDir = ".venv_feature",
    [ValidateSet("vits", "vitb", "vitl", "vitg")]
    [string]$DepthEncoder = "vits",
    [ValidateSet("metrabs_mob3l_y4t", "metrabs_eff2l_y4_360")]
    [string]$MetrabsModel = "metrabs_mob3l_y4t"
)

$ErrorActionPreference = "Stop"
Set-StrictMode -Version Latest

$RepoRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$VenvPath = Join-Path $RepoRoot $VenvDir
$RequirementsPath = Join-Path $RepoRoot "gen_feature\requirements_feature.txt"
$ExternalDir = Join-Path $RepoRoot "external"
$ModelsDir = Join-Path $RepoRoot "models"

function Resolve-PythonExe {
    param([string]$RequestedPython)

    if ($RequestedPython) {
        return $RequestedPython
    }

    $BundledPython = Join-Path $env:USERPROFILE ".cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe"
    if (Test-Path -LiteralPath $BundledPython) {
        return $BundledPython
    }

    return "python"
}

function Invoke-Step {
    param(
        [string]$Message,
        [scriptblock]$Action
    )

    Write-Host ""
    Write-Host "==> $Message"
    & $Action
}

function Ensure-GitRepo {
    param(
        [string]$Url,
        [string]$Path
    )

    if (Test-Path -LiteralPath $Path) {
        Write-Host "Already exists: $Path"
        return
    }

    git clone --depth 1 $Url $Path
}

$PythonExe = Resolve-PythonExe $PythonExe
$VenvPython = Join-Path $VenvPath "Scripts\python.exe"

Invoke-Step "Create virtual environment" {
    if (-not (Test-Path -LiteralPath $VenvPython)) {
        & $PythonExe -m venv $VenvPath
    } else {
        Write-Host "Already exists: $VenvPath"
    }
}

Invoke-Step "Install Python packages" {
    & $VenvPython -m pip install --upgrade pip setuptools wheel
    & $VenvPython -m pip install -r $RequirementsPath
}

Invoke-Step "Clone external repositories" {
    New-Item -ItemType Directory -Force -Path $ExternalDir | Out-Null
    Ensure-GitRepo "https://github.com/DepthAnything/Depth-Anything-V2.git" (Join-Path $ExternalDir "Depth-Anything-V2")
    Ensure-GitRepo "https://github.com/ZhengPeng7/BiRefNet.git" (Join-Path $ExternalDir "BiRefNet")
    Ensure-GitRepo "https://github.com/isarandi/metrabs.git" (Join-Path $ExternalDir "metrabs")
}

Invoke-Step "Download model checkpoints" {
    New-Item -ItemType Directory -Force -Path $ModelsDir | Out-Null

    $DownloadScript = @'
import sys
import zipfile
from pathlib import Path

import requests
import urllib3
from huggingface_hub import hf_hub_download

repo_root = Path(sys.argv[1])
depth_encoder = sys.argv[2]
metrabs_model = sys.argv[3]
models_dir = repo_root / "models"
models_dir.mkdir(exist_ok=True)

depth_repos = {
    "vits": "depth-anything/Depth-Anything-V2-Small",
    "vitb": "depth-anything/Depth-Anything-V2-Base",
    "vitl": "depth-anything/Depth-Anything-V2-Large",
    "vitg": "depth-anything/Depth-Anything-V2-Giant",
}
depth_filename = f"depth_anything_v2_{depth_encoder}.pth"
print(hf_hub_download(depth_repos[depth_encoder], depth_filename, local_dir=models_dir))

birefnet_dir = models_dir / "BiRefNet-HRSOD"
print(hf_hub_download("ZhengPeng7/BiRefNet-HRSOD", "model.safetensors", local_dir=birefnet_dir))

metrabs_urls = {
    "metrabs_mob3l_y4t": "https://omnomnom.vision.rwth-aachen.de/data/metrabs/metrabs_mob3l_y4t_20211019.zip",
    "metrabs_eff2l_y4_360": "https://omnomnom.vision.rwth-aachen.de/data/metrabs/metrabs_eff2l_y4_360.zip",
}
zip_path = models_dir / f"{metrabs_model}.zip"
model_dir = models_dir / metrabs_model
if not model_dir.exists():
    urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
    print(f"Downloading {metrabs_urls[metrabs_model]}")
    with requests.get(metrabs_urls[metrabs_model], stream=True, verify=False, timeout=60) as response:
        response.raise_for_status()
        with open(zip_path, "wb") as output:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    output.write(chunk)
    with zipfile.ZipFile(zip_path) as archive:
        archive.extractall(models_dir)
print(model_dir)
'@

    $DownloadScript | & $VenvPython - $RepoRoot $DepthEncoder $MetrabsModel
}

Write-Host ""
Write-Host "Setup complete."
Write-Host "Example:"
Write-Host ".\.venv_feature\Scripts\python.exe gen_feature\run_feature_pipeline.py --config gen_feature\feature_config.yaml"
