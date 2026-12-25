# Installs the developer Python used to build the exe.
# The game downloads generation tools separately from tools.json.
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot

function Get-Asset([string]$Url, [string]$Dest) {
    $marker = "$Dest.complete"
    if ((Test-Path -LiteralPath $marker) -and (Test-Path -LiteralPath $Dest)) {
        Write-Host "skip  $Dest"
        return
    }
    $parent = Split-Path -Parent $Dest
    New-Item -ItemType Directory -Force -Path $parent | Out-Null
    Write-Host "get   $Url"
    & curl.exe -L --fail --retry 5 --retry-delay 2 --retry-all-errors -C - -A "neuralcomic/0.1" -o $Dest $Url
    if ($LASTEXITCODE -ne 0) {
        throw "download failed ($LASTEXITCODE): $Url"
    }
    $stream = [System.IO.File]::OpenRead($Dest)
    try {
        $buf = New-Object byte[] 5
        [void]$stream.Read($buf, 0, 5)
    } finally {
        $stream.Close()
    }
    $magic = [System.Text.Encoding]::ASCII.GetString($buf)
    if ($magic.StartsWith("<!") -or $magic.StartsWith("<html") -or $magic.StartsWith("<htm")) {
        Remove-Item -LiteralPath $Dest -Force
        throw "download was a web page, not the file: $Url"
    }
    Set-Content -LiteralPath $marker -Value "ok" -Encoding ascii
}

$vendor = Join-Path $root "vendor"
$cache = Join-Path $vendor "downloads"
New-Item -ItemType Directory -Force -Path $cache | Out-Null

Write-Host "--- bundled python ---"
$pyZip = Join-Path $cache "python-embed.zip"
Get-Asset "https://www.python.org/ftp/python/3.12.10/python-3.12.10-embed-amd64.zip" $pyZip
$pyDest = Join-Path $vendor "python"
if (-not (Test-Path (Join-Path $pyDest "python.exe"))) {
    New-Item -ItemType Directory -Force -Path $pyDest | Out-Null
    Expand-Archive -Path $pyZip -DestinationPath $pyDest -Force
}
$pth = Get-ChildItem -LiteralPath $pyDest -Filter "python*._pth" | Select-Object -First 1
if (-not $pth) { throw "embeddable Python did not include a ._pth file" }
$kept = @(Get-Content -LiteralPath $pth.FullName | Where-Object { $_ -and ($_ -notmatch 'import site') -and ($_ -notmatch 'site-packages') -and ($_ -notmatch '^\.\.') })
$kept += 'Lib\site-packages'
$kept += 'import site'
Set-Content -LiteralPath $pth.FullName -Value $kept -Encoding ascii
$link = Join-Path $pyDest "Lib\site-packages\neuralcomic.pth"
New-Item -ItemType Directory -Force -Path (Split-Path $link) | Out-Null
# site-packages is four levels under the game root: vendor\python\Lib\site-packages
Set-Content -LiteralPath $link -Value "..\..\..\.." -Encoding ascii
$python = Join-Path $pyDest "python.exe"
$pip = Join-Path $pyDest "Lib\site-packages\pip"
if (-not (Test-Path $pip)) {
    $getPip = Join-Path $cache "get-pip.py"
    Get-Asset "https://bootstrap.pypa.io/get-pip.py" $getPip
    & $python $getPip
    if ($LASTEXITCODE -ne 0) { throw "get-pip failed" }
}
& $python -m pip install --disable-pip-version-check -r (Join-Path $root "requirements.txt")
if ($LASTEXITCODE -ne 0) { throw "pip install failed" }

Write-Host "--- check ---"
& $python -c "import fastapi; from neuralcomic import config; print('developer python is ready')"
if ($LASTEXITCODE -ne 0) { throw "developer python is incomplete" }
Write-Host "developer python is ready: $python"
