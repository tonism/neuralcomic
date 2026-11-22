# Renders neuralcomic/assets/icon.svg into icon-*.png and neuralcomic.ico.
# Needs Microsoft Edge for SVG rasterizing. Small sizes get a heavier stroke so the pages stay legible.
param(
    [string]$Edge = "C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
)
$ErrorActionPreference = "Stop"
Add-Type -AssemblyName System.Drawing

$root = Split-Path -Parent $PSScriptRoot
$assets = Join-Path $root "neuralcomic\assets"
$source = Get-Content (Join-Path $assets "icon.svg") -Raw
$match = [regex]::Match($source, 'scale\(([\d.]+)\)')
$scale = [double]$match.Groups[1].Value

# stroke width in pixels of the 256 render, per output size
$strokes = @{ 256 = 6; 128 = 7; 64 = 9; 48 = 10; 32 = 13; 24 = 15; 16 = 17 }

$work = Join-Path $env:TEMP "neuralcomic-icon"
New-Item -ItemType Directory -Force -Path $work | Out-Null

function Render-Svg([double]$strokePx, [string]$png) {
    $local = ($strokePx / $scale).ToString("0.00", [Globalization.CultureInfo]::InvariantCulture)
    $svg = [regex]::Replace($source, '(stroke="#e8e2d6" stroke-width=")[\d.]+', "`${1}$local")
    $svgPath = Join-Path $work "icon-$strokePx.svg"
    Set-Content -Path $svgPath -Value $svg -Encoding UTF8
    if (Test-Path $png) { Remove-Item $png }
    $uri = ([Uri]$svgPath).AbsoluteUri
    $edgeProfile = Join-Path $work "edge-profile"
    $edgeArgs = @("--headless=new", "--disable-gpu", "--hide-scrollbars", "--user-data-dir=$edgeProfile",
        "--default-background-color=00000000", "--window-size=256,256", "--screenshot=$png", $uri)
    Start-Process -FilePath $Edge -ArgumentList $edgeArgs -Wait -WindowStyle Hidden
    if (-not (Test-Path $png)) { throw "Edge did not render $svgPath" }
}

function Resize-Png([string]$src, [int]$size, [string]$out) {
    $img = [System.Drawing.Image]::FromFile($src)
    $bmp = New-Object System.Drawing.Bitmap $size, $size, ([System.Drawing.Imaging.PixelFormat]::Format32bppArgb)
    $g = [System.Drawing.Graphics]::FromImage($bmp)
    $g.InterpolationMode = [System.Drawing.Drawing2D.InterpolationMode]::HighQualityBicubic
    $g.PixelOffsetMode = [System.Drawing.Drawing2D.PixelOffsetMode]::HighQuality
    $g.CompositingQuality = [System.Drawing.Drawing2D.CompositingQuality]::HighQuality
    $g.Clear([System.Drawing.Color]::Transparent)
    $attrs = New-Object System.Drawing.Imaging.ImageAttributes
    $attrs.SetWrapMode([System.Drawing.Drawing2D.WrapMode]::TileFlipXY)
    $rect = New-Object System.Drawing.Rectangle 0, 0, $size, $size
    $g.DrawImage($img, $rect, 0, 0, $img.Width, $img.Height, [System.Drawing.GraphicsUnit]::Pixel, $attrs)
    $attrs.Dispose()
    $g.Dispose()
    $img.Dispose()
    $bmp.Save($out, [System.Drawing.Imaging.ImageFormat]::Png)
    $bmp.Dispose()
}

function Get-IconDib([string]$pngPath) {
    $bmp = [System.Drawing.Bitmap]::FromFile($pngPath)
    $w = $bmp.Width
    $h = $bmp.Height
    $xor = New-Object byte[] ($w * $h * 4)
    for ($y = 0; $y -lt $h; $y++) {
        for ($x = 0; $x -lt $w; $x++) {
            $color = $bmp.GetPixel($x, ($h - 1 - $y))
            $i = ($y * $w + $x) * 4
            $xor[$i] = $color.B
            $xor[$i + 1] = $color.G
            $xor[$i + 2] = $color.R
            $xor[$i + 3] = $color.A
        }
    }
    $bmp.Dispose()
    $maskStride = [int][Math]::Ceiling($w / 32.0) * 4
    $mask = New-Object byte[] ($maskStride * $h)
    $header = New-Object System.IO.MemoryStream
    $head = New-Object System.IO.BinaryWriter $header
    $head.Write([uint32]40)
    $head.Write([int32]$w)
    $head.Write([int32]($h * 2))
    $head.Write([uint16]1)
    $head.Write([uint16]32)
    $head.Write([uint32]0)
    $head.Write([uint32]($xor.Length + $mask.Length))
    $head.Write([int32]0)
    $head.Write([int32]0)
    $head.Write([uint32]0)
    $head.Write([uint32]0)
    $head.Flush()
    $bytes = New-Object byte[] ($header.Length + $xor.Length + $mask.Length)
    [Array]::Copy($header.ToArray(), 0, $bytes, 0, $header.Length)
    [Array]::Copy($xor, 0, $bytes, $header.Length, $xor.Length)
    [Array]::Copy($mask, 0, $bytes, ($header.Length + $xor.Length), $mask.Length)
    $head.Dispose()
    return ,$bytes
}

$sizes = @($strokes.Keys | Sort-Object)
$images = New-Object System.Collections.Generic.List[byte[]]
foreach ($size in $sizes) {
    $render = Join-Path $work "render-$size.png"
    Render-Svg $strokes[$size] $render
    $png = Join-Path $assets "icon-$size.png"
    if ($size -eq 256) { Copy-Item $render $png -Force } else { Resize-Png $render $size $png }
    $images.Add((Get-IconDib $png))
}

$ico = Join-Path $assets "neuralcomic.ico"
$stream = [System.IO.File]::Create($ico)
$writer = New-Object System.IO.BinaryWriter $stream
$writer.Write([uint16]0)
$writer.Write([uint16]1)
$writer.Write([uint16]$images.Count)
$offset = 6 + (16 * $images.Count)
for ($i = 0; $i -lt $images.Count; $i++) {
    $side = $sizes[$i]
    $writer.Write([byte]$(if ($side -ge 256) { 0 } else { $side }))
    $writer.Write([byte]$(if ($side -ge 256) { 0 } else { $side }))
    $writer.Write([byte]0)
    $writer.Write([byte]0)
    $writer.Write([uint16]1)
    $writer.Write([uint16]32)
    $writer.Write([uint32]$images[$i].Length)
    $writer.Write([uint32]$offset)
    $offset += $images[$i].Length
}
foreach ($image in $images) { $writer.Write($image) }
$writer.Dispose()
$stream.Dispose()
Write-Output "wrote $($sizes.Count) sizes to $ico"
