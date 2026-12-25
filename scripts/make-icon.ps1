# Renders neuralcomic/assets/icon.svg into icon-*.png and neuralcomic.ico.
# Needs Microsoft Edge for SVG rasterizing. 24 and 32 use icon-small.svg (simpler network), 16 uses icon-tiny.svg (no network).
param(
    [string]$Edge = "C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
)
$ErrorActionPreference = "Stop"
Add-Type -AssemblyName System.Drawing

$root = Split-Path -Parent $PSScriptRoot
$assets = Join-Path $root "neuralcomic\assets"

# black edge around the nib in output pixels, per output size
$edges = @{ 256 = 3; 128 = 2; 64 = 1.5; 48 = 1.25; 32 = 1; 24 = 1; 16 = 0.75 }
# the nib spans y 141 to 870 and is centered on x 512
$nibTop = 141
$nibHeight = 729
$nibCenter = 512

$work = Join-Path $env:TEMP "neuralcomic-icon"
New-Item -ItemType Directory -Force -Path $work | Out-Null

function Render-Svg([int]$size, [string]$png) {
    $name = if ($size -le 16) { "icon-tiny.svg" } elseif ($size -le 32) { "icon-small.svg" } else { "icon.svg" }
    $svg = Get-Content (Join-Path $assets $name) -Raw
    $pad = $nibHeight * $edges[$size] / ($size - 2 * $edges[$size])
    $side = $nibHeight + 2 * $pad
    $box = [string]::Format([Globalization.CultureInfo]::InvariantCulture, 'viewBox="{0:0.##} {1:0.##} {2:0.##} {2:0.##}"', ($nibCenter - $side / 2), ($nibTop - $pad), $side)
    $stroke = (2 * $pad).ToString("0.##", [Globalization.CultureInfo]::InvariantCulture)
    $svg = [regex]::Replace($svg, 'viewBox="[^"]+"', $box)
    $svg = [regex]::Replace($svg, '(id="edge"[^>]*? stroke-width=")[\d.]+', "`${1}$stroke")
    $svgPath = Join-Path $work "icon-$size.svg"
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

$sizes = @($edges.Keys | Sort-Object)
$images = New-Object System.Collections.Generic.List[byte[]]
foreach ($size in $sizes) {
    $render = Join-Path $work "render-$size.png"
    Render-Svg $size $render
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
