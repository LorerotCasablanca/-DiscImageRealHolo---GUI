param([string]$Dotnet = "dotnet", [string]$Reference)
$ErrorActionPreference = 'Stop'
$env:DOTNET_NOLOGO = '1'
$env:DOTNET_GENERATE_ASPNET_CERTIFICATE = 'false'
$root = Split-Path $PSScriptRoot
$src = Join-Path $PSScriptRoot "cd\upstream"
if (!$Reference) { $Reference = Join-Path (Split-Path $root) "DiscImageStudio-1.5.0" }
if (!(Test-Path "$src\DiscImageStudio.Cd\CdDataImageGenerator.cs")) {
    foreach ($project in "Cd", "Core", "ImageIO", "Iso") {
        $name = "DiscImageStudio.$project"
        $from = (Resolve-Path "$Reference\src\$name").Path
        foreach ($file in (Get-ChildItem $from -Recurse -Filter "*.cs" -File)) {
            $rel = $file.FullName.Substring($from.Length + 1)
            if ($rel -match '(^|\\)(obj|bin)\\') { continue }
            $to = Join-Path "$src\$name" $rel
            [IO.Directory]::CreateDirectory((Split-Path $to)) | Out-Null
            Copy-Item -LiteralPath $file.FullName -Destination $to
        }
    }
    Copy-Item -LiteralPath "$Reference\LICENSE" -Destination "$src\LICENSE"
}
& $Dotnet publish "$PSScriptRoot\cd\CdPicture.csproj" -c Release -r win-x64 --self-contained true -o "$root\engine\classic\cd-runtime"
if ($LASTEXITCODE) { throw "CD helper publish failed." }
$assets = Get-Content "$PSScriptRoot\cd\obj\project.assets.json" -Raw | ConvertFrom-Json
$packages = $assets.packageFolders.PSObject.Properties.Name
$deps = Get-Content "$root\engine\classic\cd-runtime\CdPicture.deps.json" -Raw | ConvertFrom-Json
foreach ($lib in $deps.libraries.PSObject.Properties.Name) {
    if (!$lib.StartsWith("runtimepack.")) { continue }
    $packagePath = $lib.Substring("runtimepack.".Length).Replace('/', '\').ToLowerInvariant()
    $pkg = $packages | ForEach-Object {Join-Path $_ $packagePath} | Where-Object {Test-Path $_} | Select-Object -First 1
    if (!$pkg) { throw "Missing runtime license directory: $packagePath" }
    $dest = "$root\engine\classic\cd-runtime\licenses\" + $lib.Replace('/', '-')
    [IO.Directory]::CreateDirectory($dest) | Out-Null
    Get-ChildItem -LiteralPath $pkg -File | Where-Object {$_.Name -match '^(LICENSE|THIRD-PARTY-NOTICES)'} | Copy-Item -Destination $dest
}
