[CmdletBinding()]
param(
    [ValidateRange(0, 65535)][int]$Port = 8765,
    [ValidateRange(0, 65535)][int]$TcpPort = 8012,
    [string]$Token,
    [switch]$WithTcp,
    [switch]$NoAuth,
    [switch]$RequireLocalAuth,
    [string]$Python = 'E:\isaac-sim-6.2.0\python.bat'
)

$ErrorActionPreference = 'Stop'
if ($NoAuth -and $RequireLocalAuth) { throw 'Choose either -NoAuth or -RequireLocalAuth.' }
$launcher = (Get-Command $Python -ErrorAction Stop).Source
if ($WithTcp) {
    $launchArgs = @('-m', 'cap.tcp', '--remote', '--monitor-port', $Port, '--port', $TcpPort)
} else {
    $launchArgs = @('monitor.py', '--remote', '--port', $Port, '--tcp-port', $TcpPort)
}
if ($NoAuth) { $launchArgs += '--no-auth' }
if ($RequireLocalAuth) { $launchArgs += '--require-local-auth' }

if ($Port) {
    Write-Host "Optional firewall rule (administrator, Private LAN only):"
    Write-Host "New-NetFirewallRule -DisplayName 'CaP Studio $Port' -Direction Inbound -Action Allow -Protocol TCP -LocalPort $Port -Profile Private -RemoteAddress LocalSubnet"
}

$previousToken = $env:CAP_AUTH_TOKEN
Push-Location -LiteralPath (Split-Path -Parent $PSScriptRoot)
try {
    # Keep the token out of the batch command line.
    if ($Token) { $env:CAP_AUTH_TOKEN = $Token }
    & $launcher @launchArgs
    if ($LASTEXITCODE -ne 0) { throw "Workbench exited with code $LASTEXITCODE." }
} finally {
    $env:CAP_AUTH_TOKEN = $previousToken
    Pop-Location
}
