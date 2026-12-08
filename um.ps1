# Odpala Claude Code (z subskrypcji, nie z API) w folderze, w ktorym lezy ten skrypt.
#   um                  -> nowe okno terminala z interaktywnym Claude (odlaczone od biezacej konsoli)
#   um "tresc zadania"  -> nowe okno, od razu uruchamia skill z ta trescia
#   um -b "tresc"       -> w tle bez okna (claude -p); wynik doklejany do test3.ipynb, log w .um.log
#   um --install        -> dodaje ten folder do PATH uzytkownika (raz na kazdym komputerze)
$ErrorActionPreference = 'Stop'
$Dir   = $PSScriptRoot
$Self  = Join-Path $Dir 'um.ps1'
$Skill = '/kolokwium-uczenie-maszynowe'
$Tools = 'Read Grep Glob Bash(python3 .claude/skills/kolokwium-uczenie-maszynowe/dopisz.py*) Bash(python .claude/skills/kolokwium-uczenie-maszynowe/dopisz.py*)'
Set-Location $Dir
$argv = @($args)

function Get-Claude {
    $c = Get-Command claude -ErrorAction SilentlyContinue
    if ($c) { return $c.Source }
    $p = Join-Path $env:USERPROFILE '.local\bin\claude.exe'
    if (Test-Path $p) { return $p }
    Write-Host 'Brak claude - zainstaluj Claude Code i zaloguj sie (claude, potem /login).'
    exit 1
}

function Clear-ApiKey {
    # bez klucza API -> Claude uzywa zalogowanego konta (subskrypcji)
    Remove-Item Env:ANTHROPIC_API_KEY, Env:ANTHROPIC_AUTH_TOKEN -ErrorAction SilentlyContinue
}

function Read-PromptFile($file) {
    if (-not $file -or -not (Test-Path $file)) { return '' }
    $t = [IO.File]::ReadAllText($file, [Text.Encoding]::UTF8)
    Remove-Item $file -ErrorAction SilentlyContinue
    return $t.Trim()
}

function New-PromptFile([string]$text) {
    $f = Join-Path $env:TEMP ("um_" + [guid]::NewGuid().ToString('N') + ".txt")
    [IO.File]::WriteAllText($f, $text, (New-Object Text.UTF8Encoding $false))
    return $f
}

$mode = if ($argv.Count -gt 0) { [string]$argv[0] } else { '' }

switch ($mode) {
    '--install' {
        $path = [Environment]::GetEnvironmentVariable('Path', 'User')
        $parts = @($path -split ';' | Where-Object { $_ -and $_ -ne $Dir })
        [Environment]::SetEnvironmentVariable('Path', (($parts + $Dir) -join ';'), 'User')
        Write-Host "Dodano do PATH: $Dir"
        Write-Host 'Otworz nowy terminal i wpisz: um'
        exit 0
    }
    '--run' {
        # wewnetrzne: uruchamiane w nowym oknie
        Clear-ApiKey
        $claude = Get-Claude
        $prompt = Read-PromptFile $(if ($argv.Count -gt 1) { $argv[1] } else { '' })
        if ($prompt) { & $claude ($prompt -replace '"', "'") } else { & $claude }
        exit $LASTEXITCODE
    }
    '--runbg' {
        # wewnetrzne: uruchamiane w tle bez okna
        Clear-ApiKey
        $claude = Get-Claude
        $prompt = Read-PromptFile $argv[1]
        $log = Join-Path $Dir '.um.log'
        Add-Content $log ("`n===== " + (Get-Date) + " =====`n" + $prompt) -Encoding UTF8
        & $claude -p ($prompt -replace '"', "'") --allowedTools $Tools 2>&1 | Out-File $log -Append -Encoding UTF8
        exit $LASTEXITCODE
    }
    '-b' {
        if ($argv.Count -lt 2) { Write-Host 'Podaj tresc: um -b "..."'; exit 1 }
        $f = New-PromptFile ("$Skill " + (($argv | Select-Object -Skip 1) -join ' '))
        $p = Start-Process powershell -WindowStyle Hidden -WorkingDirectory $Dir -PassThru `
            -ArgumentList "-NoProfile -ExecutionPolicy Bypass -File `"$Self`" --runbg `"$f`""
        Write-Host "Uruchomiono w tle (PID $($p.Id)), log: $(Join-Path $Dir '.um.log')"
        exit 0
    }
    default {
        $f = if ($argv.Count -gt 0) { New-PromptFile ("$Skill " + ($argv -join ' ')) } else { '' }
        $inner = "-NoProfile -ExecutionPolicy Bypass -File `"$Self`" --run `"$f`""
        if (Get-Command wt.exe -ErrorAction SilentlyContinue) {
            # Windows Terminal: nowe okno
            Start-Process wt.exe -ArgumentList "-w new -d `"$Dir`" powershell $inner"
        } else {
            # zwykle okno konsoli
            Start-Process powershell -WorkingDirectory $Dir -ArgumentList $inner
        }
    }
}
