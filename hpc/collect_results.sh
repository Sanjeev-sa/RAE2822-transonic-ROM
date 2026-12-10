#!/bin/bash
# packs results, logs and the publication folder into one zip to copy to Windows
cd "$(dirname "$0")/.."
V=${RAE_DATA:-v2}
R=results_$V; [ "$V" == "v1" ] && R=results
zip -qr "rae_rom_results_$V.zip" "$R" "logs_$V" publication 2>/dev/null; ls -lh "rae_rom_results_$V.zip"
