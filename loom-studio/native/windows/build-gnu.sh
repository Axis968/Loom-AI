#!/usr/bin/env bash
# Run from any directory. Builds locally; never downloads a model or publishes anything.
set -euo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
root=$(cd -- "$here/../.." && pwd)
cd "$root"
mode=${1:-source-only}
case "$mode" in
  source-only) features=() ;;
  embedded-model) features=(--features embedded-model) ;;
  *) printf 'Usage: %s [source-only|embedded-model]\n' "$0" >&2; exit 2 ;;
esac
test "$#" -le 1
export CARGO_TARGET_X86_64_PC_WINDOWS_GNU_LINKER=${CARGO_TARGET_X86_64_PC_WINDOWS_GNU_LINKER:-x86_64-w64-mingw32-gcc-posix}
out=${CARGO_TARGET_DIR:-"$root/target"}
mkdir -p -- "$out"
out=$(cd -- "$out" && pwd)
resource="$out/loom-studio-0.6.0-windows.o"
x86_64-w64-mingw32-windres --preprocessor="$CARGO_TARGET_X86_64_PC_WINDOWS_GNU_LINKER" \
    --preprocessor-arg=-E --preprocessor-arg=-xc --preprocessor-arg=-DRC_INVOKED \
    -I "$root/assets" -l 0x40c -O coff "$here/loom-studio.rc" -o "$resource"
cargo rustc --locked --target x86_64-pc-windows-gnu --release --bin loom-studio "${features[@]}" \
    -- -C link-arg=-mwindows -C link-arg="$resource"
printf '%s\n' "$out/x86_64-pc-windows-gnu/release/loom-studio.exe"
