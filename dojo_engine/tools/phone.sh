#!/bin/sh
# Build for Android and run on a phone connected with USB debugging.
#
#     tools/phone.sh test                      # all tests, on the phone
#     tools/phone.sh run evaluate nn.bin ...   # a program; copies files that exist here
#
# Needs the Android NDK (ANDROID_NDK_HOME) and the Rust target
# aarch64-linux-android. Everything on the phone stays in one folder,
# /data/local/tmp/dojo_engine.
set -eu
cd "$(dirname "$0")/.."
: "${ANDROID_NDK_HOME:?must name the folder of the Android NDK}"
folder=/data/local/tmp/dojo_engine
target=aarch64-linux-android
export CARGO_TARGET_AARCH64_LINUX_ANDROID_LINKER="$ANDROID_NDK_HOME/toolchains/llvm/prebuilt/linux-x86_64/bin/${target}24-clang"
adb shell mkdir -p $folder

case "${1:-}" in
test)
    # Cargo starts each test program with this "runner".
    export CARGO_TARGET_AARCH64_LINUX_ANDROID_RUNNER="$PWD/tools/phone.sh runner"
    cargo test --target $target --tests
    ;;
runner)
    shift
    name=$(basename "$1")
    adb push "$1" $folder/ >/dev/null
    shift
    adb shell "cd $folder && ./$name $*; code=\$?; rm $name; exit \$code"
    ;;
run)
    shift
    program=$1
    shift
    cargo build --release --target $target --bin "$program"
    adb push "${CARGO_TARGET_DIR:-target}/$target/release/$program" $folder/ >/dev/null
    arguments=
    for argument in "$@"; do
        if [ -f "$argument" ]; then
            adb push "$argument" $folder/ >/dev/null
            argument=$(basename "$argument")
        fi
        arguments="$arguments '$argument'"
    done
    adb shell "cd $folder && ./$program $arguments"
    ;;
*)
    echo "usage: tools/phone.sh test | run PROGRAM [ARGUMENTS]" >&2
    exit 2
    ;;
esac
