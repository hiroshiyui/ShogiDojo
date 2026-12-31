#!/bin/sh
# Build for Android and run on a phone connected with USB debugging.
#
#     tools/phone.sh test                      # all tests, on the phone
#     tools/phone.sh run evaluate nn.bin ...   # a program; copies files that exist here
#
# Needs the Android NDK (ANDROID_NDK_HOME) and the Rust target
# aarch64-linux-android. Everything on the phone stays in one folder,
# /data/local/tmp/dojo_engine.
#
# Everything runs on the phone's fastest cores only (two on a Nokia G50). The
# others stay free for Android: using all cores can freeze the phone. To choose
# other cores, set PHONE_CPUS to a hexadecimal mask, e.g. "c0" for cores 6 and 7.
set -eu
cd "$(dirname "$0")/.."
: "${ANDROID_NDK_HOME:?must name the folder of the Android NDK}"
folder=/data/local/tmp/dojo_engine
target=aarch64-linux-android
export CARGO_TARGET_AARCH64_LINUX_ANDROID_LINKER="$ANDROID_NDK_HOME/toolchains/llvm/prebuilt/linux-x86_64/bin/${target}24-clang"
adb shell mkdir -p $folder

# Runs on the phone: adds up the mask of all cores with the highest capacity.
find_fast_cores='
best=0; mask=0
for cpu in /sys/devices/system/cpu/cpu[0-9]*; do
    capacity=$(cat $cpu/cpu_capacity 2>/dev/null) || exit 1
    if [ $capacity -gt $best ]; then best=$capacity; mask=0; fi
    if [ $capacity -eq $best ]; then mask=$((mask | 1 << ${cpu##*cpu})); fi
done
printf %x $mask'
cpus=${PHONE_CPUS:-$(adb shell "$find_fast_cores")} || {
    echo "cannot find the fast cores: set PHONE_CPUS" >&2
    exit 1
}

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
    # Two tests at a time: more would only wait for the cores and fill the memory.
    adb shell "cd $folder && RUST_TEST_THREADS=2 taskset $cpus ./$name $*; code=\$?; rm $name; exit \$code"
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
    adb shell "cd $folder && taskset $cpus ./$program $arguments"
    ;;
*)
    echo "usage: tools/phone.sh test | run PROGRAM [ARGUMENTS]" >&2
    exit 2
    ;;
esac
