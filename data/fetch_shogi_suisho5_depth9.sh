#!/usr/bin/env bash
#
# Download nodchip's dataset shogi_suisho5_depth9, for NNUE training.
#
#     data/fetch_shogi_suisho5_depth9.sh
#
# The dataset is too large for most project folders (185 GB to download, and
# 320 GB more when unpacked), so the script asks for a parent folder on a disk
# with enough space. The files go to PARENT/shogi_suisho5_depth9/.
#
# You can stop with Ctrl+C and start again at any time: finished files are
# skipped and partial ones continue. Every file is checked with SHA-256.
#
# Afterwards, set SHOGIDOJO_DATA_DIR to the parent folder and unpack the files
# (see doc/nnue/NNUE_Training.md; the script prints the commands).

set -euo pipefail

NAME=shogi_suisho5_depth9
URL=https://huggingface.co/datasets/nodchip/$NAME/resolve/main
UNPACKED_SIZE=319716256600

# SHA-256, size in bytes, name. shuffled.bin is the small validation file.
FILES="
7590e12897e82633a2be727045df60ad8e34b0115d410804d0bbf55e1351b26a 289626920 shuffled.bin
c7dd5b399a048c8a34da5ef4ec1fd72ca72c27babd161a9bcf92975def87e763 24159191040 shuffled.7z.001
7b315a7a00f5677920894cf647df9f198f81c0c2b19489659852c8d78869bf2d 24159191040 shuffled.7z.002
46e2674065b5577f791d8037a38f6e642a027ac2bbdc1393a355c5df57892fc6 24159191040 shuffled.7z.003
b4427c6de9bc7419920328929b21988ceffc31dd546d281e5d24447340dd4f29 24159191040 shuffled.7z.004
8a7a31a7292b802c66867a129fdb20a0bb41f07fefc11c38ce1f51d261de9eb7 24159191040 shuffled.7z.005
f3293a9dbb092b2f976ebdd903c1e0cf94e25cf16ff9b0a156be7ac328ded542 24159191040 shuffled.7z.006
b067c5f017028c503394417843fe24771dce46b281725390ae3b4196be145e7c 24159191040 shuffled.7z.007
ebe83cbbaf3bf15fca119eb521f15a5989a9be9e000fc40e5eeb46658bc452a9 15521841976 shuffled.7z.008
"

source "$(dirname "${BASH_SOURCE[0]}")/fetch_common.sh"

echo "The dataset needs 185 GB, and 320 GB more when unpacked."
ask_folder "Parent folder with enough space" "${SHOGIDOJO_DATA_DIR:-}"
parent=$chosen
case $(stat -f -c %T "$parent") in
msdos | vfat) fail "'$parent' is a FAT disk, which cannot hold files over 4 GB" ;;
esac
mkdir -p "$parent/$NAME"
cd "$parent/$NAME"
be_the_only_one

to_unpack=0
[ -f train/shuffled.bin ] || to_unpack=$((UNPACKED_SIZE - $(size_of train/shuffled.bin.partial)))
check_space "$to_unpack"

curl -fsSL "$URL/README.md" -o README.md || fail "cannot reach $URL"
download_all

cat <<END

All files are complete. Next, tell the training where they are (for example in
~/.profile), and unpack the training data:

    export SHOGIDOJO_DATA_DIR="$parent"
    7z x "$PWD/shuffled.7z.001" -o"$PWD/train"
END
