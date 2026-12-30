#!/usr/bin/env bash
#
# Download the wdoor (Floodgate) game records, for Bonanza training.
#
#     data/fetch_wdoor.sh
#
# These are the 16 yearly archives (2011 to 2026-04-10) that the v2 and v3
# networks were trained on: 1,590,854 games, 3.6 GB to download and about 25 GB
# more when unpacked. The script asks for the folder; the commands in the docs
# expect the default, which is this data/ folder.
#
# You can stop with Ctrl+C and start again at any time: finished files are
# skipped and partial ones continue. Every file is checked with SHA-256.
#
# The server's own page has newer games (see "Newer games" in
# doc/bonanza/Bonanza_Reference.md). This script always gets the same release,
# so that experiments can be repeated.

set -euo pipefail

URL=https://github.com/shogi-server/shogi-server/releases/download/2026-04-10
UNPACKED_SIZE=25000000000

# SHA-256 (as published by GitHub), size in bytes, name.
FILES="
107e0275ac1b9940abd641707d6fe7eae9049c99f3efd40920286c274569a477 109845441 wdoor2011.7z
3d638106cf9b13314d5c35ac6b0e5df271a9b54ff9f0181a5dae31cb42d49aad 175046621 wdoor2012.7z
f17f084d43aada6e3f6b2fe97cac73d7e7d54d8eee69501f69b7b8c37a7d3ce3 232851994 wdoor2013.7z
a49392b373ffc2809246f5e6319baeb4d9ee36995d7eb68d462ddd0e00cfcfac 166572904 wdoor2014.7z
24780b2b3a9ebbb094ff4199df9a0c47b2a1cc699ce205d91dcccb53665e81d2 191229593 wdoor2015.7z
ea2e9919e332914c89decca0e980fb490612b7eae491e0671d7c357a6d6cc525 227802443 wdoor2016.7z
31a43e57d92ad89ec17da441604922a814d565e93fe0638bc7e1a5ece249c14f 192495725 wdoor2017.7z
d5bc1e7996ec3e9aa3895e665a2bea588683002a1dd7a5fd3be1598d85eb3867 112075135 wdoor2018.7z
7e9d10b2e32f27eec57bbde0983a3eea5c847052a70b0dce58349cca6780624b 227086721 wdoor2019.7z
50ca62725bf7ad96349705c33459929f8602d22d47bcc115d6c3e2dc93a5e3dd 353649671 wdoor2020.7z
96182a29d30c4f851f20fbcd68a92afc06afa6b991092e78a6a39d5b14abaa60 368751730 wdoor2021.7z
e0c367f2a5224eed8a70e6b82ca87aaa16cf578ba2c9478c493b78828068cb60 304544768 wdoor2022.7z
d10ba4a2b9d67f751a66ea92cb23f24eeafd69e744dab1e62da3d8729dcfd5b9 355277214 wdoor2023.7z
4847d98cb297283f8c53e135107afcc083b90cd8933cb78fa8d1120e37f4e3e9 354255238 wdoor2024.7z
423504903f211316ec40f9c3d8dcc2e5faf392fc4d1334ede1489242a9d09baa 351630898 wdoor2025.7z
74e8e624d17884847a8ac0b6d9acd46763661ae5c8c36a229b044bbdf18994c5 88138027 wdoor2026.7z
"

source "$(dirname "${BASH_SOURCE[0]}")/fetch_common.sh"

echo "The archives need 3.6 GB, and about 25 GB more when unpacked."
ask_folder "Folder for the archives" "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$chosen"
be_the_only_one
check_space "$UNPACKED_SIZE"
download_all

cat <<END

All files are complete. Next, unpack them and make the sorted list of games:

    mkdir -p "$PWD/wdoor"
    for a in "$PWD"/wdoor20*.7z; do 7z x -aos -o"$PWD/wdoor" "\$a"; done
    find "$PWD/wdoor" -name '*.csa' | sort > "$PWD/wdoor_all_files.txt"

Then preprocess them: see doc/bonanza/Bonanza_Reference.md.
END
