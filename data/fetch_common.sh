# Shared parts of the fetch_*.sh scripts in this folder. Not a program itself.
#
# The scripts set two variables before they call `download_all`:
#   URL    where the files are
#   FILES  one line per file: SHA-256, size in bytes, name

fail() {
    echo "Error: $*" >&2
    exit 1
}

gigabytes() {
    awk -v bytes="$1" 'BEGIN { printf "%.1f GB", bytes / 1e9 }'
}

# Size of a file in bytes; 0 if it does not exist.
size_of() {
    if [ -f "$1" ]; then stat -c %s "$1"; else echo 0; fi
}

# Ask for an existing folder and put its full path into $chosen.
#   ask_folder QUESTION DEFAULT      (the default may be empty)
ask_folder() {
    echo "$1${2:+ [$2]}:"
    read -r -p "> " chosen || true
    chosen=${chosen:-$2}
    chosen=${chosen/#\~\//$HOME/} # the shell does not expand a typed ~
    [ -n "$chosen" ] || fail "no folder given"
    # Not created here: a missing folder is often a disk that is not mounted,
    # and then the files would fill the system disk instead.
    [ -d "$chosen" ] || fail "'$chosen' does not exist (is the disk mounted?)"
    [ -w "$chosen" ] || fail "cannot write to '$chosen'"
    chosen=$(cd "$chosen" && pwd)
}

# Stop if something else is downloading into the current folder.
be_the_only_one() {
    exec 9>.fetch.lock
    flock -n 9 || fail "another fetch script is working in '$PWD'"
    if [ -n "$(find . -maxdepth 1 -name '*.part' -newermt '-60 seconds')" ]; then
        fail "a partial file in '$PWD' changed within the last minute.
Another download may be running. If not, try again in a minute."
    fi
}

# Check the free space in the current folder.
#   check_space BYTES_NEEDED_TO_UNPACK
check_space() {
    local size file free to_download=0
    while read -r _ size file; do
        [ -n "$file" ] || continue
        [ -f "$file" ] || to_download=$((to_download + size - $(size_of "$file.part")))
    done <<<"$FILES"
    free=$(df --output=avail -B1 . | tail -n 1 | tr -d ' ')
    echo "Folder:            $PWD"
    echo "Still to download: $(gigabytes "$to_download")"
    echo "Free space:        $(gigabytes "$free")"
    [ "$free" -ge "$to_download" ] || fail "not enough space for the download"
    if [ "$free" -lt $((to_download + $1)) ]; then
        echo "The download fits, but unpacking it here needs $(gigabytes "$1") more."
        read -r -p "Download anyway? [y/N] " answer || true
        [[ ${answer:-} == [yY]* ]] || fail "stopped; nothing was downloaded"
    fi
}

# Download all FILES into the current folder and check them. Finished files are
# skipped and partial ones continue, so an interrupted script can be repeated.
download_all() {
    local sum size file attempt different=0
    while read -r sum size file; do
        [ -n "$file" ] || continue
        if [ -f "$file" ]; then
            if [ "$(size_of "$file")" -eq "$size" ]; then
                echo "$file: already here"
            else
                echo "$file: a DIFFERENT version is already here; leaving it alone"
                different=1
            fi
            continue
        fi
        echo "$file: downloading $(gigabytes "$size")"
        for attempt in 1 2 3 4 5 6 7 8 9 10; do
            [ "$(size_of "$file.part")" -lt "$size" ] || break
            # -C - continues a partial file. Give up on a connection that has
            # delivered almost nothing for a minute, and try again.
            curl -fL --progress-bar -C - --connect-timeout 30 \
                --speed-limit 1000 --speed-time 60 \
                -o "$file.part" "$URL/$file" && break
            echo "$file: interrupted (attempt $attempt of 10)"
            sleep 10
        done
        [ "$(size_of "$file.part")" -ge "$size" ] ||
            fail "$file is incomplete. Start the script again to continue."
        echo "$file: checking"
        if ! echo "$sum  $file.part" | sha256sum -c --status; then
            rm "$file.part"
            fail "$file was damaged and has been removed. Start the script again."
        fi
        mv "$file.part" "$file"
    done <<<"$FILES"
    [ "$different" -eq 0 ] ||
        fail "some files have another size than expected (see above).
Move them away and start the script again to get the expected version."
}

for tool in curl sha256sum flock; do
    command -v "$tool" >/dev/null || fail "this script needs '$tool'"
done
