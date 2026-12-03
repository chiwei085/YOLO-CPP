#!/bin/sh
# Install the `yoco` command for the current user (Linux x86_64):
#
#   curl -fsSL https://raw.githubusercontent.com/chiwei085/YOLO-CPP/main/install.sh | sh
#
# It unpacks the latest release into ~/.local/share/yoco and puts a `yoco`
# launcher in ~/.local/bin. Nothing else is touched; to uninstall, delete both.
#
#   YOLO_CPP_VERSION=0.2.0    install that release instead of the latest
#   YOLO_CPP_PREFIX=/opt/x    install under /opt/x instead of ~/.local
#   YOLO_CPP_ARCHIVE=file     install from a downloaded archive
set -eu

repo=https://github.com/chiwei085/YOLO-CPP
prefix=${YOLO_CPP_PREFIX:-$HOME/.local}

if [ "$(uname -s)-$(uname -m)" != Linux-x86_64 ]; then
    echo "yoco: releases are built for Linux x86_64 only; build from source: $repo" >&2
    exit 1
fi

work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT

archive=${YOLO_CPP_ARCHIVE:-}
if [ -z "$archive" ]; then
    version=${YOLO_CPP_VERSION:-}
    if [ -z "$version" ]; then
        # /releases/latest redirects to /releases/tag/v<version>
        version=$(curl -fsSLI -o /dev/null -w '%{url_effective}' "$repo/releases/latest" | sed 's|.*/v||')
    fi
    archive=$work/yoco.tar.gz
    echo "Downloading yoco $version"
    curl -fSL --progress-bar -o "$archive" \
        "$repo/releases/download/v$version/yoco-$version-linux-x86_64.tar.gz"
fi

mkdir "$work/unpacked"
tar xzf "$archive" -C "$work/unpacked" --strip-components=1
"$work/unpacked/yoco" --version > /dev/null  # refuse to install what does not run

rm -rf "$prefix/share/yoco"
mkdir -p "$prefix/share" "$prefix/bin"
mv "$work/unpacked" "$prefix/share/yoco"
printf '#!/bin/sh\nexec "%s/share/yoco/yoco" "$@"\n' "$prefix" > "$prefix/bin/yoco"
chmod +x "$prefix/bin/yoco"

echo "Installed $("$prefix/bin/yoco" --version) to $prefix/bin/yoco"
case ":$PATH:" in
    *":$prefix/bin:"*) ;;
    *) echo "$prefix/bin is not on your PATH. Add it with:"
       echo "  echo 'export PATH=\"$prefix/bin:\$PATH\"' >> ~/.profile && . ~/.profile" ;;
esac
