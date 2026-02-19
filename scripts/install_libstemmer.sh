#!/usr/bin/env bash
# Install libstemmer_c (static lib + headers) to a prefix so setup.py can find it
# without hardcoded paths. Run this from the libstemmer_c source directory after
# building with `make`.
#
# Usage:
#   cd /path/to/libstemmer_c-3.0.0
#   make
#   /path/to/search-engine/scripts/install_libstemmer.sh [PREFIX]
#
# Examples:
#   ./install_libstemmer.sh                    # install to /usr/local (needs sudo)
#   ./install_libstemmer.sh "$HOME/.local"     # install to ~/.local (no sudo)

set -e
PREFIX="${1:-/usr/local}"
# Must be run from libstemmer_c source dir (where libstemmer.a and include/ live)
STEMMER_DIR="$(pwd)"

if [[ ! -f "$STEMMER_DIR/libstemmer.a" ]] || [[ ! -d "$STEMMER_DIR/include" ]]; then
  echo "Error: libstemmer.a or include/ not found. Run this script from the libstemmer_c source directory after 'make'." >&2
  exit 1
fi

INSTALL_LIB="$PREFIX/lib"
INSTALL_INC="$PREFIX/include"
mkdir -p "$INSTALL_LIB" "$INSTALL_INC"
cp -v "$STEMMER_DIR/libstemmer.a" "$INSTALL_LIB/"
cp -Rv "$STEMMER_DIR/include/"* "$INSTALL_INC/"
echo "Installed libstemmer to $PREFIX (lib + include)."
echo "You can remove the hardcoded stemmer path from setup.py if it already checks $INSTALL_LIB / $INSTALL_INC."
