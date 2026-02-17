#!/usr/bin/env bash

# Random TSV Subset Generator
# Creates a random subset of a TSV file with specified size

set -euo pipefail

# Default options
VERBOSE=false
NO_HEADER=false

show_help() {
    cat << EOF
Usage: $(basename "$0") [OPTIONS] <source.tsv> <size> [output.tsv]

Create a random subset of a TSV file.

ARGUMENTS:
    source.tsv    Source TSV file to sample from
    size          Target size (supports K, M, G suffixes, e.g., 10M, 500K)
    output.tsv    Output file path (optional, defaults to <source-basename>-<size>.tsv)

OPTIONS:
    -h, --help          Show this help message and exit
    -v, --verbose       Show verbose output during processing
    --no-header         Don't preserve the first line as a header
    
EXAMPLES:
    # Create a 10MB subset with auto-generated filename
    $(basename "$0") msmarco-docs.tsv 10M
    
    # Create a 10MB subset with custom filename
    $(basename "$0") msmarco-docs.tsv 10M msmarco-docs-10M.tsv
    
    # Create a 500KB subset with verbose output
    $(basename "$0") -v msmarco-docs.tsv 500K small-sample.tsv
    
    # Create subset without preserving header
    $(basename "$0") --no-header data.tsv 1M subset.tsv

NOTES:
    - The first line is preserved as a header by default
    - Rows are randomly shuffled before truncation
    - Size is in bytes; truncation may cut the last line
    - Supports dd-style size suffixes (K=1024, M=1024^2, G=1024^3)

EOF
}

# Parse options
POSITIONAL_ARGS=()
while [[ $# -gt 0 ]]; do
    case $1 in
        -h|--help)
            show_help
            exit 0
            ;;
        -v|--verbose)
            VERBOSE=true
            shift
            ;;
        --no-header)
            NO_HEADER=true
            shift
            ;;
        -*|--*)
            echo "Error: Unknown option $1"
            echo "Use --help for usage information"
            exit 1
            ;;
        *)
            POSITIONAL_ARGS+=("$1")
            shift
            ;;
    esac
done

# Restore positional parameters
set -- "${POSITIONAL_ARGS[@]}"

if [[ $# -lt 2 || $# -gt 3 ]]; then
    echo "Error: Expected 2 or 3 arguments, got $#"
    echo
    show_help
    exit 1
fi

SOURCE="$1"
SIZE="$2"

# Generate default output filename if not provided
if [[ $# -eq 3 ]]; then
    OUTPUT="$3"
else
    # Extract basename without extension and create default name
    SOURCE_BASENAME=$(basename "$SOURCE" .tsv)
    OUTPUT="${SOURCE_BASENAME}-${SIZE}.tsv"
    [[ "$VERBOSE" == true ]] && echo "Using default output filename: $OUTPUT"
fi

# Validate source file
if [[ ! -f "$SOURCE" ]]; then
    echo "Error: source file '$SOURCE' does not exist."
    exit 1
fi

# Validate output directory
OUTPUT_DIR=$(dirname "$OUTPUT")
if [[ ! -d "$OUTPUT_DIR" ]]; then
    echo "Error: output directory '$OUTPUT_DIR' does not exist."
    exit 1
fi

# Get source size in bytes
SOURCE_SIZE=$(stat -c '%s' "$SOURCE")
[[ "$VERBOSE" == true ]] && echo "Source file size: ${SOURCE_SIZE} bytes"

# Parse SIZE into bytes using dd (supports K, M, G suffixes)
REQUESTED_SIZE_BYTES=$(printf "%s\n" "$SIZE" | xargs -I {} sh -c 'dd if=/dev/null of=/dev/stdout bs={} count=1 2>/dev/null | wc -c')

if (( REQUESTED_SIZE_BYTES > SOURCE_SIZE )); then
    echo "Error: requested size $SIZE (${REQUESTED_SIZE_BYTES} bytes) is larger than source file (${SOURCE_SIZE} bytes)."
    exit 1
fi

[[ "$VERBOSE" == true ]] && echo "Requested size: ${REQUESTED_SIZE_BYTES} bytes"

# Create temporary file
TMP_FILE="${OUTPUT}.tmp.$$"
trap "rm -f '$TMP_FILE'" EXIT

[[ "$VERBOSE" == true ]] && echo "Shuffling and creating subset..."

# Build the subset
if [[ "$NO_HEADER" == true ]]; then
    # No header preservation - shuffle all lines
    shuf "$SOURCE" > "$TMP_FILE"
else
    # Preserve header, shuffle body
    {
        head -n 1 "$SOURCE"
        tail -n +2 "$SOURCE" | shuf
    } > "$TMP_FILE"
fi

[[ "$VERBOSE" == true ]] && echo "Truncating to requested size..."

# Truncate to requested size (this may cut a line)
truncate -s "$SIZE" "$TMP_FILE"

# Move to final location
mv "$TMP_FILE" "$OUTPUT"

# Get actual output size
OUTPUT_SIZE=$(stat -c '%s' "$OUTPUT")

echo "✓ Created random subset '$OUTPUT'"
echo "  Size: ${OUTPUT_SIZE} bytes (requested: ${REQUESTED_SIZE_BYTES} bytes)"
[[ "$VERBOSE" == true ]] && echo "  Source: '$SOURCE' (${SOURCE_SIZE} bytes)"
