# Search Engine

## Setup

To be able to use `nlp`, our tokenizer library, you have to first run:

`python -m spacy download en_core_web_sm`

## C extension (libstemmer)

The `search_engine_core` extension links against the Snowball libstemmer C library. Install it so the build can find it (no hardcoded paths):

1. **Build libstemmer_c** (from the [Snowball download page](https://snowballstem.org/download.html)):
   ```bash
   cd /path/to/libstemmer_c-3.0.0
   make
   ```

2. **Install to a standard prefix** (pick one):
   - **System-wide** (recommended if you have sudo):
     ```bash
     sudo cp libstemmer.a /usr/local/lib/
     sudo cp -r include/* /usr/local/include/
     ```
   - **User-local** (no sudo): from the libstemmer_c directory run:
     ```bash
     /path/to/search-engine/scripts/install_libstemmer.sh "$HOME/.local"
     ```
     (Or copy `libstemmer.a` to `~/.local/lib/` and `include/*` to `~/.local/include/`.)

   Alternatively, use a custom path and set `STEMMER_PREFIX` when building:
   ```bash
   export STEMMER_PREFIX=/path/to/libstemmer_c-3.0.0
   pip install -e .
   ```
