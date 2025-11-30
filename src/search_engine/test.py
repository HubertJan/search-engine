import struct, mmap, os, binascii

def try_decodes(b):
    out = {}
    try:
        out['utf8'] = b.decode('utf-8')
    except Exception as e:
        out['utf8_error'] = str(e)
    # try utf-16 variants only when length even (common when UTF-16 was written)
    if len(b) % 2 == 0:
        try:
            out['utf16le'] = b.decode('utf-16le')
        except Exception as e:
            out['utf16le_error'] = str(e)
        try:
            out['utf16be'] = b.decode('utf-16be')
        except Exception as e:
            out['utf16be_error'] = str(e)
    # fallback
    try:
        out['latin1'] = b.decode('latin-1')
    except Exception as e:
        out['latin1_error'] = str(e)
    return out

def inspect_tokens(path):
    with open(path, "rb") as f:
        mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        buf = mm
        size = len(buf)
        off = 0
        if off + 4 > size:
            print("file too small")
            return
        (N,) = struct.unpack_from("<I", buf, off)
        off += 4
        print("N tokens:", N)
        for i in range(N):
            if off + 2 > size:
                print("truncated before token length at index", i)
                return
            (tlen,) = struct.unpack_from("<H", buf, off)
            off += 2
            if off + tlen > size:
                print("truncated in token string at index", i)
                return
            token_bytes = buf[off:off+tlen]
            # Try decode utf-8; if it fails print diagnostic
            try:
                token = token_bytes.decode('utf-8')
            except Exception as e:
                print("---- Problem token index", i, "offset", off, "tlen", tlen, "----")
                print("raw hex:", binascii.hexlify(token_bytes))
                decs = try_decodes(token_bytes)
                for k,v in decs.items():
                    print(f"{k}: {v}")
                # show 32 bytes before/after (if available)
                start = max(0, off-32)
                end = min(size, off+tlen+32)
                print("context hex:", binascii.hexlify(buf[start:end]))
                # stop after first problem
                return
            off += tlen
            # skip postings metadata (16 bytes)
            if off + 16 > size:
                print("truncated after token at index", i)
                return
            off += 16
        print("finished scanning tokens.idx, no decode errors found")

# Example usage:
inspect_tokens("index_small/tokens.idx")
