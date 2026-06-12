"""Quick check of the ZIP file integrity."""
import os

fpath = r'data\FullIJCNN2013.zip'
fsize = os.path.getsize(fpath)
print(f'File size: {fsize:,} bytes ({fsize/1024/1024:.1f} MB)')

with open(fpath, 'rb') as f:
    # Check last 1024 bytes for End-of-Central-Directory
    f.seek(-1024, 2)
    tail = f.read()
    idx = tail.rfind(b'PK\x05\x06')
    if idx >= 0:
        print(f'EOCD signature found at offset {fsize - 1024 + idx}')
    else:
        print('EOCD signature NOT found in last 1024 bytes')
    
    # Check for ZIP64 EOCD
    idx64 = tail.rfind(b'PK\x06\x06')
    if idx64 >= 0:
        print(f'ZIP64 EOCD found at offset {fsize - 1024 + idx64}')
    else:
        print('ZIP64 EOCD NOT found')
    
    print(f'Last 32 bytes hex: {tail[-32:].hex()}')
