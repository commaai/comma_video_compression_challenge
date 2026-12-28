"""build.py <work dir>: join the three parts into archive.zip."""
import sys
import zipfile
from pathlib import Path

from common import ENTRY
from archive import join, split

work = Path(sys.argv[1])
parts = [(work / name).read_bytes() for name in ('renderer.bin', 'motion.bin', 'maps.bin')]
blob = join(*parts)
assert split(blob) == tuple(parts)
# a fixed date, so that the same parts always give the same zip
info = zipfile.ZipInfo('x', (1980, 1, 1, 0, 0, 0))
with zipfile.ZipFile(ENTRY / 'archive.zip', 'w', zipfile.ZIP_STORED) as archive:
  archive.writestr(info, blob)
print('renderer %d, motion %d, maps %d bytes' % tuple(map(len, parts)))
