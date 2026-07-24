# Auto-generated loader for the exact V0.1 source.
from pathlib import Path

_parts = sorted((Path(__file__).parent / "eventnet_src").glob("part_*.txt"))
_source = "".join(p.read_text() for p in _parts)
exec(compile(_source, __file__, "exec"), globals(), globals())
