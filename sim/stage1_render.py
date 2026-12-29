import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import cams, scenario
from render import shoot
out = Path(__file__).resolve().parents[1] / "out/s1/frames"
shoot([{"out": f"{k}_{cams.vid(c, i)}", "cam": c, "view": i, "mov": scenario.state(k)} for k in range(len(scenario.S1)) for c, i in cams.VIEWS], out, scenario.BASE)
