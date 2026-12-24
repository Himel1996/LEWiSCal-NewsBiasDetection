"""Current finalized summaries; historical55-case outputs remain archived separately."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.arr_m8_followup.recompute_finalized_results import main
if __name__=="__main__": main()
