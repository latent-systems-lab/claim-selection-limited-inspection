"""Optional recollection; the runner enforces explicit live authorization."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'study'))
from runner import main
if __name__ == '__main__':
    main()
