"""pytest: модулі hw2 і спільне ядро core імпортуються з цієї папки та кореня репозиторію."""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
