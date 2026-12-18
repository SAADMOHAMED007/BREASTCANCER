"""Run from any working directory with the project environment."""

from replay import replay
from nested import run
from outputs import eda, article, summarize
from explain import explain

if __name__ == "__main__":
    eda()
    replay()
    article()
    run()
    summarize()
    explain()
