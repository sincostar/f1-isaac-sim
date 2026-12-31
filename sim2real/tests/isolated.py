"""Run the full suite with a hard import barrier before test collection."""
from __future__ import annotations

import sys
from pathlib import Path


class BlockDeployment:
    def find_spec(self, fullname, path=None, target=None):
        if fullname.partition(".")[0] == "f1_ros2_deploy":
            raise AssertionError(f"Unexpected deployment dependency: {fullname}")
        return None


def main():
    guard = BlockDeployment()
    for name in tuple(sys.modules):
        guard.find_spec(name)
    sys.meta_path.insert(0, guard)
    try:
        import pytest

        return pytest.main([str(Path(__file__).resolve().parent), *sys.argv[1:]])
    finally:
        sys.meta_path.remove(guard)


if __name__ == "__main__":
    sys.exit(main())
