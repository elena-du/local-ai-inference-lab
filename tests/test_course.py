import importlib.util
from pathlib import Path


def test_course_structure_is_consistent() -> None:
    path = Path(__file__).resolve().parents[1] / "tools" / "check_course.py"
    spec = importlib.util.spec_from_file_location("check_course", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.check() == []
