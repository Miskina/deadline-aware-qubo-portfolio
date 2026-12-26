"""Which package may import which: what runs at decision time, and the simulator, never import what fits it or makes the instances."""
import ast
import unittest
from pathlib import Path

PACKAGE = Path(__file__).resolve().parents[1] / "src/qubo_portfolio"
TABLES = PACKAGE / "features/tables.py"     # a command: it asks the fits which instances they need


def imported(path):
    """The absolute names of every module and name a file imports."""
    here = ("qubo_portfolio", *path.relative_to(PACKAGE).parts[:-1])
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Import):
            yield from (a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            base = ".".join((*here[:len(here) - node.level + 1], *filter(None, [node.module]))) if node.level else node.module or ""
            yield from (f"{base}.{a.name}" for a in node.names)


class Layers(unittest.TestCase):
    def test_fitting_is_not_imported_by_what_it_fits(self):
        for folder in ("prediction", "scheduling", "execution", "data", "features", "instances"):
            for path in (PACKAGE / folder).rglob("*.py"):
                bad = [x for x in imported(path) if x.startswith("qubo_portfolio.fitting") and path != TABLES]
                self.assertEqual(bad, [], path)

    def test_features_are_computed_without_models_or_files(self):
        for path in set((PACKAGE / "features").rglob("*.py")) - {TABLES}:
            bad = [x for x in imported(path) if x.startswith("qubo_portfolio.") and not x.startswith(("qubo_portfolio.features", "qubo_portfolio.data."))]
            self.assertEqual(bad, [], path)

    def test_only_the_commands_make_tables_or_instances(self):
        for path in PACKAGE.rglob("*.py"):
            for command in ("features/tables.py", "instances"):
                if not path.is_relative_to(PACKAGE / command):
                    module = f"qubo_portfolio.{command.removesuffix('.py').replace('/', '.')}"
                    self.assertEqual([x for x in imported(path) if x == module or x.startswith(f"{module}.")], [], path)

    def test_the_reader_sees_relative_imports(self):
        self.assertIn("qubo_portfolio.prediction.timing", list(imported(PACKAGE / "fitting/static_portfolio.py")))


if __name__ == "__main__":
    unittest.main()
