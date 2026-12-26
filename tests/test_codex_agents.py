import unittest
from pathlib import Path

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    try:
        import tomli as tomllib
    except ModuleNotFoundError:
        tomllib = None


ROOT = Path(__file__).resolve().parents[1]
AGENTS = ROOT / ".codex" / "agents"
ROLES = ("researcher", "code_researcher", "developer", "reviewer")


class CodexAgentTests(unittest.TestCase):
    def test_workflow_points_to_each_project_role(self) -> None:
        workflow = (ROOT / "AGENTS.md").read_text(encoding="utf-8")
        for role in ROLES:
            with self.subTest(role=role):
                path = AGENTS / f"{role}.toml"
                self.assertTrue(path.is_file(), f"Missing {path}")
                target = path.relative_to(ROOT).as_posix()
                self.assertIn(f"]({target})", workflow)

    @unittest.skipIf(tomllib is None, "TOML parsing requires Python 3.11+ or tomli")
    def test_roles_are_addressable_by_name(self) -> None:
        definitions = {}
        for path in sorted(AGENTS.glob("*.toml")):
            with self.subTest(file=path.name):
                agent = tomllib.loads(path.read_text(encoding="utf-8"))
                for field in ("name", "description", "developer_instructions"):
                    self.assertIsInstance(agent.get(field), str, field)
                    self.assertTrue(agent[field].strip(), field)
                name = agent["name"]
                self.assertNotIn(name, definitions, f"Duplicate agent name {name}")
                definitions[name] = path

        for role in ROLES:
            with self.subTest(role=role):
                self.assertEqual(definitions.get(role), AGENTS / f"{role}.toml")
