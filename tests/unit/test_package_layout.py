import unittest

import agent_tool_reliability
import agent_tool_reliability.agent
import agent_tool_reliability.evaluation
import agent_tool_reliability.models
import agent_tool_reliability.utils


class PackageLayoutTest(unittest.TestCase):
    def test_package_and_responsibility_namespaces_are_importable(self) -> None:
        self.assertEqual(agent_tool_reliability.__version__, "0.1.0")


if __name__ == "__main__":
    unittest.main()
