import subprocess
import sys
import unittest
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CLASSIFIER = PROJECT_ROOT / "src" / "classifier.py"


class ClassifierCommandTests(unittest.TestCase):
    def test_command_reports_training_selection_and_held_out_results(self) -> None:
        result = subprocess.run(
            [sys.executable, str(CLASSIFIER)],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            check=False,
            timeout=60,
        )

        self.assertEqual(result.returncode, 0, msg=result.stderr)
        self.assertIn("Cases: 569", result.stdout)
        self.assertIn("Features: 30", result.stdout)
        self.assertIn("Training-only cross-validation:", result.stdout)
        self.assertIn("Selection metric (malignant recall):", result.stdout)
        self.assertIn("Held-out accuracy:", result.stdout)
        self.assertIn("Classification report:", result.stdout)
        self.assertIn("Confusion matrix (rows=true, columns=predicted):", result.stdout)
        self.assertIn("malignant", result.stdout)
        self.assertIn("benign", result.stdout)


if __name__ == "__main__":
    unittest.main()
