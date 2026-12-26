"""Keep page tests away from the live data/betting_model.db."""
import os
import tempfile
from unittest import mock

import model.database
import model.nba_opportunities


class TempDatabase:
    """Mixin: point every default database path at a temporary file."""

    def setUp(self):
        super().setUp()
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        path = os.path.join(folder.name, "betting_model.db")
        for module in (model.database, model.nba_opportunities):
            patcher = mock.patch.object(module, "DATABASE_PATH", path)
            patcher.start()
            self.addCleanup(patcher.stop)
