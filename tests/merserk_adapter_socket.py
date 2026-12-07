
import importlib.util
import json
from pathlib import Path

spec = importlib.util.spec_from_file_location("adapter_sequence_fake", Path(__file__).parent / "test_merserk_temporal.py")
fake = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fake)


class AdapterSocket(fake.Socket):
    instances = []
    error_after = None
    ready_fields = {}
    result_fields = {}

    def send(self, data):
        if isinstance(data, str):
            value = json.loads(data)
            if value.get("version") in (1, 2):
                self.ready_fields = {}
                if "independent_iterations" in value:
                    self.ready_fields["independent_iterations"] = value["independent_iterations"]
        return super().send(data)
