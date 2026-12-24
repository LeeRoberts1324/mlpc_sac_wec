"""Read configuration without modifying input files."""
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def config(name):
    return json.loads((ROOT / "configs" / (name + ".json")).read_text(encoding="utf-8"))


def load_plant(path=None):
    """Validate the subset of JSON Schema used by plant_schema.json."""
    plant = (json.loads(Path(path).read_text(encoding="utf-8")) if path
             else config("example_illustrative_plant"))

    def check(obj, schema, key):
        kind = schema["type"]
        if kind == "object":
            if (type(obj) is not dict or not set(schema["required"]) <= obj.keys()
                    or obj.keys() - schema["properties"].keys()):
                raise ValueError("Missing or unknown fields in " + key)
            for k, value in obj.items():
                check(value, schema["properties"][k], key + "." + k)
        elif kind == "string":
            if not isinstance(obj, str):
                raise ValueError(key)
        elif (type(obj) not in (int, float) or not math.isfinite(obj)
              or (kind == "integer" and type(obj) is not int)
              or obj <= schema.get("exclusiveMinimum", -math.inf)
              or obj < schema.get("minimum", -math.inf)
              or obj > schema.get("maximum", math.inf)):
            raise ValueError("Invalid plant input " + key)

    check(plant, config("plant_schema"), "plant")
    d = plant["drive"]
    if d["hard_lower"] >= d["hard_upper"]:
        raise ValueError("Stroke limits are reversed")
    return plant
