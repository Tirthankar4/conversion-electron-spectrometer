"""Small reader for the active Geant4 geometry definitions used in figures."""
import ast
import math
import re
from pathlib import Path


def _safe_number(expression, values):
    expression = (expression.strip().replace("^", "**")
                  .replace("std::sqrt", "sqrt").replace("CLHEP::pi", "pi"))
    tree = ast.parse(expression, mode="eval")

    def visit(node):
        if isinstance(node, ast.Expression):
            return visit(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return float(node.value)
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                and node.func.id == "sqrt" and len(node.args) == 1):
            return math.sqrt(visit(node.args[0]))
        if isinstance(node, ast.Name) and node.id in values:
            return float(values[node.id])
        if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div)):
            left, right = visit(node.left), visit(node.right)
            return left + right if isinstance(node.op, ast.Add) else left - right if isinstance(node.op, ast.Sub) else left * right if isinstance(node.op, ast.Mult) else left / right
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            return visit(node.operand) * (-1 if isinstance(node.op, ast.USub) else 1)
        raise ValueError(f"Unsupported C++ numeric expression: {expression}")

    return visit(tree)


def _definitions(source):
    values = {"mm": 1.0, "cm": 10.0, "m": 1000.0, "um": 0.001, "mm2": 1.0, "pi": math.pi,
              "deg": math.pi / 180.0, "perCent": 0.01}
    pattern = re.compile(r"(?:const\s+)?(?:G4double|G4int|constexpr\s+G4int)\s+(\w+)\s*=\s*([^;]+);")
    for name, expr in pattern.findall(source):
        try:
            values[name] = _safe_number(expr, values)
        except (ValueError, SyntaxError, ZeroDivisionError):
            continue
    return values


def _args(text):
    return [part.strip() for part in text.split(",")]


def load_design(project_root):
    """Read the plotted shield and detector dimensions from the Geant4 C++ sources."""
    source_dir = Path(project_root) / "src"
    detector_path = source_dir / "DetectorConstruction.cc"
    primary_path = source_dir / "PrimaryGeneratorAction.cc"
    if not detector_path.is_file() or not primary_path.is_file():
        raise FileNotFoundError(
            f"Expected Geant4 sources at {detector_path} and {primary_path}; "
            "figure 1 needs these sources to stay in sync with the simulation."
        )
    detector_text = detector_path.read_text(encoding="utf-8", errors="replace")
    primary_text = primary_path.read_text(encoding="utf-8", errors="replace")
    values = _definitions(detector_text)
    source_values = _definitions(primary_text)
    source_match = re.search(r"SetParticlePosition\s*\(\s*G4ThreeVector\s*\(([^)]*)\)", primary_text)
    if not source_match:
        raise ValueError(f"Could not find SetParticlePosition in {primary_path}")
    source_z = _safe_number(_args(source_match.group(1))[2], source_values)

    constants = {}
    for name in ("detectorActiveRadius", "detectorMountOuterRadius", "detectorRingRadius",
                 "detectorPlaneZ", "detectorArrayRotation", "detectorMountHalfThickness",
                 "detectorHalfThickness", "centralRegionRadius", "psBore"):
        if name in values:
            constants[name] = values[name]
    if "detectorActiveRadius" not in constants or "detectorPlaneZ" not in constants:
        raise ValueError(f"Could not read detector radius or plane from {detector_path}")
    outer_count_match = re.search(r"numberOfOuterDetectors\s*=\s*(\d+)", detector_text)
    outer_count = int(outer_count_match.group(1)) if outer_count_match else None
    if outer_count is None:
        raise ValueError(f"Could not find numberOfOuterDetectors in {detector_path}")
    if "detectorRingRadius" not in constants:
        raise ValueError(f"Could not evaluate detectorRingRadius in {detector_path}")

    # Pair each G4Cons definition with its placement. G4Cons uses two outer
    # radii and a half-length; convert all lengths to mm using the unit reader.
    shields = []
    cons_pattern = re.compile(r'G4Cons\s*\*\s*(\w+)\s*=\s*new\s+G4Cons\s*\(([^;]+)\);')
    for variable, arg_text in cons_pattern.findall(detector_text):
        args = _args(arg_text)
        if len(args) < 8:
            continue
        name = args[0].strip('"')
        placement = re.search(
            rf'new\s+G4PVPlacement\s*\([^;]*?G4ThreeVector\s*\(\s*[^,]+,\s*[^,]+,\s*([^)]*)\)\s*,\s*logic{name[0].upper() + name[1:]}\s*,\s*"phys{name[0].upper() + name[1:]}"',
            detector_text, re.S)
        # Source variable names (shieldTa -> logicShieldTa) are conventional;
        # fall back to matching the corresponding logical/physical name.
        if not placement:
            suffix = variable.removeprefix("shield")
            placement = re.search(
                rf'new\s+G4PVPlacement\s*\([^;]*?G4ThreeVector\s*\(\s*[^,]+,\s*[^,]+,\s*([^)]*)\)\s*,\s*logic{suffix}\s*,\s*"phys{variable}"',
                detector_text, re.S)
        if not placement:
            continue
        zc = _safe_number(placement.group(1), values)
        rin1, rout1 = (_safe_number(args[1], values), _safe_number(args[2], values))
        rin2, rout2 = (_safe_number(args[3], values), _safe_number(args[4], values))
        half = _safe_number(args[5], values)
        shields.append({"name": name, "z0": zc-half, "z1": zc+half,
                        "rin0": rin1, "rout0": rout1,
                        "rin1": rin2, "rout1": rout2})
    if not shields:
        raise ValueError(f"Could not parse G4Cons photon-shield placements in {detector_path}")
    shields.sort(key=lambda layer: layer["z0"])

    return {
        "shields": shields,
        "source_z": source_z,
        "detector_z": constants["detectorPlaneZ"],
        "detector_active_radius": constants["detectorActiveRadius"],
        "detector_ring_radius": constants["detectorRingRadius"],
        "detector_mount_outer_radius": constants.get("detectorMountOuterRadius"),
        "outer_detector_count": outer_count,
        "rotation_rad": constants.get("detectorArrayRotation", 0.0),
        "central_region_radius": constants.get("centralRegionRadius", 0.0),
        "total_detectors": outer_count,
    }
