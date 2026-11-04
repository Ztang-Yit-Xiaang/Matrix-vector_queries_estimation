"""Reproduce kernel builds, signatures, axiom checks, and preservation checks.

Run with a Python virtual environment. No experiments or oracle calls occur.
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import re
import subprocess

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
LEAN = ROOT / "lean"
LAKE = pathlib.Path("/Users/chenyixin/.elan/bin/lake")


def source_without_comments(text: str) -> str:
    out = []
    i = depth = 0
    while i < len(text):
        if text[i:i + 2] == "/-":
            depth += 1
            i += 2
        elif depth and text[i:i + 2] == "-/":
            depth -= 1
            i += 2
        elif not depth and text[i:i + 2] == "--":
            j = text.find("\n", i)
            i = len(text) if j < 0 else j
        else:
            out.append(text[i] if not depth else "\n" if text[i] == "\n" else " ")
            i += 1
    return "".join(out)


def declarations(path: pathlib.Path) -> list[dict]:
    """Track explicit Lean namespace/section scopes; omit private constants."""
    scopes: list[tuple[str, str]] = []
    found = []
    code = source_without_comments(path.read_text())
    for line in code.splitlines():
        stripped = line.strip()
        ns = re.match(r"namespace\s+(\S+)", stripped)
        if ns:
            scopes.append(("namespace", ns.group(1)))
            continue
        if re.match(r"(?:noncomputable\s+)?section(?:\s|$)", stripped):
            scopes.append(("section", ""))
            continue
        if re.match(r"end(?:\s|$)", stripped):
            if scopes:
                scopes.pop()
            continue
        m = re.match(r"(?:@\[.*?\]\s*)?(?:noncomputable\s+)?"
                     r"(theorem|lemma|def|abbrev|structure)\s+([\w'.]+)", stripped)
        if m:
            prefix = ".".join(name for kind, name in scopes if kind == "namespace")
            found.append({"name": prefix + "." + m.group(2), "kind": m.group(1),
                          "source": str(path.relative_to(ROOT))})
    return found


def run(args: list[str], log: str) -> dict:
    completed = subprocess.run(args, cwd=LEAN, text=True,
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    (HERE / log).write_text(completed.stdout)
    return {"command": args, "cwd": str(LEAN), "exit_code": completed.returncode,
            "log": log}


def main() -> None:
    modules = json.loads((HERE / "MODULES.json").read_text())
    all_decls = []
    prohibited = {}
    for module in modules:
        path = ROOT / module
        all_decls.extend(declarations(path))
        code = source_without_comments(path.read_text())
        hits = re.findall(r"\b(?:sorry|admit|native_decide|unsafe)\b|^\s*axiom\b",
                          code, flags=re.M)
        if hits:
            prohibited[module] = hits
    for name in ["cantelli_centered_of_second_moment",
                 "upper_confidence_of_variance_envelope",
                 "norm_prior_confidence_of_variance_envelope"]:
        all_decls.append({"name": "RandNLA." + name, "kind": "theorem",
                          "source": "lean/RandNLA/CantelliCertificate.lean"})
    (HERE / "DECLARATIONS.json").write_text(json.dumps(all_decls, indent=2) + "\n")
    audit = ["import RandNLA.MatrixConfidence", "", "set_option pp.universes true",
             "set_option pp.explicit true", "set_option pp.fullNames true",
             ""]
    for decl in all_decls:
        audit += [f"#check @{decl['name']}", f"#print axioms {decl['name']}"]
        if decl["kind"] == "structure":
            audit.append(f"#check @{decl['name']}.mk")
    (HERE / "AxiomAudit.lean").write_text("\n".join(audit) + "\n")
    commands = [run([str(LAKE), "build", "RandNLA.MatrixConfidence", "RandNLA"],
                    "build.log"),
                run([str(LAKE), "env", "lean", str(HERE / "AxiomAudit.lean")],
                    "signatures-and-axioms.log"),
                run([str(LAKE), "env", "lean", "Audit.lean"], "legacy-axioms.log")]
    audit_text = (HERE / "signatures-and-axioms.log").read_text()
    axioms = {}
    unexpected_axioms = {}
    for name, raw in re.findall(r"'([^']+)' depends on axioms:\s*\[([^\]]*)\]", audit_text):
        names = re.findall(r"([A-Za-z_][A-Za-z_0-9.]*)", re.sub(r"\.\{[^}]*\}", "", raw))
        axioms[name] = names
        unexpected = sorted(set(names) - {"propext", "Classical.choice", "Quot.sound"})
        if unexpected:
            unexpected_axioms[name] = unexpected
    for name in re.findall(r"'([^']+)' does not depend on any axioms", audit_text):
        axioms[name] = []
    before = json.loads((HERE / "protected_hashes_before.json").read_text())
    mutable = set(modules)
    changed = []
    checked = 0
    for name, digest in before.items():
        if name in mutable:
            continue  # These files were created during this formalization turn.
        checked += 1
        path = ROOT / name
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            changed.append(name)
    concurrent_metadata = {
        "presentations/Adaptive_Hutchpp_Presentation_20261015/Beamer_v27_20261021/REVISION_VALIDATION.json",
        "presentations/Adaptive_Hutchpp_Presentation_20261015/output/SLIDE_CHANGELOG.md",
    }
    concurrent = []
    for name in changed:
        if name in concurrent_metadata:
            path = ROOT / name
            concurrent.append({"path": name, "before_sha256": before[name],
                               "after_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                               "note": "Concurrent metadata update outside this proof task; retained without modification."})
    unexpected_changes = sorted(set(changed) - concurrent_metadata)
    status = {"commands": commands, "public_declarations_audited": len(axioms),
              "public_declarations_registered": len(all_decls), "axioms": axioms,
              "unexpected_axioms": unexpected_axioms, "prohibited_source_tokens": prohibited,
              "protected_files_checked": checked, "protected_files_changed": changed,
              "all_protected_files_byte_identical": not changed,
              "concurrent_metadata_updates_retained": concurrent,
              "unexpected_content_changes": unexpected_changes,
              "all_registered_declarations_audited": set(axioms) == {d["name"] for d in all_decls},
              "experiments_or_oracle_queries_run": False}
    status["proof_checks_passed"] = (
        all(c["exit_code"] == 0 for c in commands) and not unexpected_axioms and
        not prohibited and status["all_registered_declarations_audited"])
    status["fixed_matrix_model_target_complete"] = status["proof_checks_passed"]
    status["preservation_status"] = (
        "Protected content unchanged; concurrent metadata updates retained and recorded."
        if not unexpected_changes else "Unexpected content changes require inspection.")
    (HERE / "VALIDATION.json").write_text(json.dumps(status, indent=2) + "\n")
    okay = (all(c["exit_code"] == 0 for c in commands) and not unexpected_changes and
            not unexpected_axioms and not prohibited and status["all_registered_declarations_audited"])
    print(json.dumps({"passed": okay, "declarations": len(all_decls),
                      "protected_files": checked, "changed": changed,
                      "command_exit_codes": [c["exit_code"] for c in commands]}))
    if not okay:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
