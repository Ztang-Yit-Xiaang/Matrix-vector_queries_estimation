"""Rebuild the random-history lift and audit exact signatures and dependencies.

Run in the existing Python virtual environment. No experiment or oracle calls.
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
ALLOWED = {"propext", "Classical.choice", "Quot.sound"}


def digest(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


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
    scopes = []
    found = []
    for line in source_without_comments(path.read_text()).splitlines():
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
                     r"(theorem|lemma|def|abbrev|structure)\s+([«»\w'.]+)", stripped)
        if m:
            prefix = ".".join(n for k, n in scopes if k == "namespace")
            lean_name = prefix + "." + m.group(2)
            name = lean_name.replace("«", "").replace("»", "")
            found.append({"name": name, "lean_name": lean_name, "kind": m.group(1),
                          "source": str(path.relative_to(ROOT))})
    return found


def run(args: list[str], log: str) -> dict:
    completed = subprocess.run(args, cwd=LEAN, text=True,
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    (HERE / log).write_text(completed.stdout)
    return {"command": args, "cwd": str(LEAN), "exit_code": completed.returncode, "log": log}


def write_public_signatures(audit_text: str) -> None:
    short_names = [
        "ModelHistoryMeasurable", "ModelHistoryMeasurable.mk",
        "OriginalHistoryMeasurable", "OriginalHistoryMeasurable.mk",
        "PaidHistoryMeasurable", "PaidHistoryMeasurable.mk",
        "streamLaw", "prefix_map", "fresh_stream_condDistrib",
        "conditional_event_probability", "fresh_condDistrib",
        "original_history_certificate", "paid_history_certificate",
        "original_history_fixed_confidence", "paid_history_fixed_confidence",
        "original_procedure_certificate", "paid_procedure_certificate",
    ]
    lines = audit_text.splitlines()
    blocks = []
    for short in short_names:
        name = "RandNLA.HistoryCertificate." + short
        pattern = re.compile(r"^@?" + re.escape(name) + r"(?:\.\{| :)")
        for i, line in enumerate(lines):
            if not pattern.match(line):
                continue
            block = [line]
            for nxt in lines[i + 1:]:
                if nxt and not nxt[0].isspace():
                    break
                block.append(nxt)
            blocks.append("\n".join(block).rstrip())
            break
        else:
            raise ValueError("Missing exact signature: " + name)
    (HERE / "PUBLIC_SIGNATURES.txt").write_text(
        "Exact fully explicit Lean signatures, extracted from the successful axiom audit.\n\n"
        + "\n\n".join(blocks) + "\n")


def main() -> None:
    modules = json.loads((HERE / "MODULES.json").read_text())
    decls, prohibited = [], {}
    for module in modules:
        path = ROOT / module
        decls.extend(declarations(path))
        hits = re.findall(r"\b(?:sorry|admit|native_decide|unsafe|axiom)\b",
                          source_without_comments(path.read_text()), flags=re.M)
        if hits:
            prohibited[module] = hits
    (HERE / "DECLARATIONS.json").write_text(json.dumps(decls, indent=2) + "\n")
    audit = ["import RandNLA.HistoryConfidence", "", "set_option pp.universes true",
             "set_option pp.explicit true", "set_option pp.fullNames true", ""]
    for d in decls:
        audit += [f"#check @{d['lean_name']}", f"#print axioms {d['lean_name']}"]
        if d["kind"] == "structure":
            audit.append(f"#check @{d['lean_name']}.mk")
    (HERE / "AxiomAudit.lean").write_text("\n".join(audit) + "\n")
    commands = [
        run([str(LAKE), "build", "RandNLA.HistoryConfidence", "RandNLA.MatrixConfidence", "RandNLA"], "build.log"),
        run([str(LAKE), "env", "lean", str(HERE / "AxiomAudit.lean")], "signatures-and-axioms.log"),
        run([str(LAKE), "env", "lean", str(ROOT / "results/matrix_certificate_lean_20261021/AxiomAudit.lean")], "matrix-axioms-regression.log"),
        run([str(LAKE), "env", "lean", "Audit.lean"], "legacy-axioms-regression.log"),
    ]
    audit_text = (HERE / "signatures-and-axioms.log").read_text()
    if commands[1]["exit_code"] == 0:
        write_public_signatures(audit_text)
    axioms, unexpected = {}, {}
    for name, raw in re.findall(r"'([^']+)' depends on axioms:\s*\[([^\]]*)\]", audit_text):
        name = name.replace("«", "").replace("»", "")
        names = re.findall(r"([A-Za-z_][A-Za-z_0-9.]*)", re.sub(r"\.\{[^}]*\}", "", raw))
        axioms[name] = names
        extra = sorted(set(names) - ALLOWED)
        if extra:
            unexpected[name] = extra
    for name in re.findall(r"'([^']+)' does not depend on any axioms", audit_text):
        axioms[name.replace("«", "").replace("»", "")] = []
    before = json.loads((HERE / "protected_hashes_before.json").read_text())
    changed = []
    for name, old_hash in before.items():
        path = ROOT / name
        if not path.is_file() or digest(path) != old_hash:
            changed.append({"path": name, "before_sha256": old_hash,
                            "after_sha256": digest(path) if path.is_file() else None})
    reviewed = json.loads((HERE / "CONCURRENT_CHANGES.json").read_text())
    expected_changes = {(c["path"], c["before_sha256"], c["after_sha256"]) for c in reviewed}
    unexpected_changes = [c for c in changed if
        (c["path"], c["before_sha256"], c["after_sha256"]) not in expected_changes]
    artifacts = []
    for module in modules:
        source = ROOT / module
        olean = LEAN / ".lake/build/lib/lean" / pathlib.Path(module).relative_to("lean").with_suffix(".olean")
        artifacts.append({"source": module, "source_sha256": digest(source),
                          "olean": str(olean.relative_to(ROOT)),
                          "olean_sha256": digest(olean) if olean.is_file() else None})
    (HERE / "BUILD_ARTIFACTS.json").write_text(json.dumps(artifacts, indent=2) + "\n")
    registered = {d["name"] for d in decls}
    assumptions = json.loads((HERE / "ASSUMPTION_REGISTER.json").read_text())
    version_checks = []
    for key, version in assumptions["source_versions"].items():
        actual = digest(ROOT / version["path"])
        version_checks.append({"key": key, "path": version["path"],
            "expected_sha256": version["sha256"], "actual_sha256": actual,
            "matches": actual == version["sha256"]})
    nodes = json.loads((HERE / "DEPENDENCY_REGISTER.json").read_text())["nodes"]
    visited, active = set(), set()
    def visit(node: str) -> None:
        if node in active:
            raise ValueError("Dependency cycle: " + node)
        if node in visited:
            return
        active.add(node)
        for dep in nodes[node]:
            visit(dep)
        active.remove(node)
        visited.add(node)
    for node in nodes:
        visit(node)
    result = {"commands": commands, "public_declarations_registered": len(decls),
              "public_declarations_audited": len(axioms), "axioms": axioms,
              "unexpected_axioms": unexpected, "prohibited_source_tokens": prohibited,
              "all_registered_declarations_audited": set(axioms) == registered,
              "missing_audits": sorted(registered - set(axioms)),
              "extra_audits": sorted(set(axioms) - registered),
              "protected_files_checked": len(before), "protected_files_changed": changed,
              "all_protected_files_byte_identical": not changed,
              "concurrent_presentation_changes_retained": reviewed,
              "unexpected_protected_changes": unexpected_changes,
              "source_version_hash_checks": version_checks,
              "dependency_register_acyclic": True,
              "experiments_or_oracle_queries_run": False}
    result["proof_checks_passed"] = (all(c["exit_code"] == 0 for c in commands)
        and not unexpected and not prohibited and set(axioms) == registered
        and all(a["olean_sha256"] for a in artifacts)
        and all(v["matches"] for v in version_checks))
    result["history_lift_target_complete"] = result["proof_checks_passed"]
    (HERE / "VALIDATION.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"proof_checks_passed": result["proof_checks_passed"],
                      "declarations": len(decls), "protected_files": len(before),
                      "protected_files_changed": [c["path"] for c in changed],
                      "command_exit_codes": [c["exit_code"] for c in commands]}))
    if not result["proof_checks_passed"] or unexpected_changes:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
