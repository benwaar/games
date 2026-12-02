from __future__ import annotations

import re
import subprocess
from tutor.models import CompileResult


def compile_gate(target: str = "native") -> CompileResult:
    """Run `make <target>`, return structured result."""
    result = subprocess.run(
        ["make", target],
        capture_output=True,
        text=True,
        timeout=60,
    )
    errors = ""
    warnings = ""
    for line in (result.stdout + result.stderr).splitlines():
        if ": error:" in line or ": fatal error:" in line:
            errors += line + "\n"
        elif ": warning:" in line:
            warnings += line + "\n"

    return CompileResult(
        success=result.returncode == 0,
        errors=errors.strip(),
        warnings=warnings.strip(),
    )


def check_no_floats(code: str) -> list[str]:
    """Check generated C code for float literals — should be all fixed-point."""
    issues = []
    for i, line in enumerate(code.splitlines(), 1):
        stripped = line.strip()
        if stripped.startswith("//") or stripped.startswith("/*"):
            continue
        # Strip inline comments before checking
        code_part = re.sub(r'//.*$', '', stripped)
        code_part = re.sub(r'/\*.*?\*/', '', code_part)
        if re.search(r'\b\d+\.\d+f?\b', code_part):
            issues.append(f"Line {i}: possible float literal: {stripped}")
    return issues


def check_platform_isolation(code: str, path: str) -> list[str]:
    """Check that non-platform files don't include platform headers directly."""
    issues = []
    if "platform_" in path:
        return issues  # platform files can include whatever
    for i, line in enumerate(code.splitlines(), 1):
        if '#include' in line and 'platform_' in line:
            issues.append(f"Line {i}: platform header included directly: {line.strip()}")
    return issues
