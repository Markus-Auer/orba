"""Source guards for Inno runtime strings; native lifecycle tests remain required."""
from pathlib import Path
import re

import pytest


SCRIPT = Path(__file__).resolve().parents[2] / "packaging/windows/dnao-installer.iss"


def runtime_constants(script):
    declarative, code = script.split("[Code]", 1)
    # Ignore preprocessor definitions and comments, but include every declarative
    # entry and Pascal string, not just strings passed directly to ExpandConstant.
    declarative = "\n".join(line for line in declarative.splitlines()
                            if not line.lstrip().startswith((";", "#")))
    tokens = re.findall(r"'(?:''|[^'])*'|\{[^}]*\}|\(\*.*?\*\)|//[^\n]*", code, re.S)
    strings = "\n".join(token for token in tokens if token.startswith("'"))
    return set(re.findall(r"\{(?!#)([^{}]+)\}", declarative + strings))


def test_all_installer_runtime_constants_are_documented():
    # Deliberately narrow reviewed inventory. Compilation does not validate
    # constant names inside Pascal strings. Review additions against:
    # https://jrsoftware.org/ishelp/topic_consts.htm
    assert runtime_constants(SCRIPT.read_text()) == {
        "app", "localappdata", "win", "userprograms", "userdesktop", "code:UninstallIcon",
    }


@pytest.mark.parametrize("expression", [
    "ExpandConstant('{userprofile}')", "ExpandConstant('{localappdat}')",
])
def test_constant_audit_detects_runtime_only_typos(expression):
    script = SCRIPT.read_text() + "\nprocedure Regression; begin " + expression + "; end;"
    assert runtime_constants(script) - runtime_constants(SCRIPT.read_text())


def test_profile_validation_fails_closed_before_path_normalization():
    code = SCRIPT.read_text().split("function DirectoryProblem(", 1)[1].split(
        "procedure StampDirectory;", 1)[0]
    assert "UserProfile := GetEnv('USERPROFILE');" in code
    guard = code.split("UserProfile := GetEnv('USERPROFILE');", 1)[1].split(
        "Directory := NormalPath(Directory);", 1)[0]
    assert "(UserProfile = '')" in guard
    assert "(ProfileDrive = '')" in guard
    assert "UpperCase(AddBackslash(UserProfile))" in guard
    assert "not DirExists(UserProfile)" in guard
    assert "Exit;" in guard
    assert "WithinPath(UserProfile, Directory)" in code
