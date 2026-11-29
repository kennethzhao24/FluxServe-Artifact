# Copyright (c) 2026 FLUX-OSS

# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:

# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.

# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.


"""
    ``fluxserve launch --config FILE``: launch flags read from a YAML file.

A file is a mapping of ``fluxserve launch`` flags to their values, each flag written as on the command line without
its leading dashes (``max-num-seqs: 1024``; underscores read as dashes). A flag that takes no value is set by ``true``
and left out by ``false`` (``trust-remote-code: false`` gives ``--no-trust-remote-code``); a flag of several values
takes a list. Several files apply in the order given, and a flag given on the command line replaces a file's value:
the files' flags are placed before the command line's, as vLLM's and SGLang's ``--config`` do. A flag without a value
that a file sets cannot be switched off on the command line, so a file holds what every run of it shares.
"""

from __future__ import annotations

import argparse

CONFIG_FLAG = "--config"


def launch_subparser(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """The ``launch`` subcommand's parser inside the ``fluxserve`` parser."""
    for action in parser._actions:
        if isinstance(action, argparse._SubParsersAction) and "launch" in action.choices:
            return action.choices["launch"]
    raise ValueError("the parser has no launch subcommand")


def _value(path: str, key, value) -> str:
    if isinstance(value, bool) or value is None or isinstance(value, (dict, list)):
        raise SystemExit(f"--config {path}: {key!r} takes a value, got {value!r}")
    return str(value)


def config_flags(path: str, launch: argparse.ArgumentParser) -> list[str]:
    """The command-line flags of one config file, checked against ``launch``'s options: an unknown key, a value of the
    wrong kind or a nested file is refused with the file and the key."""
    import yaml

    try:
        with open(path, encoding="utf-8") as f:
            data = yaml.safe_load(f)
    except OSError as exc:
        raise SystemExit(f"--config {path}: {exc.strerror or exc}") from exc
    if data is None:
        return []
    if not isinstance(data, dict):
        raise SystemExit(f"--config {path}: a mapping of launch flags to values, got {type(data).__name__}")
    options = {name: action for action in launch._actions for name in action.option_strings}
    flags: list[str] = []
    for key, value in data.items():
        flag = "--" + str(key).lstrip("-").replace("_", "-")
        action = options.get(flag)
        if action is None or flag == CONFIG_FLAG or isinstance(action, argparse._HelpAction):
            raise SystemExit(f"--config {path}: {key!r} is not a flag of fluxserve launch")
        if isinstance(action, argparse.BooleanOptionalAction):
            if not isinstance(value, bool):
                raise SystemExit(f"--config {path}: {key!r} is true or false, got {value!r}")
            flags.append(flag if value else "--no-" + flag[2:])
        elif action.nargs == 0:                                 # store_true and the like
            if not isinstance(value, bool):
                raise SystemExit(f"--config {path}: {key!r} is true or false, got {value!r}")
            if value:
                flags.append(flag)
        elif isinstance(value, list):
            if action.nargs not in ("+", "*") and not isinstance(action.nargs, int):
                raise SystemExit(f"--config {path}: {key!r} takes one value, got a list")
            flags += [flag, *(_value(path, key, v) for v in value)]
        else:
            flags += [flag, _value(path, key, value)]
    return flags


def expand_config_args(argv: list[str], parser: argparse.ArgumentParser) -> list[str]:
    """``argv`` (without the program name) with the flags of every ``fluxserve launch --config FILE`` placed right after
    the subcommand, so that the command line's own flags come after them and win. The ``--config`` options stay, so the
    parsed arguments record the files. Other subcommands are returned unchanged."""
    if not argv or argv[0] != "launch":
        return list(argv)
    files, i = [], 1
    while i < len(argv):
        arg = argv[i]
        if arg == CONFIG_FLAG:
            if i + 1 >= len(argv):
                raise SystemExit("--config needs a file")
            files.append(argv[i + 1])
            i += 2
        elif arg.startswith(CONFIG_FLAG + "="):
            files.append(arg.split("=", 1)[1])
            i += 1
        else:
            i += 1
    if not files:
        return list(argv)
    launch = launch_subparser(parser)
    return [argv[0], *(flag for path in files for flag in config_flags(path, launch)), *argv[1:]]
