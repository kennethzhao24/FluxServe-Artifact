"""g1_check_launch.py: would the server refuse a lane's launch? Each line of the input file is one lane entry's launch
command line as its lane script builds it (m8/gate/submit_g1.sh obtains it by running the lane script on the login node
with stand-ins for python and curl). For each line this runs what `fluxserve launch` runs before it touches the GPU,
the tokenizer or the model: the argument parser, the checkpoint's config (read from its files in the HF cache), the family and
kernel normalisation, and every cross-flag rule (cli/launch_checks.validate). It also repeats one check the runner
makes only on the GPU: with --fp8-attention-kernel auto the kernel table must hold an entry measured at the served
page and block (the head counts are not compared here).
    PYTHONPATH=<checkout>/python:<checkout>/flux-kernel/python python g1_check_launch.py <file> [<name> ...]
Prints one line an entry; exits 1 if any entry is refused."""
import json
import os
import shlex
import sys

os.environ["HF_HUB_OFFLINE"] = "1"
# the jobs' HF cache (m0/env.sh), not the login shell's HF_HOME, which holds other checkpoints
os.environ["HF_HOME"] = os.environ.get("G1_HF_HOME") or os.environ["HF_HOME"]


def snapshot(model_name):
    """The checkpoint's directory in the HF cache (the revision refs/main names): the config is read from the files,
    with no call to the hub, which the login node's transformers makes for some checkpoints even offline."""
    root = os.path.join(os.environ["HF_HOME"], "hub", "models--" + model_name.replace("/", "--"))
    ref = os.path.join(root, "refs", "main")
    if not os.path.exists(ref):
        raise FileNotFoundError(f"{model_name} is not in the HF cache ({root})")
    return os.path.join(root, "snapshots", open(ref).read().strip())


def table_problem(args, family):
    if str(getattr(args, "fp8_attention_kernel", "") or "") != "auto" or family.gemma:
        return None
    path = str(getattr(args, "fp8_attention_table", "") or "")
    if not path:
        return "--fp8-attention-kernel auto without --fp8-attention-table"
    tables = json.load(open(path))
    name = "nemotron" if family.nemotron else "llada"
    page = int(getattr(args, "page_size", 0) or args.block_length)
    entry = tables.get(f"{name}@{page}", tables.get(name))
    if entry is None:
        return f"{path} has no {name!r} entry"
    have = (int(entry["page"]), int(entry.get("block", entry["page"])))
    if have != (page, int(args.block_length)):
        return (f"{path}'s {name!r} entry was measured at pages of {have[0]} and blocks of {have[1]}; the lane serves "
                f"pages of {page} and blocks of {args.block_length} (an entry {name}@{page} is needed, or FI8=1)")
    return None


def main():
    from transformers import AutoConfig

    from fluxserve.cli import launch as L

    lines = [x.strip() for x in open(sys.argv[1]) if x.strip()]
    names = sys.argv[2:] or [str(i) for i in range(len(lines))]
    if len(names) != len(lines):
        sys.exit(f"{len(lines)} launch lines for {len(names)} entries: a lane script ended before its launch")
    bad = 0
    for name, line in zip(names, lines):
        argv = shlex.split(line)
        try:
            args = L.build_parser().parse_args(argv)
            L.normalize_attention_backend_args(args)
            config = AutoConfig.from_pretrained(snapshot(args.model_name), trust_remote_code=args.trust_remote_code)
            family = L.normalize_family(args, config, serve=True)
            L.normalize_fp8_kernel(args, family)
            L.validate(args, family, config)
            problem = table_problem(args, family)
        except SystemExit as exc:                       # argparse: an unknown flag or a bad value
            problem = f"the parser refused it (exit {exc.code})"
        except Exception as exc:  # noqa: BLE001 - every refusal is reported, entry by entry
            problem = f"{type(exc).__name__}: {exc}"
        print(f"{name}: {'REFUSED: ' + problem if problem else 'launch accepted'}")
        bad += bool(problem)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
