"""--policy-blend-weights on the command line (the static rungs of the 2026-10-22 review)."""
from fluxserve.cli.launch import build_parser


def test_policy_blend_weights_parse():
    base = ["launch", "--model", "m", "--request-policy", "srpt", "--policy-profile", "p.npz", "--policy-blend"]
    args = build_parser().parse_args(base + ["--policy-blend-weights", "0"])
    assert args.policy_blend and args.policy_blend_weights == "0"
    assert [float(w) for w in str(args.policy_blend_weights).split(",")] == [0.0]
    args = build_parser().parse_args(base + ["--policy-blend-weights", "0,0.5,1"])
    assert [float(w) for w in args.policy_blend_weights.split(",")] == [0.0, 0.5, 1.0]
    assert build_parser().parse_args(base).policy_blend_weights is None
