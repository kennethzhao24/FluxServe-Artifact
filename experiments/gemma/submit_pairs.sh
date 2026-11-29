#!/usr/bin/env bash
# Two paired tests on B200s (user, 2026-11-22: "把Gemma 迁移的配对测试和动态 T做了看看呢"). Run from the root of a frozen
# copy of the tree. The reading rules below were written before the jobs ran (develop_doc/dev_note.md §67).
#
# 1. Cross-GPU moves, paired (the "pair" jobs). FS as in the final comparison (dev_note §62.9-§62.10: R 256, prefill
#    batches of 16 or 1,000 ms, the B200 854 profiles, graphs at every row count, plans of 2) on DP 2 and DP 4, chat,
#    reasoning and mixed, one job a cell. The servers and the front start once. Each schedule runs nine times: a
#    warm-up, then the moves on and off in the order on off off on off on on off, so each order comes twice and a drift
#    over the job cancels. The schedules are Poisson 1.5 C, BurstGPT W1 and Poisson 1.1 C, which had the most moves in
#    §62.10's runs. Separate jobs could not separate the moves' effect, because nodes differ by more than the moves
#    change (§62.5: 24% at 0.9 C with no move at all).
#    Reading: experiments/gemma/pair_read.py <dir> --full-block 1.188. For each cell and schedule:
#      - the mean latency with the moves over the mean without (4 runs each), the P90 ratio and the SLO attainment's
#        difference;
#      - each group's run-to-run spread, and the four on/off pairs in the order they ran.
#    The moves help (or hurt) a schedule when the ratio is below (or above) 1 by more than twice the larger group's
#    relative SD and all four pairs agree. Otherwise there is no measurable effect.
#
# 2. The plan length on free rows (the "dt" jobs). --decode-plan-forwards-idle 4 runs four forwards while a plan
#    leaves forward rows free and two once every row is taken. It is compared with static T 2 (FS's configuration)
#    and T 4, paired on one B200 in the order t2 dyn t4 t4 dyn t2 (experiments/gemma/diag_seq.sbatch, TIMING=1,
#    NOPLOG=1): Diffusion-Gemma on two nodes and Nemotron-14B on one, chat, one at a time and Poisson 0.9, 1.1 and
#    1.5 C, plus BurstGPT W1 on Diffusion-Gemma.
#    Reading: experiments/gemma/perf_read.py <outputs>/diag_seq_<job> --full-block 1.188 for Diffusion-Gemma, or
#    --full-block 0.859 --block-tokens 32 for Nemotron.
#    The dynamic T is better than T 2 when both hold:
#      - its mean is lower at 0.9 C by more than the two T 2 runs differ;
#      - its mean at 1.5 C is no higher than T 2's by more than that spread (§66.3: 1-6% on Diffusion-Gemma,
#        0.2-1.1% on Nemotron).
#    Either result is an FS-only engine setting. Adopting it means rerunning FS and the Oracle, which is the user's
#    call.
#    DT=14 runs the user's rule instead (2026-11-22: "我觉得动态T应该是1，2，4来选，满就是1，不满就是4"): one forward a
#    plan while every row is taken, four while rows are free (PLANFW=1 PLANIDLE=4), in the same order and the same
#    scenarios, as jobs dt14-*. It is read by the same rule against T 2, and against DT=24's dynamic length through
#    each job's own T 2 and T 4.
#
#    DT=124 runs the user's three-step rule (2026-11-22: "我觉得是动态的选1，2，4，是最好的"): four forwards a plan while
#    rows are free, two while every row is taken and fewer than B_f requests wait outside the plan, one from B_f on
#    (PLANFW=2 PLANIDLE=4 PLANBUSY=1, d124). It runs beside the user's two-step rule (one forward with every row taken,
#    four with free rows: PLANFW=1 PLANIDLE=4, d14) in the order t2 d124 d14 t4 t4 d14 d124 t2, jobs dt124-*. On
#    Nemotron one at a time is left out (every dynamic rule runs T 4 there; §66.3 has it). Both are read against T 2 by
#    the rule above, against each other in the same job, and against DT=24's dynamic length through each job's own
#    T 2 and T 4.
#
#    DT=48 (2026-11-23; user: "跑一下T=4和T=8呢？动态4，8和固定8"): static T 4, static T 8, and 4 with every row
#    taken and 8 with free rows (PLANFW=4 PLANIDLE=8, d48), in the order t4 d48 t8 t8 d48 t4, jobs dt48-*.
#    The anchor is T 4, the best length of DT=24 and DT=124; their jobs relate it to T 2.
#    Every run reserves 4 KV blocks ahead (LOOKAHEAD=4, T 4's default). A row passes at most one canvas boundary in
#    8 forwards, and a larger reserve would bring KV pressure into the comparison.
#    Reading: as above, against T 4. T 8, or d48, is better than T 4 when both hold:
#      - its mean is lower at 0.9 C, and on Diffusion-Gemma in BurstGPT W1, by more than the two T 4 runs differ;
#      - at 1.5 C it is no higher than that spread.
#    The P90 and the SLO attainment are read beside: a longer plan delays arrivals to its boundary.
#
#    DT=q48 (2026-11-23; user: "可以，改吧", after DT=48's reading): 4 forwards a plan, and 8 while more requests are
#    live than R = 256, so that some wait for a resident place (PLANFW=4 PLANQUEUED=8, q48; --decode-plan-forwards-
#    queued). It runs beside static T 4 and T 8 in the order t4 q48 t8 t8 q48 t4, as jobs dtq48-gemma-a and -b
#    (Diffusion-Gemma only; NEMO=1 adds dtq48-nemo), with LOOKAHEAD=4 as in DT=48.
#    DT=48 found T 8 2-4% below T 4 in BurstGPT W1. There, more than 256 requests were live 67-69% of the time, and
#    each plan boundary admitted the few requests whose places had freed, in an eager prefill. At Poisson 1.5 C, T 8
#    was 4-7% above T 4, and that state held 0-1% of the time (dev_note §67.5).
#    Reading: as above, against T 4. q48 is better than T 4 when both hold:
#      - its mean in W1 is lower by more than the two T 4 runs differ;
#      - at Poisson 0.9, 1.1 and 1.5 C it is no higher than that spread. It should run T 4 there: perf_read's
#        "forwards a plan" counts show how many plans ran 8.
#    The P90 and the SLO attainment are read beside, and W1 against T 8 too.
#
#   DRY=1 prints the sbatch lines. ONLY="<names>" submits those names only (g2-chat-pair ... g4-mixed-pair,
#   dt-gemma-a, dt-gemma-b, dt-nemo; with DT=14 dt14-gemma-a, dt14-gemma-b, dt14-nemo). With DT set and no ONLY, the
#   move pairs are left out (on 2026-11-23 a DT=q48 call without ONLY also submitted them; cancelled while pending).
set -euo pipefail
[[ -f experiments/gemma/dp_arm.sbatch ]] || { echo "run from the repository root" >&2; exit 1; }
ROOT="$PWD"
get() { python3 -c 'import json, sys; j = json.load(open(sys.argv[1])); print(eval(sys.argv[2]))' "$1" "$2"; }
EXCLUDE=(--exclude=c0900a-s25)                    # the node whose first server served ~26% fewer (§62.10)
res() {
    case $1 in
        1) echo "--gres=gpu:b200:1 --cpus-per-task=12 --mem=40gb" ;;
        2) echo "--gres=gpu:b200:2 --cpus-per-task=16 --mem=56gb" ;;
        4) echo "--gres=gpu:b200:4 --cpus-per-task=32 --mem=80gb" ;;
    esac
}
submit() {   # <name> <time> <gpus> <script> <env...>
    local name=$1 limit=$2 g=$3 script=$4
    shift 4
    [[ -n "${ONLY:-}" && " $ONLY " != *" $name "* ]] && return 0
    [[ -n "${DT:-}" && -z "${ONLY:-}" && "$name" == *-pair ]] && return 0   # DT=...: the plan length jobs only
    # shellcheck disable=SC2046
    local cmd=(env "$@" sbatch --parsable --job-name="$name" $(res "$g") --time="$limit" "${EXCLUDE[@]}" "$script")
    if [[ "${DRY:-0}" == 1 ]]; then printf '%q ' "${cmd[@]}"; echo; else echo -n "$name: "; "${cmd[@]}"; fi
}

# 1. the moves, paired
GIN=experiments/gemma/inputs_b200
GPROF=(PROFILE="$ROOT/flux-scheduler/profiles/profile_gemma_b200_c854.npz"
       MASKPROFILE="$ROOT/flux-scheduler/profiles/profile_gemma_b200_c854_mask.npz")
GFS=(MODEL=gemma ARM=fs R=256 PBATCH=16 PBATCHMS=1000 "${GPROF[@]}"
     PREFILLCOST="$(get $GIN/inputs.json 'j["prefill_cost"]')" CTXCOST="$(get $GIN/inputs.json 'j["context_cost"]')")
ORDER=(m1w m1a m0a m0b m1b m0c m1c m1d m0d)      # a warm-up, then on off off on off on on off
scens=()
for s in pois_L1.5cW bgpt_w1_L1.5cW pois_L1.1cW; do
    for t in "${ORDER[@]}"; do scens+=("$s@$t"); done
done
PAIR_SCENS=$(IFS=,; echo "${scens[*]}")
for g in 2 4; do
    for w in chat reasoning mixed; do
        limit=01:45:00; [[ "$g" == 2 ]] && limit=02:30:00
        submit "g$g-$w-pair" "$limit" "$g" experiments/gemma/dp_arm.sbatch "${GFS[@]}" WORKLOAD="$w" \
            SCHED="$GIN/dp$g/$w" BOOSTMS="$(get $GIN/inputs.json "j['workloads']['$w']['delta_ms']")" MIGRATE=1 \
            SCENS="$PAIR_SCENS"
    done
done

# 2. the plan length on free rows: T 2 with 4 on free rows (DT=24, default), 1 with 4 (DT=14), or 4 / 2 / 1 by the
#    load (DT=124, beside DT=14's rule)
GLIMIT=02:45:00 NLIMIT=04:00:00 NSCENS=seq_50,pois_L0.9cW,pois_L1.1cW,pois_L1.5cW
case "${DT:-24}" in
    24) DYN="PLANFW=2 PLANIDLE=4" D=dyn DTN=dt ;;
    14) DYN="PLANFW=1 PLANIDLE=4" D=d14 DTN=dt14 ;;
    124) DTN=dt124 GLIMIT=03:15:00 NLIMIT=04:45:00 NSCENS=pois_L0.9cW,pois_L1.1cW,pois_L1.5cW ;;
    48) DTN=dt48 GLIMIT=02:45:00 NLIMIT=03:45:00 NSCENS=pois_L0.9cW,pois_L1.1cW,pois_L1.5cW ;;
    q48) DTN=dtq48 GLIMIT=02:45:00 NLIMIT=03:45:00 NSCENS=pois_L0.9cW,pois_L1.1cW,pois_L1.5cW ;;
    p48) DTN=dtp48 GLIMIT=03:30:00 NLIMIT=04:45:00 NSCENS=pois_L0.9cW,pois_L1.1cW,pois_L1.5cW ;;
    f48) DTN=dtf48 GLIMIT=03:30:00 NLIMIT=04:45:00 NSCENS=pois_L0.9cW,pois_L1.1cW,pois_L1.5cW ;;
    *) echo "DT must be 24, 14, 124, 48, q48, p48 or f48" >&2; exit 1 ;;
esac
if [[ "${DT:-24}" == 48 ]]; then
    L=LOOKAHEAD=4
    RUNS="t4a|PLANFW=4 $L;d48a|PLANFW=4 PLANIDLE=8 $L;t8a|PLANFW=8 $L;t8b|PLANFW=8 $L;d48b|PLANFW=4 PLANIDLE=8 $L;t4b|PLANFW=4 $L"
elif [[ "${DT:-24}" == q48 ]]; then
    L=LOOKAHEAD=4 Q="PLANFW=4 PLANQUEUED=8 LOOKAHEAD=4"
    RUNS="t4a|PLANFW=4 $L;q48a|$Q;t8a|PLANFW=8 $L;t8b|PLANFW=8 $L;q48b|$Q;t4b|PLANFW=4 $L"
elif [[ "${DT:-24}" == f48 ]]; then
    # 8 forwards in plans that admit fewer than 8 requests (f48: PLANPREFILL with PLANPREFILLMAX), against T 4, 8 while
    # requests wait for a place (q48) and 8 in every plan that admits (p48)
    L=LOOKAHEAD=4 F="PLANFW=4 PLANPREFILL=8 PLANPREFILLMAX=8 LOOKAHEAD=4" P="PLANFW=4 PLANPREFILL=8 LOOKAHEAD=4" Q="PLANFW=4 PLANQUEUED=8 LOOKAHEAD=4"
    RUNS="t4a|PLANFW=4 $L;f48a|$F;q48a|$Q;p48a|$P;p48b|$P;q48b|$Q;f48b|$F;t4b|PLANFW=4 $L"
elif [[ "${DT:-24}" == p48 ]]; then
    # 8 forwards in plans that admit requests (PLANPREFILL), against T 4, 8 while requests wait for a place, and T 8
    L=LOOKAHEAD=4 P="PLANFW=4 PLANPREFILL=8 LOOKAHEAD=4" Q="PLANFW=4 PLANQUEUED=8 LOOKAHEAD=4"
    RUNS="t4a|PLANFW=4 $L;p48a|$P;q48a|$Q;t8a|PLANFW=8 $L;t8b|PLANFW=8 $L;q48b|$Q;p48b|$P;t4b|PLANFW=4 $L"
elif [[ "${DT:-24}" == 124 ]]; then
    D3="PLANFW=2 PLANIDLE=4 PLANBUSY=1" D2="PLANFW=1 PLANIDLE=4"
    RUNS="t2a|PLANFW=2;d124a|$D3;d14a|$D2;t4a|PLANFW=4;t4b|PLANFW=4;d14b|$D2;d124b|$D3;t2b|PLANFW=2"
else
    RUNS="t2a|PLANFW=2;${D}a|$DYN;t4a|PLANFW=4;t4b|PLANFW=4;${D}b|$DYN;t2b|PLANFW=2"
fi
for rep in a b; do
    submit "$DTN-gemma-$rep" "$GLIMIT" 1 experiments/gemma/diag_seq.sbatch "${GFS[@]}" WORKLOAD=chat SCHED="$GIN/dp1/chat" \
        BOOSTMS="$(get $GIN/inputs.json "j['workloads']['chat']['delta_ms']")" TIMING=1 NOPLOG=1 RUNS="$RUNS" \
        SCENS=seq_50,pois_L0.9cW,pois_L1.1cW,pois_L1.5cW,bgpt_w1_L1.5cW
done
NIN=experiments/gemma/inputs_b200_nemotron
[[ "${DT:-24}" == q48 && "${NEMO:-0}" != 1 ]] && exit 0                 # DT=q48: Diffusion-Gemma only, unless NEMO=1
submit "$DTN-nemo" "$NLIMIT" 1 experiments/gemma/diag_seq.sbatch MODEL=nemotron ARM=fs PBATCH=16 PBATCHMS=1000 \
    WORKLOAD=chat SCHED="$NIN/dp1/chat" BOOSTMS="$(get $NIN/inputs.json "j['workloads']['chat']['delta_ms']")" \
    PREFILLCOST="$(get $NIN/inputs.json 'j["prefill_cost"]')" CTXCOST="$(get $NIN/inputs.json 'j["context_cost"]')" \
    TIMING=1 NOPLOG=1 RUNS="$RUNS" SCENS="$NSCENS"
