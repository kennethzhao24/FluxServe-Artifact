# rr_common.sh (2026-11-05): shared pieces of the reruns on f502990 with baselines that have neither main idea (CONFIG.md 2.1;
# user, 2026-11-05: "load-aware progressive scheduling和preemptive micro-batching是我们的main idea ... baseline和任何参与对比的
# 算法都不能有这两个"; choices: FCFS and DWS block-synchronous with R = B_f, SPF and MLFQ block-synchronous with FS's R, the
# Oracle = FS's mechanisms with the true work (an upper bound, not a baseline); "五个模型全部重跑").
#   FS and the Oracle run each model's newest engine (plans of 2 forwards, R > B_f): JX1's LLaDA2.0 / 2.2 and Diffusion-Gemma
#   (9b5b5eb's lane variables, FI8=auto), JH2's LLaDA2.1 + FI8=auto, J6c's Nemotron (CAPBS 1-64, HEADMASK=1, FI8=auto).
#   The baselines run the same engine with bsify(): no PLANFW / LOOKAHEAD (--decode-plan-forwards 0: a plan runs every row's
#   block to its end), MAXSEQ = B_f (FCFS, DWS) or FS's R (SPF, MLFQ), and Nemotron without HEADMASK (launch.py: its
#   masked head needs plans). BS1 (3685943) started every one of these baseline configurations once.
#   cc(): FCFS on FS's engine, the t = 0 capacity of 1,000 only: C's definition, the loads' check (v2).
# 2026-11-08: the baselines' execution of the new design (user: "baseline的fcfs是T=2 但不带抢占（R = B），其他算法（dws）
#   等，则没有progressive scheduling，只有一次"; "那也只能块抢占，因为我们的main contribution就是intra-block的抢占") is the default:
#   RR_EXEC=plans2. Every policy keeps the plans of 2 forwards; bsify() sets MAXSEQ = R and, where R > B_f (MLFQ, Autellix's
#   PLAS), BBROWS=1 (rows change only at block ends); Nemotron keeps HEADMASK. RR_EXEC=blocksync reproduces the earlier
#   campaign (2026-11-05 to 11-08) and is what its submit scripts need when run again. RR_CODE / RR_COMMIT / RR_SITE name
#   the new commit's checkout and native build (default: f502990's and pyenv/site_q35).
# 2026-11-09: the LLaDA models run blocks of 32 at B_f 256 (user: "我觉得默认设置可以改成32/256了", after the block-length
#   measurement: 1.74x the burst throughput of 64 / 128 on LLaDA2.0 at the same GSM8K): BF and eng_short carry
#   LBLOCK=32 FWD=256. SD and SN still name the block-64 data dirs, profiles, DWS and Oracle tables: an FS, DWS or
#   Oracle entry needs the block-32 ones (traced after the measurement) before it runs.
# 2026-11-09: Nemotron-8B's B_f is 32 (user: "Nemotron-8B 的 B_f 定为 32吧"): on chat its capacity is 1.395 req/s at
#   B_f 32 and 1.478 at 64 (C1), within the rule's 90% of the peak, and B_f 128 does not fit the GPU's memory.
RR_EXEC=${RR_EXEC:-plans2}
case $RR_EXEC in plans2|blocksync) ;; *) echo "RR_EXEC=$RR_EXEC: plans2 or blocksync"; exit 1 ;; esac
# 2026-11-10: RR_BASE, how the baselines run under RR_EXEC=plans2 (user: "baseline我希望设置得弱一点", "可以按照方案1来",
#   "基线不要T=2，都是T=1吧", "dws也可以用T=1、prefill 优先来做"):
#   fdfo    SGLang's execution model on our kernels and numerics: one forward a plan (PLANFW=1: a scheduler round per
#           forward, SGLang's FDFO) and prefill-first batches (no DWP: a plan with a prefill holds no decode of a started
#           request, the native scheduler's default and SGLang's _process_dllm_batches). The main tables' baselines.
#   plans2  our runtime, as on 2026-11-08: plans of 2 forwards with decode with prefill. The default here, so that the
#           earlier submit scripts and p1d build what they built; the ladder's rung "baselines with our runtime".
#   FS, the Oracle, the capacity references and the light runs keep plans of 2 with decode with prefill under both.
RR_BASE=${RR_BASE:-plans2}
case $RR_BASE in plans2|fdfo) ;; *) echo "RR_BASE=$RR_BASE: plans2 or fdfo"; exit 1 ;; esac
FS=${FLUX_EXP_ROOT:?FLUX_EXP_ROOT}; CODE=${RR_CODE:-$FS/code/f502990/FluxServe}; P=$FS/m5/profiles; O=$FS/m5/oracle
TUNED=$FS/m5/l20final/run_3614242/moe_gemma; NC="SITE_ALT=${RR_SITE:-$FS/pyenv/site_q35}"
declare -A BF=([20]=256 [21]=256 [22]=256 [g]=32 [n]=32) R=([20]=1024 [21]=1024 [22]=1024 [g]=128 [n]=1024)

rr_check_code() {
  [ "$(git -C $CODE rev-parse --short HEAD)" = "${RR_COMMIT:-f502990}" ] || { echo "$CODE is not ${RR_COMMIT:-f502990}"; exit 1; }
  [ -z "$(git -C $CODE status --porcelain --untracked-files=no)" ] || { echo "$CODE has local changes"; exit 1; }
}
eng_short() {   # <m>: FS's engine, without the prompts and schedules (w3_eng adds a cell's)
  local m=$1
  case $m in
    20) echo "FI8=auto NOPOLICYLOG=1 MODEL=llada20 LBLOCK=32 MAXSEQ=1024 FWD=256 SCHEDTOK=8192 DWP=1 PLANFW=2 LOOKAHEAD=2 FUSED=1 HEADMASK=1 MOETUNED=1 MOEFP4=w4a4 KVFP8=1 MAXTOK=2048 MAXLEN=32768 $NC SCEN_TIMEOUT=1800 CAP_TIMEOUT=900 SRC_ALT=$CODE" ;;
    21|22) echo "FI8=auto NOPOLICYLOG=1 MODEL=llada$m LBLOCK=32 MAXSEQ=1024 FWD=256 SCHEDTOK=8192 DWP=1 PLANFW=2 LOOKAHEAD=2 MOETUNED=1 MOEFP4=w4a4 KVFP8=1 FUSEDVOCAB=1 MAXTOK=2048 MAXLEN=32768 $NC SCEN_TIMEOUT=1800 CAP_TIMEOUT=900 SRC_ALT=$CODE" ;;
    g) echo "FI8=auto GFULL8=1 NOPOLICYLOG=1 MODEL=gemma SEEDREQ=1 SCHED=paged MAXSEQ=128 FWD=32 SCHEDTOK=8192 DWP=1 GFUSED=1 MOETUNED=1 MOEDIR=$TUNED PLANFW=2 LOOKAHEAD=2 GPAGED=1 PREEMPT=1 MAXTOK=2048 MAXLEN=32768 $NC MOEFP4=w4a4 KVFP8=1 NUMPAGES=1088 MOEBACKEND=cutlass FUSEDOPS=all SCTOPK=64 SCEN_TIMEOUT=2700 CAP_TIMEOUT=1800 SRC_ALT=$CODE" ;;
    n) echo "NOPOLICYLOG=1 MODEL=nemotron MAXSEQ=1024 FWD=32 DWP=1 KVFP8=1 MAXTOK=4096 $NC CAPBS=$(seq -s, 1 32) PLANFW=2 LOOKAHEAD=2 FUSEDOPS=qkv,norms HEADMASK=1 FI8=auto SCEN_TIMEOUT=5400 CAP_TIMEOUT=2700 SRC_ALT=$CODE" ;;
  esac
}
bsify() {   # <engine string> <R>: the baselines' engine at resident limit R
  # RR_EXEC=plans2: FS's plans of 2 kept, MAXSEQ = R, BBROWS=1 where R > B_f (rows change at block ends only), HEADMASK
  # kept; RR_EXEC=blocksync (the earlier campaign): block-synchronous (no plans), MAXSEQ = R, Nemotron without HEADMASK
  local e
  if [ "$RR_EXEC" = plans2 ]; then
    e=$(echo " $1 " | sed -E -e 's/ BBROWS=[^ ]*/ /g' -e "s/ MAXSEQ=[0-9]+/ MAXSEQ=$2/")
    local fwd; fwd=$(grep -oE ' FWD=[0-9]+' <<< "$e" | head -1 | cut -d= -f2)
    [ -n "$fwd" ] && [ "$2" -gt "$fwd" ] && e="$e BBROWS=1"
    # RR_BASE=fdfo: one forward a plan, and prefill-first (no decode with prefill)
    [ "$RR_BASE" = fdfo ] && e=$(echo " $e " | sed -E -e 's/ PLANFW=[0-9]+/ PLANFW=1/' -e 's/ DWP=[^ ]*/ /g')
    echo $e; return
  fi
  e=$(echo " $1 " | sed -E -e 's/ PLANFW=[^ ]*/ /g' -e 's/ LOOKAHEAD=[^ ]*/ /g' -e "s/ MAXSEQ=[0-9]+/ MAXSEQ=$2/")
  grep -q " MODEL=nemotron " <<< "$e" && e=$(echo "$e" | sed -E 's/ HEADMASK=[^ ]*/ /g')
  echo $e
}
formula() { echo "BOOSTMS_FILE=$1/delta.txt PREFILLCOST_FILE=$1/prefill_cost.txt CTXCOST_FILE=$1/ctxcost.txt ROWCONT=0.9,5"; }
rp_short() { [ "$1" = g ] && echo RETRACTPRIO=1; }    # Diffusion-Gemma's recompute preemption takes FS's retraction rule (J3c)
cc() {   # <engine string> <tag>: FCFS on FS's engine, the t = 0 capacity of 1,000 only (no schedule)
  echo "$1 CAP_N=1000 TAGSUF=$2;"
}
rr_check_lanes() {   # <lanes> [frozen]: the baselines' execution of RR_EXEC (header).
  # RR_EXEC=plans2: every entry with plans of 2; FCFS, DWS, SPF and Continuum (SESSION=fcfs) at R = B_f without BBROWS;
  # MLFQ and Autellix's PLAS (SESSION=plas) at R > B_f with BBROWS=1; FS may carry BBROWS (the ablation); Nemotron with
  # HEADMASK everywhere; DWS without block refresh; the host tier (KVHOST, KVHOSTKEEP) the same on every entry of a model.
  # RR_EXEC=blocksync (the earlier campaign): every baseline entry block-synchronous at its R; FS / Oracle / capacity
  # entries with plans; with "frozen" (jobs submitted from 2026-11-06 on) also DWS without block refresh.
  if [ "$RR_EXEC" = plans2 ]; then rr_check_lanes_plans2 "$1" "$RR_BASE"; return; fi
  python3 - "$1" "${2:-}" <<'PY'
import sys
bad = []
frozen = sys.argv[2] == "frozen"
for e in [x.strip() for x in sys.argv[1].split(";") if x.strip()]:
    d = dict(kv.split("=", 1) for kv in e.split() if "=" in kv)
    tag, pol = d.get("TAGSUF", "?"), d.get("POLICY", "fcfs")
    ours = pol in ("srpt", "oracle") and "PRIORTABLE" not in d
    capref = "CAP_N" in d and "SCENS" not in d
    if ours or capref:
        if d.get("PLANFW") != "2":
            bad.append(f"{tag}: FS / Oracle / capacity reference without plans of 2")
    else:
        if "PLANFW" in d or "LOOKAHEAD" in d:
            bad.append(f"{tag}: a baseline with plans of forwards")
        if d.get("MODEL") == "nemotron" and "HEADMASK" in d:
            bad.append(f"{tag}: Nemotron baseline with HEADMASK")
        if pol in ("fcfs", "srpt") and d.get("MAXSEQ") != d.get("FWD"):
            bad.append(f"{tag}: FCFS / DWS with R {d.get('MAXSEQ')} != B_f {d.get('FWD')}")
        if pol == "srpt" and "PRIORTABLE" not in d:
            bad.append(f"{tag}: DWS without its table")
        if frozen and pol == "srpt" and (d.get("BLEND"), d.get("BLENDW")) != ("1", "0"):
            bad.append(f"{tag}: DWS refreshes at block boundaries (needs BLEND=1 BLENDW=0)")
    if "BLENDW" in d and not (pol == "srpt" and "PRIORTABLE" in d):
        bad.append(f"{tag}: BLENDW outside DWS")
print("\n".join(bad) if bad else "lanes checked: baselines block-synchronous at their R, FS / Oracle with plans"
      + ("; DWS without block refresh" if frozen else ""))
sys.exit(1 if bad else 0)
PY
}
rr_check_lanes_plans2() {   # <lanes> <RR_BASE>: rr_check_lanes under RR_EXEC=plans2
  python3 - "$1" "${2:-plans2}" <<'PY'
import sys
bad, host = [], {}
base = sys.argv[2]
for e in [x.strip() for x in sys.argv[1].split(";") if x.strip()]:
    d = dict(kv.split("=", 1) for kv in e.split() if "=" in kv)
    tag, pol, ses = d.get("TAGSUF", "?"), d.get("POLICY", "fcfs"), d.get("SESSION")
    dws = pol == "srpt" and "PRIORTABLE" in d
    ours = pol in ("srpt", "oracle") and not dws
    capref = "CAP_N" in d and "SCENS" not in d
    baseline = not (ours or capref)
    if baseline and base == "fdfo":             # SGLang's execution: a round per forward, prefill-first
        if d.get("PLANFW") != "1":
            bad.append(f"{tag}: a baseline that is not one forward a plan (RR_BASE=fdfo)")
        if "DWP" in d:
            bad.append(f"{tag}: a baseline with decode with prefill (RR_BASE=fdfo)")
    else:
        if d.get("PLANFW") != "2" or d.get("LOOKAHEAD", "2") != "2":
            bad.append(f"{tag}: not plans of 2 forwards")
        if d.get("DWP") != "1":
            bad.append(f"{tag}: plans of 2 without decode with prefill")
    if d.get("MODEL") == "nemotron" and "HEADMASK" not in d:
        bad.append(f"{tag}: Nemotron without HEADMASK")
    host.setdefault(d.get("MODEL", "?"), set()).add((d.get("KVHOST"), d.get("KVHOSTKEEP")))
    if ours or capref:
        continue
    r, bf = d.get("MAXSEQ"), d.get("FWD")
    if pol == "mlfq" or ses == "plas":
        if r is None or bf is None or int(r) <= int(bf):
            bad.append(f"{tag}: MLFQ / PLAS needs R > B_f (R {r}, B_f {bf})")
        if d.get("BBROWS") != "1":
            bad.append(f"{tag}: MLFQ / PLAS without BBROWS=1 (rows would change mid-block)")
    else:
        if r != bf:
            bad.append(f"{tag}: FCFS / DWS / SPF / Continuum with R {r} != B_f {bf}")
        if "BBROWS" in d:
            bad.append(f"{tag}: BBROWS on an R = B_f baseline")
    if dws and (d.get("BLEND"), d.get("BLENDW")) != ("1", "0"):
        bad.append(f"{tag}: DWS refreshes at block boundaries (needs BLEND=1 BLENDW=0)")
    if "BLENDW" in d and not dws:
        bad.append(f"{tag}: BLENDW outside DWS")
for model, tiers in host.items():
    if len(tiers) > 1:
        bad.append(f"{model}: the host tier differs between entries {sorted(tiers, key=str)}")
how = ("every policy with plans of 2 and decode with prefill" if base == "plans2" else
       "the baselines one forward a plan and prefill-first, FS / Oracle / references with plans of 2 and decode with prefill")
print("\n".join(bad) if bad else f"lanes checked (plans2, baselines {base}): {how}; FCFS / DWS / SPF / Continuum at "
      "R = B_f; MLFQ / PLAS at R > B_f with rows kept to block ends; Nemotron with HEADMASK; one host tier per model")
sys.exit(1 if bad else 0)
PY
}
rr_dws_freeze() {   # DWS without the refresh at block boundaries (user, 2026-11-06, choosing "往后都改，加一次对照"): every DWS
  # entry (srpt with PRIORTABLE) of LANE0 / LANE1 gets BLEND=1 BLENDW=0, i.e. --policy-blend --policy-blend-weights 0 through
  # m8/fused/inside_vl16.sh: its table's total less the forwards spent. srpt alone replaces the table's estimate from the
  # first finished block on by the remaining work retrieved from the block statistics, part of FS's progressive estimate.
  local l v
  for l in LANE0 LANE1; do
    v=$(python3 - "${!l}" <<'PY'
import sys
out = []
for e in sys.argv[1].split(";"):
    d = dict(kv.split("=", 1) for kv in e.split() if "=" in kv)
    if d.get("POLICY") == "srpt" and "PRIORTABLE" in d and "BLENDW" not in d:
        e = e.rstrip() + " BLEND=1 BLENDW=0"
    out.append(e)
print(";".join(out))
PY
) || { echo "rr_dws_freeze failed on $l"; exit 1; }
    printf -v "$l" '%s' "$v"
  done
}

# ---- 2026-11-09: the cells of the 2026-11-08 design (chat, reasoning, mixed; experiment.md 2-4), at RR_EXEC=plans2 ----
# A cell is a workload and a model. Its inputs are m8/w4/in/<workload>_<name> (capacity.txt, delta.txt, prefill_cost.txt,
# ctxcost.txt, arr_heavy/ with W2 and Poisson 1.5 C, arr_light/ with Poisson 0.2 C; m8/c1/c1_inputs.sh and
# m8/c2/c2_inputs.sh from the capacity runs C1 and C2), the model's profiles m5/profiles/profile_<profile name>[_mask].npz
# and DWS's table m8/dws/<profile name>_w3. The LLaDA names say blocks of 32, LLaDA2.1's also its speed mode (threshold
# 0.5, editing threshold 0.0), which its entries carry as L21TH / L21ETH so that a lane string states the mode.
declare -A WN=([20]=llada20_b32 [21]=llada21_b32s [22]=llada22_b32 [g]=gemma_w3 [n]=nemotron8)        # data dir names
declare -A WPN=([20]=llada20_b32 [21]=llada21_b32s [22]=llada22_b32 [g]=gemma_c2k_fi8 [n]=nemotron8)   # profile names
declare -A WTAG=([20]=20 [21]=21 [22]=22 [g]=g [n]=n8) WPRE=([chat]=ch [reasoning]=re [mixed]=mx)
W3S="bgpt_w2_L0.5cW,pois_L1x1.5cW"; W3L="pois_L0.2cW"
w3_dir() { echo $FS/m8/w4/in/${1}_${WN[$2]}; }                          # <workload> <m>
w3_eng() {   # <workload> <m> [arr dir under the cell's, default arr_heavy]: FS's engine on the cell's prompts and schedules
  local e; e=$(eng_short $2)
  [ "$2" = 21 ] && e="$e L21TH=0.5 L21ETH=0.0"
  echo "$e EVAL_DATA=$FS/data/$1/${1}_eval.jsonl ARRDIR=$(w3_dir $1 $2)/${3:-arr_heavy}"
}
# From 2026-11-10 DWS's table is the paper's predictor's (MiniLM-L12 and the block-by-step surface, m8/dws2/dws_surface.py;
# user: "换成L12重训并且目标换成块*步的概率表吧"). The pilot P1 = 3702487 ran the earlier table (MiniLM-L6 regressing the
# total forwards, <name>_w3/prior_table_finetuned_MiniLM.json); those five tables were deleted on 2026-11-10 (user: "旧表删了吧，避免
# 污染数据集"), so P1's DWS runs cannot be repeated and are replaced by p1d's.
w3_dws_table() {   # <profile name>: DWS's table on the chat and reasoning pools, checked (8,000 evaluation prompts)
  local t=${W3_DWS_DIR:-$FS/m8/dws}/${1}_w3s/prior_table_dws_surface.json   # W3_DWS_DIR: stand-ins, for a dry check only
  [ -s $t ] || { echo "missing $t" >&2; exit 1; }
  python3 -c "import json,sys; t=json.load(open('$t')); e,c=len(t['eval']),len(t['calib']); sys.exit(0 if e==8000 and c>=600 else f'$t: {e} eval, {c} calib')" || exit 1
  echo $t
}
w3_fs() {   # <workload> <m>: FS's policy variables (the whole formula, without the guard)
  echo "POLICY=srpt PROFILE_NPZ=$P/profile_${WPN[$2]}.npz MASK_PROFILE=$P/profile_${WPN[$2]}_mask.npz BLEND=1 $(formula $(w3_dir $1 $2)) $(rp_short $2)"
}
w3_cc() { echo "$(w3_eng $1 $2) CAP_N=1000 TAGSUF=_${WPRE[$1]}${WTAG[$2]}CCo0${3:-};"; }   # <workload> <m> [part]: the capacity reference
w3_light() {   # <workload> <m>: the SLO reference's run, Poisson 0.2 C under FCFS on FS's engine
  echo "$(w3_eng $1 $2 arr_light) SCENS=$W3L SEEDS=0 NOCAP=1 TAGSUF=_${WPRE[$1]}${WTAG[$2]}LTo0;"
}
# <m>: the true forwards a block of the chat and reasoning pools' prompts (OT1, m8/main/oracle_from_log.py). W3_ORACLE_DIR
# names another directory for a dry check with stand-in tables; m8/main/submit_main.sh refuses it outside DRY=1.
w3_oracle_table() { echo ${W3_ORACLE_DIR:-$O}/oracle_${WN[$1]}.json; }
w3_or() {   # <workload> <m>: the Oracle's entry: FS's engine and formula with the true remaining forwards (FS's upper bound)
  echo "$(w3_eng $1 $2) SCENS=$W3S SEEDS=0 POLICY=oracle ORACLE=$(w3_oracle_table $2) PROFILE_NPZ=$P/profile_${WPN[$2]}.npz $(formula $(w3_dir $1 $2)) $(rp_short $2) NOCAP=1 TAGSUF=_${WPRE[$1]}${WTAG[$2]}ORo0;"
}
w3_cell() {   # <workload> <m>: FCFS, DWS, MLFQ and FS of one cell, order 0, each server W2 then Poisson 1.5 C
  local w=$1 m=$2 t=_${WPRE[$1]}${WTAG[$2]} E; E=$(w3_eng $1 $2)
  local EB ER; EB=$(bsify "$E" ${BF[$m]}); ER=$(bsify "$E" ${R[$m]})
  echo "$EB SCENS=$W3S SEEDS=0 NOCAP=1 TAGSUF=${t}FCo0;$EB SCENS=$W3S SEEDS=0 POLICY=srpt PROFILE_NPZ=$P/profile_${WPN[$m]}.npz PRIORTABLE=$(w3_dws_table ${WPN[$m]}) AGING=0.1/30 BLEND=1 BLENDW=0 NOCAP=1 TAGSUF=${t}DWo0;$ER SCENS=$W3S SEEDS=0 POLICY=mlfq NOCAP=1 TAGSUF=${t}MLo0;$E SCENS=$W3S SEEDS=0 $(w3_fs $w $m) NOCAP=1 TAGSUF=${t}FSo0;"
}
# ---- 2026-11-09: the load sweep (user: "主实验可以跑负载扫描了") ----
# A cell's schedules are m8/w4/in/<cell>/arr_sweep (m8/main/sweep_arrivals.py, m8/main/w1_arrivals.py): Poisson at nine
# loads of C, the same requests in the same order with one draw of gaps scaled, and the two real traces, BurstGPT W2 at
# a mean of 0.5 C and BurstGPT W1 at a mean of 1.5 C (user, 2026-11-09: "burstgpt的W1和W2作为真实trace画柱状图"). One server
# per arm runs its schedules in sequence (the lane script's SCENS is a list): W2, W1, then the loads upward.
W3W2=bgpt_w2_L0.5cW; W3W1=bgpt_w1_L1.5cW; W3TR="$W3W2,$W3W1"
# The sweep's loads from 2026-11-10: 0.9 to 2.0 x C, seven of them. 0.5 C and 0.75 C are left out (user: "去掉0.5的",
# then "0.75也一起去掉吧"): in the pilot P1 = 3702487 the arms tie below 1.0 C, and those two are the longest
# schedules. P1 itself ran both.
W3SW="pois_L0.9cW,pois_L1.0cW,pois_L1.1cW,pois_L1.25cW,pois_L1.5cW,pois_L1.75cW,pois_L2.0cW"
w3_sweep() {   # <workload> <m> <all|sw|tr>: the capacity reference, then FCFS, DWS, MLFQ, FS and the Oracle of one cell
  # on the two traces and the nine loads (all), the loads only (sw) or the traces only (tr: its tags end in "w", for a
  # cell whose traces run on another GPU or job than its loads). The entries are w3_cc's, w3_cell's and w3_or's with
  # these schedules.
  local S p=""
  case $3 in all) S="$W3TR,$W3SW" ;; sw) S=$W3SW ;; tr) S=$W3TR; p=w ;; *) echo "w3_sweep: all, sw or tr" >&2; exit 1 ;; esac
  echo "$(w3_cc $1 $2)$(w3_cell $1 $2)$(w3_or $1 $2)" | sed -E "s# SCENS=$W3S # SCENS=$S #g; s#(ARRDIR=[^ ;]*)/arr_heavy#\\1/arr_sweep#g; s#(TAGSUF=_[a-z]+[0-9a-z]+[A-Z]{2}o0)#\\1$p#g"
}
