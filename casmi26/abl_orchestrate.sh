#!/usr/bin/env bash
# Ablation orchestrator: wait for each kernel commit, submit in fixed order (1 -> 2 -> 3), push abl 3 once a GPU frees.
# Token comes from the environment (KAGGLE_API_TOKEN); nothing secret is stored here.
set -u
C=enveda-CASMI26-molecule-id-mass-spectra
KK=/home/user/kaggle_kernels
st() { timeout 90 kaggle kernels status "dhruvjyoti/$1" 2>&1 | grep -o 'KernelWorkerStatus\.[A-Z_]*' | head -1; }
log() { echo "$(date -u +%H:%M:%S) $*"; }
wait_done() {  # $1 slug -> 0 if COMPLETE, 1 if ERROR/CANCEL
  while true; do s=$(st "$1"); case "$s" in *COMPLETE) return 0;; *ERROR|*CANCEL*) log "$1 $s"; return 1;; esac; sleep 240; done
}
submit() {  # $1 slug $2 message
  log "submitting $1"; timeout 300 kaggle competitions submit $C -k "dhruvjyoti/$1" -v 1 -f submission.csv -m "$2" 2>&1 | tail -2
  timeout 90 kaggle competitions submissions $C 2>&1 | sed -n 3,4p
}
pushed3=0
try_push3() {
  [ $pushed3 = 1 ] && return
  r=$(timeout 180 kaggle kernels push -p $KK/abl_gli_noan2 2>&1 | tail -1); log "push abl3: $r"
  case "$r" in *successfully*) pushed3=1;; esac
}
A1=casmi26-abl-as355-nofusion; A2=casmi26-abl-v66-fusion; A3=casmi26-abl-gli-noan2
# abl 1
if wait_done $A1; then log "$A1 COMPLETE"; try_push3
  submit $A1 "ABL1: AS355 minus ICE/GL fusion (V66AG + formula_consensus reranker only); inputs pinned = fork 59311873"
fi; try_push3
# abl 2
if wait_done $A2; then log "$A2 COMPLETE"; try_push3
  submit $A2 "ABL2: AS355 minus reranker (V66AG order -> ICE/GL fusion AS355 policy); inputs pinned = fork 59311873"
fi
while [ $pushed3 = 0 ]; do try_push3; [ $pushed3 = 0 ] && sleep 240; done
# abl 3
sleep 120
if wait_done $A3; then log "$A3 COMPLETE"
  submit $A3 "ABL3: Overlay+GLI with AN2 analog rank-2 insert disabled (AN2_ON=False); inputs pinned = fork 59313367"
fi
log done
