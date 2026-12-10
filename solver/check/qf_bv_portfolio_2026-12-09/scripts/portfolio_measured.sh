#!/bin/bash
# NamingFeltTooHard on several cores: bvblast once, then several copies of cdcl, each with another
# search setting, at the same time; the first to answer wins and the others are stopped.
#
#     portfolio.sh PROBLEM.smt2 WORKDIR
#
# Prints sat, unsat or unknown; exit 10, 20 or 0 (bvblast's own exit code if it fails). Leaves in
# WORKDIR the winner's CNF, map, proof and output, named in WORKDIR/winner.txt as
# "SETTING CNF MAP PROOF OUTPUT", so that the answer can be checked afterwards.
#
# Environment:
#   NTFH_BIN          folder holding bvblast and cdcl (default: this script's folder)
#   NTFH_SETTINGS     the copies, main one first (default "0"); a number is a cdcl setting on the
#                     CNF of the rules, "raw" setting 0 on a CNF that bvblast -raw makes itself
#   NTFH_HELPER_KB    address space each copy but the main one may use (ulimit -v, KB); a helper
#                     that runs out stops alone ("Y: out of memory growing a Vec") and the
#                     others go on (default 1000000)
#   NTFH_SOLO_BYTES   a CNF larger than this gets the main copy only (default 200000000)
set -u
P=$1
W=$2
B=${NTFH_BIN:-$(cd "$(dirname "$0")" && pwd)}
SETTINGS=${NTFH_SETTINGS:-0}
HELPER_KB=${NTFH_HELPER_KB:-1000000}
SOLO=${NTFH_SOLO_BYTES:-200000000}
mkdir -p "$W" || exit 1

"$B/bvblast" "$P" "$W/f.cnf" "$W/f.map" > /dev/null
rc=$?
if [ $rc -ne 0 ]; then
    echo unknown
    exit $rc
fi
size=$(stat -c %s "$W/f.cnf")
read -r -a copies <<< "$SETTINGS"
if [ "$size" -gt "$SOLO" ]; then
    copies=("${copies[0]}")
fi

set -m                       # each copy in a process group of its own, so it can be stopped whole
declare -A who               # pid -> index of the copy
for i in "${!copies[@]}"; do
    s=${copies[$i]}
    lim=unlimited
    if [ "$i" -gt 0 ]; then lim=$HELPER_KB; fi
    if [ "$s" = raw ]; then
        ( ulimit -v "$lim"
          "$B/bvblast" -raw "$P" "$W/r$i.cnf" "$W/r$i.map" > /dev/null || exit 3
          exec "$B/cdcl" "$W/r$i.cnf" "$W/p$i.lrat" 0 > "$W/o$i.txt" ) &
    else
        ( ulimit -v "$lim"
          exec "$B/cdcl" "$W/f.cnf" "$W/p$i.lrat" "$s" > "$W/o$i.txt" ) &
    fi
    who[$!]=$i
done

answer=unknown
code=0
left=${#who[@]}
while [ "$left" -gt 0 ]; do
    wait -n -p done_pid
    rc=$?
    left=$((left - 1))
    [ -n "${done_pid:-}" ] || continue
    i=${who[$done_pid]}
    unset "who[$done_pid]"
    if [ $rc -eq 10 ] || [ $rc -eq 20 ]; then
        for pid in "${!who[@]}"; do kill -KILL -- "-$pid" 2> /dev/null; done
        wait 2> /dev/null
        s=${copies[$i]}
        if [ "$s" = raw ]; then cnf=$W/r$i.cnf; map=$W/r$i.map; else cnf=$W/f.cnf; map=$W/f.map; fi
        echo "$s $cnf $map $W/p$i.lrat $W/o$i.txt" > "$W/winner.txt"
        if [ $rc -eq 10 ]; then answer=sat; else answer=unsat; fi
        code=$rc
        for j in "${!copies[@]}"; do      # the losers' files can be large
            if [ "$j" != "$i" ]; then rm -f "$W/p$j.lrat" "$W/o$j.txt" "$W/r$j.cnf" "$W/r$j.map"; fi
        done
        break
    fi
done
echo $answer
exit $code
