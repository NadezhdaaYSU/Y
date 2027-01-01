#!/bin/bash
# run_all.sh JOBS : run every case that has no verified line in log/ yet (balanced cases first); safe to stop and start again
cd "$(dirname "$0")"; J=${1:-4}; mkdir -p log keep tmp /dev/shm/run
done_ids(){ awk '/UNSAT/ && /Y=s_VERIFIED/ && /Rocq16=s_VERIFIED/{print $1}' log/$1.log 2>/dev/null; }
awk 'FILENAME==ARGV[1]{d[$1]=1;next} !($1 in d){print $1}' <(done_ids b) <(cut -d' ' -f1 b.txt) | xargs -r -P$J -L1 bash ./oneb.sh >> log/b.log 2>> log/berr
awk 'FILENAME==ARGV[1]{d[$1" "$2]=1;next} !(($1" "$2) in d)' <(done_ids f1 | sed 's/^/f1 /'; done_ids e | sed 's/^/e /') todo.txt | xargs -r -P$J -L1 bash -c 'bash ./one.sh $0 $1 >> log/$0.log 2>> log/err'
