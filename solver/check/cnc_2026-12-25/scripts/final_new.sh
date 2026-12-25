#!/bin/bash
# the new pipeline again, final build, same cube counts
cd .; O=timings/final; mkdir -p $O
for a in "19 348 400" "20 390 1000" "21 406 1500" "22 464 2500"; do set -- $a
  python3 bin/cnc.py p$1_$2.cnf /tmp/fin_$1 --cubes $3 --jobs 4 --quiet > $O/out_t$1.txt; cp /tmp/fin_$1/result.json $O/new_t$1.json; rm -rf /tmp/fin_$1
done
python3 bin/cnc.py p19_348.cnf /tmp/fin_one --cubes 400 --jobs 4 --quiet --one-proof > $O/out_one_t19.txt; cp /tmp/fin_one/result.json $O/new_one_proof_t19.json; rm -rf /tmp/fin_one
echo done > $O/done
