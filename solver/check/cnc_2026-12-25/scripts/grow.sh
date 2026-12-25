#!/bin/bash
# cost against the number of cubes (t = 21), then t = 23 at n = 508
cd .; O=timings/grow; mkdir -p $O
for a in "21 406 750" "21 406 3000"; do set -- $a
  python3 bin/cnc.py p$1_$2.cnf /tmp/gr_$1_$3 --cubes $3 --jobs 4 --quiet > $O/out_t$1_c$3.txt; cp /tmp/gr_$1_$3/result.json $O/t$1_c$3.json; rm -rf /tmp/gr_$1_$3
done
echo half > $O/half
python3 pdw_cnf.py 508 23 p23_508.cnf
python3 bin/cnc.py p23_508.cnf /tmp/gr_23 --cubes 5000 --jobs 4 --quiet > $O/out_t23_c5000.txt; cp /tmp/gr_23/result.json $O/t23_c5000.json; rm -rf /tmp/gr_23
echo done > $O/done
