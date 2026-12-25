#!/bin/bash
# sampling estimates for t = 24 to 28 (n = q + 1; 28 is the open case, conjectured unsatisfiable)
cd .; O=timings/est2; mkdir -p $O; D=../../cnc.py
run() { # name formula cubes sample timeout
  python3 $D $2 /tmp/est_$1 --cubes $3 --sample $4 --seed 1 --timeout $5 --jobs 4 --bin bin > $O/out_$1.txt 2>&1; cp /tmp/est_$1/result.json $O/$1.json; cp /tmp/est_$1/cubes $O/$1.cubes 2>/dev/null; gzip -f $O/$1.cubes; rm -rf /tmp/est_$1; }
run t24 p24_594.cnf 20000 200 1200
run t25 p25_608.cnf 20000 200 1200
run t26 p26_644.cnf 40000 200 1200
run t27 p27_700.cnf 100000 200 1800
run t28 p28_744.cnf 200000 200 1800
echo done > $O/done
