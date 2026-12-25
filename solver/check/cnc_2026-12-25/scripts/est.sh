#!/bin/bash
# check the sampling estimate against the full runs (t = 21 to 23), then t = 23 with more cubes
cd .; O=timings/est; mkdir -p $O; D=../../cnc.py
run() { # name formula cubes sample seed
  python3 $D $2 /tmp/est_$1 --cubes $3 --sample $4 --seed $5 --jobs 4 --bin bin > $O/out_$1.txt 2>&1; cp /tmp/est_$1/result.json $O/$1.json; rm -rf /tmp/est_$1; }
run t21_s1 p21_406.cnf 1500 100 1
run t21_s2 p21_406.cnf 1500 100 2
run t22_s1 p22_464.cnf 2500 100 1
run t22_s2 p22_464.cnf 2500 100 2
run t23_s1 p23_508.cnf 5000 100 1
run t23_s2 p23_508.cnf 5000 200 2
run t23_c20k p23_508.cnf 20000 200 1
echo done > $O/done
