#!/bin/sh
# Compile every case in DIR with ptxas -O3 and -O0, for gpu_run.py on a machine
# without ptxas: cubins.sh DIR ARCH.  JOBS (default 10) at a time.  A case
# ptxas refuses stops the script.
set -eu
dir=$1
arch=$2
cd "$dir"
for m in O3 O0; do
  sed '/^$/d' cases.txt | xargs -P "${JOBS:-10}" -I CASE ptxas "-arch=$arch" "-$m" CASE.ptx -o "CASE.$m.cubin"
done
printf '%s, -arch=%s\n' "$(ptxas --version | tail -1)" "$arch" > cubins.txt
