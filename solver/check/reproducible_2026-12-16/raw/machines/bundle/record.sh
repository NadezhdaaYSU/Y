#!/bin/sh
# record.sh: records the bundle's five @reproducible programs on this machine (run in the bundle folder).
Y=./Y
$Y values.ysu --record=values_native.yrun; echo "exit $?"
$Y values.ysu --record=values_jit.yrun --jit; echo "exit $?"
z9() { for i in 1 2 3 4 5 6 7 8 9; do printf -- '--arg=zeros:%s ' "$1"; done; }
$Y kvalues.ysu --record=kvalues.yrun --kernel=values --grid=3907 --block=256 $(z9 1000000) --arg=1000000; echo "exit $?"
$Y kinline.ysu --record=kinline.yrun --kernel=inline_values --grid=782 --block=256 --arg=x.bin --arg=y.bin --arg=k.bin --arg=xd.bin --arg=yd.bin $(z9 200000) --arg=200000; echo "exit $?"
$Y scale.ysu --record=scale.yrun --kernel=scale --grid=3907 --block=256 --arg=terms.bin --arg=zeros:1000000 --arg=1000000; echo "exit $?"
$Y sum.ysu --record=sum.yrun --kernel=total --grid=3907 --block=256 --arg=terms.bin --arg=zeros:3 --arg=zeros:1 --arg=1000000; echo "exit $?"
$Y sum_big.ysu --record=sum_big.yrun --kernel=total --grid=3907 --block=256 --arg=terms.bin --arg=zeros:3 --arg=zeros:1 --arg=1000000; echo "exit $?"
