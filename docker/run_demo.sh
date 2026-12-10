#!/bin/bash
# Headless replication demo for corridor_navigation. Prints "[demo] RESULT: PASS|FAIL".
set -u
SRC=/ws/src/corridor_navigation
SHARE=$(ros2 pkg prefix corridor_bringup)/share/corridor_bringup/maps
DEMO_MAPS=${DEMO_MAPS:-"small_rooms/room_map_8 small_rooms/room_map_3 small_rooms/room_map_6 small_rooms/room_map_9 large_rooms/map_1 large_rooms/map_7 large_rooms/map_2 large_rooms/map_18"}
QUERIES=${QUERIES:-15}
SEED=${SEED:-0}
RUN_TESTS=${RUN_TESTS:-1}
OUT=/tmp/demo; mkdir -p $OUT

echo "[demo] ===== 1. offline corridor generation benchmark (all bundled maps) ====="
python3 $SRC/docker/bench_corridor_gen.py $SHARE | tee $OUT/bench.txt
BENCH_RC=${PIPESTATUS[0]}

echo "[demo] ===== 2. ROS 2 pipeline (map_server -> corridor_gen -> corridor_planner) ====="
SUMS=()
for m in $DEMO_MAPS; do
  echo "[demo] --- map $m ---"
  timeout 600 ros2 launch $SRC/docker/demo.launch.py map_yaml:=$SHARE/$m.yaml map_name:=$m \
      queries:=$QUERIES seed:=$SEED > $OUT/$(echo $m | tr / _).log 2>&1
  grep -h "\[client\]" $OUT/$(echo $m | tr / _).log | sed "s/^\[[^]]*\] //" | head -60
  SUMS+=("$(grep -h 'SUMMARY' $OUT/$(echo $m | tr / _).log | sed 's/.*SUMMARY/SUMMARY/')")
done

echo "[demo] ===== 3. colcon test (upstream lint tests) ====="
if [ "$RUN_TESTS" = "1" ]; then
  (cd /ws && colcon test --event-handlers console_direct+ > $OUT/test.log 2>&1; colcon test-result --verbose > $OUT/test-result.txt 2>&1)
  grep -E "^- |Summary" $OUT/test-result.txt | sed 's/^/[demo] test: /'
fi

echo "[demo] ===== summary ====="
grep "BENCH_OK\|ALL " $OUT/bench.txt | sed 's/^/[demo] /'
TOT=0; OK=0; COLL=0
for s in "${SUMS[@]}"; do
  echo "[demo] $s"
  if [[ $s =~ success=([0-9]+)/([0-9]+) ]]; then OK=$((OK+BASH_REMATCH[1])); TOT=$((TOT+BASH_REMATCH[2])); fi
  if [[ $s =~ collisions=([0-9]+) ]]; then COLL=$((COLL+BASH_REMATCH[1])); fi
done
ALLT=$(cat $OUT/*.log | grep -oP '(?<=\[client\] q)\d+: OK=True.*plan_time=\K[\d.]+' | awk '{s+=$1;ss+=$1*$1;n++} END{if(n){m=s/n; printf "%.1f +- %.1f ms (n=%d)", m, sqrt(ss/n-m*m), n}}')
echo "[demo] queries: $OK/$TOT successful, $COLL with path cells in collision; planner-reported planning time $ALLT"
if [ $BENCH_RC -eq 0 ] && [ $TOT -gt 0 ] && [ $((OK*2)) -ge $TOT ]; then
  echo "[demo] RESULT: PASS"; exit 0
else
  echo "[demo] RESULT: FAIL"; exit 1
fi
