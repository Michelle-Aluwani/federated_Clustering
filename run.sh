#!/bin/bash

SERIAL_BIN=./serial_main
PAR_BIN=./par_main
THREADS=(2 4 6 8 10 12 16)
RESULTS_FILE=results.txt

> $RESULTS_FILE

echo "============================================"
echo " Running Serial K-means"
echo "============================================"

SERIAL_OUTPUT=$(${SERIAL_BIN} 2>&1)
echo "$SERIAL_OUTPUT"

SERIAL_TIME=$(echo "$SERIAL_OUTPUT" | grep -oE "Serial K-means Time: [0-9]+\.[0-9]+" | grep -oE "[0-9]+\.[0-9]+")
SERIAL_ACC=$(echo "$SERIAL_OUTPUT"  | grep -oE "Testing Accuracy: [0-9]+\.[0-9]+"   | grep -oE "[0-9]+\.[0-9]+")
SERIAL_ITERS=$(echo "$SERIAL_OUTPUT" | grep -oE "Iterations: [0-9]+" | grep -oE "[0-9]+")

echo ""
echo "Serial Time: ${SERIAL_TIME}s  Accuracy: ${SERIAL_ACC}%  Iterations: ${SERIAL_ITERS}"
echo ""

declare -A PAR_TIMES
declare -A PAR_ACCS
declare -A PAR_ITERS

echo "============================================"
echo " Running Parallel K-means"
echo "============================================"

for NP in "${THREADS[@]}"; do
    echo "--- Running with ${NP} processes ---"
    PAR_OUTPUT=$(mpirun -np ${NP} ${PAR_BIN} 2>&1)
    echo "$PAR_OUTPUT"

    PAR_TIME=$(echo "$PAR_OUTPUT" | grep -oE "Parallel time: [0-9]+\.[0-9]+" | grep -oE "[0-9]+\.[0-9]+")
    PAR_ACC=$(echo "$PAR_OUTPUT"  | grep -oE "Testing Accuracy: [0-9]+\.[0-9]+" | grep -oE "[0-9]+\.[0-9]+")
    PAR_ITERS=$(echo "$PAR_OUTPUT" | grep -oE "Iterations: [0-9]+" | grep -oE "[0-9]+")

    PAR_TIMES[$NP]=$PAR_TIME
    PAR_ACCS[$NP]=$PAR_ACC
    PAR_ITERS[$NP]=$PAR_ITERS

    echo "Processes: ${NP}  Time: ${PAR_TIME}s  Accuracy: ${PAR_ACC}%  Iterations: ${PAR_ITERS}"
    echo ""
done

echo ""
echo "============================================"
echo " Results Table"
echo "============================================"

printf "%-12s %-12s %-14s %-12s %-10s\n" "Processes" "Time (s)" "Accuracy (%)" "Iterations" "Speedup"
printf "%-12s %-12s %-14s %-12s %-10s\n" "---------" "--------" "------------" "----------" "-------"
printf "%-12s %-12s %-14s %-12s %-10s\n" "Serial" "${SERIAL_TIME}" "${SERIAL_ACC}" "${SERIAL_ITERS}" "1.00"

for NP in "${THREADS[@]}"; do
    PAR_TIME=${PAR_TIMES[$NP]}
    PAR_ACC=${PAR_ACCS[$NP]}
    PAR_IT=${PAR_ITERS[$NP]}

    if [ -z "$PAR_TIME" ] || [ "$PAR_TIME" = "0" ] || [ "$PAR_TIME" = "0.00" ]; then
        SPEEDUP="N/A"
    else
        SPEEDUP=$(awk -v s="$SERIAL_TIME" -v p="$PAR_TIME" 'BEGIN { printf "%.2f", s/p }')
    fi

    printf "%-12s %-12s %-14s %-12s %-10s\n" \
        "${NP}" \
        "${PAR_TIME:-N/A}" \
        "${PAR_ACC:-N/A}" \
        "${PAR_IT:-N/A}" \
        "${SPEEDUP}"
done

echo ""
