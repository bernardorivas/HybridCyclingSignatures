#!/usr/bin/env bash
# Runs E1_check_component_rule.jl on the two noise segments where mode curve and the package differ, after the E1 chain has finished.
set -o pipefail
export JULIA_NUM_THREADS=1 OMP_NUM_THREADS=1
until ! tmux has-session -t cha-e1-chain 2>/dev/null; do sleep 15; done
mkdir -p /home/bernardo/Work/Projects/hybrid-cycling-signatures/code/experiments_planned/outputs/curve_hypothesis_audit_2026-11-18/E1/component_rule_check
/home/bernardo/.juliaup/bin/julia --project=/home/bernardo/Work/Projects/hybrid-cycling-signatures/code/period_doubling/julia /home/bernardo/Work/Projects/hybrid-cycling-signatures/code/experiments_planned/curve_hypothesis_audit/families/E1_check_component_rule.jl --clouds-dir /home/bernardo/Work/Projects/hybrid-cycling-signatures/code/experiments_planned/outputs/integrate_fire_benchmark_2026-11-17/clouds --space-dir /home/bernardo/Work/Projects/hybrid-cycling-signatures/code/experiments_planned/outputs/integrate_fire_benchmark_2026-11-17/comparison_space --space-base tube --boxsize 0.04 --sb-radius 1 --C 0.3183098861837907 --r-max 0.3 --segments a4_noise_N0256_sigma0p0080:77:192,a4_noise_N0256_sigma0p0160:77:192 --out /home/bernardo/Work/Projects/hybrid-cycling-signatures/code/experiments_planned/outputs/curve_hypothesis_audit_2026-11-18/E1/component_rule_check/component_rule_check.json
