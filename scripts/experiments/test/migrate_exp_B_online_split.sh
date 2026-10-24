#!/bin/bash
# ONE-OFF migration (10-11): results of exp_B/02_NLW_MLP_online -> 02_NLW_MLP_eta + 03_NLW_MLP_online
#   - moves the unit folders (unit names unchanged)
#   - fixes [job] series and the task index (unit) in every info file to the new series layout:
#       02_NLW_MLP_eta:     training tasks 0-3 (eta0, eta5e4, eta1e3, eta5e3; unchanged)
#       03_NLW_MLP_online:  training tasks 0-2 (s1-s3, were 4-6), rollout weather 0-2 / climate 3-5
#
# Run once from the repo root, on the HPC AND locally:   bash scripts/experiments/test/migrate_exp_B_online_split.sh

set -euo pipefail

cd results/exp_B
[ -d 02_NLW_MLP_online ] || { echo "results/exp_B/02_NLW_MLP_online not found - nothing to migrate"; exit 0; }
mkdir -p 02_NLW_MLP_eta 03_NLW_MLP_online


# Online seeds -> 03_NLW_MLP_online (BEFORE the eta units: their glob would match these too)
for k in 1 2 3; do
    u=planck_w064_h2_eta5e4_seg20_s$k
    d=03_NLW_MLP_online/$u
    mv 02_NLW_MLP_online/$u 03_NLW_MLP_online/

    sed -i -e 's/^series = "02_NLW_MLP_online"$/series = "03_NLW_MLP_online"/' -e "s/^unit = [0-9]*$/unit = $((k - 1))/" $d/emulator/info.toml
    sed -i -e 's/^series = "02_NLW_MLP_online"$/series = "03_NLW_MLP_online"/' -e "s/^unit = [0-9]*$/unit = $((k - 1))/" $d/rollout/info_weather.toml
    sed -i -e 's/^series = "02_NLW_MLP_online"$/series = "03_NLW_MLP_online"/' -e "s/^unit = [0-9]*$/unit = $((k + 2))/" $d/rollout/info_climate.toml
done


# Learning rate units -> 02_NLW_MLP_eta (task indices unchanged)
for e in eta0 eta5e4 eta1e3 eta5e3; do
    u=planck_w064_h2_$e
    mv 02_NLW_MLP_online/$u 02_NLW_MLP_eta/
    sed -i 's/^series = "02_NLW_MLP_online"$/series = "02_NLW_MLP_eta"/' 02_NLW_MLP_eta/$u/emulator/info.toml
done


# Old series folder must now be empty (rmdir fails otherwise - then check what is left)
rmdir 02_NLW_MLP_online
echo "Migrated: results/exp_B/02_NLW_MLP_eta ($(ls 02_NLW_MLP_eta | wc -l) units), results/exp_B/03_NLW_MLP_online ($(ls 03_NLW_MLP_online | wc -l) units)"
