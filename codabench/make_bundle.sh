#!/bin/bash
# Rebuild the Codabench bundle zip (competition.yaml at the zip root).
set -e; cd "$(dirname "$0")/bundle"
rm -f ../plantmetbench_codabench_bundle.zip
zip -qr ../plantmetbench_codabench_bundle.zip competition.yaml logo.png pages scoring_program reference_data input_data
cd ..; zip -qr plantmetbench_starting_kit.zip starting_kit
unzip -l plantmetbench_codabench_bundle.zip
