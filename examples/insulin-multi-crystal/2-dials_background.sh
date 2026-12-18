#!/bin/bash
set -e

DATADIR="${DATADIR:-/path/to/insulin}"  # folder with the extracted images (Zenodo 10515006)

cd dials
for sub in {1..2}_bkg; do
    mkdir -p $sub
    cd $sub
    dials.import template="${DATADIR}/insulin_${sub}_1_####.cbf" image_range=1,360
    dials.generate_mask imported.expt untrusted.circle=1264,1242,50
    dials.apply_mask imported.expt input.mask=pixels.mask output.experiments=imported.expt
    cd ..
done