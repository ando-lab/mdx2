#!/bin/bash
set -e

# summary reports (executed notebooks; copies are in reports/)
mkdir -p mdx2/reports
cd mdx2/reports
mdx2.report --template map_statistics ../merged_all.nxs  # crystal and symmetry are read from merged_all.nxs
mdx2.report --template visualization ../merged_all.nxs
mdx2.report --template scaling_model ../split_{00..16}/scales_all.nxs
