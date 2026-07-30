#!/bin/bash
# offsets
set -xe
best=0080
# On LUMI_G
# singularity exec -B $(pwd) rapid_eq_lumi.sif python 2025MyanmarEarthquake/figures/Fig_4a_fault_offsets/compare_offsets.py extracted_output/dyn_0 tmp/offsets.csv 0080
python ../2025MyanmarEarthquake/figures/Fig_4a_fault_offsets/compare_offsets.py extracted_output/dyn_0 offsets.csv $best
#redyn metrics fault-offsets extracted_output/dyn_0 --bestmodel 0080 Myanmar_sentinel2_offset_latlon_v2.csv

# moment rate
ln -sf ../2025MyanmarEarthquake/figures/Fig_4b_moment_rate/MomentRateObs/ .
python ../2025MyanmarEarthquake/figures/Fig_4b_moment_rate/plot_moment_rate.py extracted_output --best $best 

#NPW
python ../2025MyanmarEarthquake/figures/Fig_4c_NPW/plot_NPW_comparison.py ../2025MyanmarEarthquake/figures/Fig_4c_NPW/strong_motion_data/ extracted_output $best

#CCTV
python ../2025MyanmarEarthquake/figures/Fig_4de_CCTV_analysis/compare_CCTV.py extracted_output/dyn_0 --best $best --align --plot

#CCTV strike-slip vs dip slip
python ../2025MyanmarEarthquake/figures/Fig_4de_CCTV_analysis/compare_CCTV.py extracted_output/dyn_$best --align --strike_vs

# Back projection
python ../2025MyanmarEarthquake/figures/Fig4fg_bp_analysis/rupture_time_analysis.py --fault extracted_output/dyn_$best*-fault.xdmf

mkdir -p figures_for_fig4
mv figures/comparison_offset_all_models.svg figures_for_fig4
mv figures/moment_rate.svg figures_for_fig4
mv figures/NPW_comparison.svg figures_for_fig4
mv figures/CCTV_comparison.svg figures_for_fig4
mv CCTV_comparison_strike_vs_dip_slip.svg figures_for_fig4

realpath figures_for_fig4
