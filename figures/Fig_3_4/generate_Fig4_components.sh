#!/bin/bash
# offsets
set -xe
best=0080
outputpath=extracted_output
outputpath=../Myanmar_Dynamic/data_fig4_ensemble/extracted_output
outputpath_RT=../Myanmar_Dynamic/data_fig3_preferred_model
path2figures=..

# On LUMI_G
# singularity exec -B $(pwd) rapid_eq_lumi.sif python 2025MyanmarEarthquake/figures/Fig_4a_fault_offsets/compare_offsets.py extracted_output/dyn_0 tmp/offsets.csv 0080
python ../2025MyanmarEarthquake/figures/Fig_4a_fault_offsets/compare_offsets.py $outputpath/dyn_0 offsets.csv $best
#redyn metrics fault-offsets extracted_output/dyn_0 --bestmodel 0080 Myanmar_sentinel2_offset_latlon_v2.csv

# moment rate
ln -sf $path2figures/Fig_4b_moment_rate/MomentRateObs/ .
python $path2figures/Fig_4b_moment_rate/plot_moment_rate.py $outputpath/ --best $best 

#NPW
python $path2figures/Fig_4c_NPW/plot_NPW_comparison.py $path2figures/Fig_4c_NPW/strong_motion_data/ $outputpath $best

#CCTV
mkdir -p tmp
ln -sf $path2figures/../../seissol_setup/files_myanmar_m11/Latour.txt tmp
ln -sf $path2figures/../../seissol_setup/files_myanmar_m11/Kearse_and_Kaneko.csv tmp

python $path2figures/Fig_4de_CCTV_analysis/compare_CCTV.py $outputpath/dyn_0 --best $best --align --plot

#CCTV strike-slip vs dip slip
python $path2figures/Fig_4de_CCTV_analysis/compare_CCTV.py $outputpath/dyn_$best --align --strike_vs

# Back projection
python $path2figures/Fig_4fg_S34_bp_analysis/rupture_time_analysis.py --fault $outputpath_RT/dyn_$best*t-fault.xdmf


mkdir -p figures_for_fig4
mv figures/comparison_offset_all_models.svg figures_for_fig4
mv figures/moment_rate.svg figures_for_fig4
mv figures/NPW_comparison.svg figures_for_fig4
mv figures/CCTV_comparison.svg figures_for_fig4
mv CCTV_comparison_strike_vs_dip_slip.svg figures_for_fig4

realpath figures_for_fig4
