#!/usr/bin/env bash

# Just a small check for the version of light_quake_visualizer
version_to_check=$(light_quake_visualizer --version | awk '{print $NF}')  # Get the version from the command
target_version="0.3.2"

# Compare versions using sort
if [[ $(echo -e "$version_to_check\n$target_version" | sort -V | head -n 1) == "$target_version" ]]; then
    # Do nothing if the version is sufficient
    :
else
    # Raise an error if the version is too low
    echo "Error: Version is too low. Please update to a version greater than $target_version."
    exit 1  # Exit with a non-zero status to indicate an error
fi



file_bm_pn=$1

zoom=4.5
view=3D_view_myanmar_from_Southb.pvcc
rel=1.35
scalar_bar="0.91 0.35 160"
win_size="2400 800"
time="i-1"
contour_args="file_index=0 var=RT contour=black,4,0,max,5"
vtk_meshes="CCTV.vtk red 1;NPW.vtk blue 1;nuc.vtk black 1"

mkdir output

light_quake_visualizer $file_bm_pn --variable P_n --cmap vik  --color_range "-2e6 2e6" --zoom $zoom --window $win_size --output Pn{time:.1f} --time "5;10" --view camera_from_east.pvcc --vtk_meshes "$vtk_meshes"

image_combiner --inputs output/Pn5.0.png output/Pn10.0.png \
               --rel 0.4 0.65 \
               --output output/Snapshots_bm_pn_east.png \
               --col 1

convert output/Snapshots_bm_pn_east.png -background white -alpha remove -alpha off output/Snapshots_bm_pn_east.png
