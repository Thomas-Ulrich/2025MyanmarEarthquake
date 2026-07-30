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



file_bm=$1
#file_ref=$2
#file_diff=$3
file_bm_SR=$2

#fileSR=$2
#fileVrVs=$3
#output_prefix=$4

zoom=3.2
#view=normal-flip
#view=normal
view=3D_view_myanmar_from_Southb.pvcc
rel=0.35
scalar_bar="0.91 0.35 160"
win_size="800 2400"
# 600"
time="i-1"
contour_args="file_index=0 var=RT contour=black,4,0,max,5"
vtk_meshes="CCTV.vtk red 1;NPW.vtk blue 1;nuc.vtk black 1"

mkdir output
# Slip, Peak slip rate, Vr, Vr_over_Vs, stress drop.
light_quake_visualizer $file_bm        --variable ASl              --cmap davos_r0  --color_range "0 6.0"     --zoom $zoom --window $win_size --output ASl_bm         --time $time --view $view --contour "$contour_args" --vtk_meshes "$vtk_meshes"
#light_quake_visualizer $file_ref        --variable ASl              --cmap davos_r0  --color_range "0 8.0"     --zoom $zoom --window $win_size --output ASl_ref         --time $time --view $view --contour "$contour_args" --vtk_meshes "$vtk_meshes"
#light_quake_visualizer $file_diff        --variable ASl              --cmap broc  --color_range "-3.0 3.0"     --zoom $zoom --window $win_size --output ASl_diff         --time $time --view $view  --vtk_meshes "$vtk_meshes"
light_quake_visualizer $file_bm        --variable Vr_kms           --cmap lapaz_r0  --color_range "0 6"       --zoom $zoom --window $win_size --output Vr_bm          --time $time --view $view --vtk_meshes "$vtk_meshes"
#light_quake_visualizer $file_ref        --variable Vr_kms           --cmap lapaz_r0  --color_range "0 6"       --zoom $zoom --window $win_size --output Vr_ref          --time $time --view $view --vtk_meshes "$vtk_meshes"

# Slip rate
light_quake_visualizer $file_bm_SR --variable SR --cmap magma_r0  --color_range "0 2.0" --zoom $zoom --window $win_size --output SR{time:.1f} --time "5;10;15;20;30;50;85" --view $view --vtk_meshes "$vtk_meshes"
light_quake_visualizer $file_bm_SR --variable P_n --cmap vik  --color_range "-2e6 2e6" --zoom $zoom --window $win_size --output Pn{time:.1f} --time "5;10;15;20;30;50;85" --view $view --vtk_meshes "$vtk_meshes"

# Combine everything together
image_combiner --inputs output/ASl_bm.png output/Vr_bm.png \
                        output/SR5.0.png output/SR10.0.png output/SR15.0.png output/SR20.0.png output/SR30.0.png output/SR50.0.png output/SR85.0.png \
               --rel $rel 0.3 \
               --output output/Snapshots_bm.png \
               --col 12

convert output/Snapshots_bm.png -background white -alpha remove -alpha off output/Snapshots_bm.png
