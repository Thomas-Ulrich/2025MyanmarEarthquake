light_quake_visualizer "../seissol_outputs/data_fig5_bimaterial_model/Vp_extracted.xdmf;../seissol_outputs/data_fig5_bimaterial_model/dyn_0034_coh0.25_1.0_B1.0_C0.2_R0.75_final-fault.xdmf" --var "group;ASl" --time "i-1" --cmap "winter;seismic" --view view_south_for_volume.pvcc --clip "0 -250e3 0 0 -1 0" "1;0" --output 3D_clipped --color_range "0 2;-1e20 1e20" --window 1600 1600 --zoom 1.6
convert output/3D_clipped.png -transparent white output/3D_clipped.png

