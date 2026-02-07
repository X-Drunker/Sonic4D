python inference.py \
    --video_path 'assets/fountain.mp4' \
    --stride 2 \
    --out_dir 'experiments' \
    --radius_scale 20 \
    --camera 'target' \
    --mode 'gradual' \
    --mask \
    --fps 10 \
    --video_length 49 \
    --target_pose 0 0 0.6 0 0 \
    --low_gpu_memory_mode True \
    --size_key 'large' \
    --rsv_traj_scale 2 \
    --mic_pattern 'card' \
    --simulation_points 44100

