# gradual mode
python inference.py \
    --video_path './test/videos/p7.mp4' \
    --stride 3 \
    --out_dir experiments \
    --radius_scale 1 \
    --camera 'target' \
    --mode 'gradual' \
    --mask \
    --target_pose 0 0 0.5 0 0 \
    --traj_txt 'test/trajs/fixed.txt' \
    --low_gpu_memory_mode True \
    --video_length 40

# python inference.py \
#     --video_path './test/videos/p7.mp4' \
#     --stride 2 \
#     --out_dir experiments \
#     --radius_scale 1 \
#     --camera 'target' \
#     --mode 'gradual' \
#     --mask \
#     --target_pose 0 0 0.7 0 0 \
#     --traj_txt 'test/trajs/fixed.txt' \
#     --low_gpu_memory_mode True \

# python inference.py \
#     --video_path './test/videos/p7.mp4' \
#     --stride 2 \
#     --out_dir experiments \
#     --radius_scale 1 \
#     --camera 'target' \
#     --mode 'gradual' \
#     --mask \
#     --target_pose 0 0 1.0 0 0 \
#     --traj_txt 'test/trajs/fixed.txt' \
#     --low_gpu_memory_mode True \

# python inference.py \
#     --video_path './test/videos/p7.mp4' \
#     --stride 2 \
#     --out_dir experiments \
#     --radius_scale 2 \
#     --camera 'target' \
#     --mode 'gradual' \
#     --mask \
#     --target_pose 0 0 0.25 0 0 \
#     --traj_txt 'test/trajs/fixed.txt' \
#     --low_gpu_memory_mode True \

# python inference.py \
#     --video_path './test/videos/p7.mp4' \
#     --stride 2 \
#     --out_dir experiments \
#     --radius_scale 5 \
#     --camera 'target' \
#     --mode 'gradual' \
#     --mask \
#     --target_pose 0 0 0.25 0 0 \
#     --traj_txt 'test/trajs/fixed.txt' \
#     --low_gpu_memory_mode True \


# # # # direct mode
# # python inference.py \
# #     --video_path './test/videos/p7.mp4' \
# #     --stride 2 \
# #     --out_dir experiments \
# #     --radius_scale 1 \
# #     --camera 'target' \
# #     --mode 'direct' \
# #     --mask \
# #     --target_pose 0 -30 0.3 0 0 \
# #     --traj_txt 'test/trajs/loop2.txt' \
# #     --low_gpu_memory_mode True \

# # python inference.py \
# #     --video_path './test/videos/p7.mp4' \
# #     --stride 2 \
# #     --out_dir experiments \
# #     --radius_scale 1 \
# #     --camera 'target' \
# #     --mode 'direct' \
# #     --mask \
# #     --target_pose 0 0 0.5 0 0 \
# #     --traj_txt 'test/trajs/loop2.txt' \
# #     --low_gpu_memory_mode True \

# # bullet time
# python inference.py \
#     --video_path './test/videos/p7.mp4' \
#     --stride 2 \
#     --out_dir experiments \
#     --radius_scale 1 \
#     --camera 'target' \
#     --mode 'bullet' \
#     --mask \
#     --target_pose 0 -30 0.3 0 0 \
#     --traj_txt 'test/trajs/loop2.txt' \

# # dolly-zoom mode
# python inference.py \
#     --video_path './test/videos/p7.mp4' \
#     --stride 2 \
#     --out_dir experiments \
#     --radius_scale 1 \
#     --camera 'target' \
#     --mode 'zoom' \
#     --mask \
#     --target_pose 0 0 0.5 0 0 \
#     --traj_txt 'test/trajs/loop2.txt' \
#     --low_gpu_memory_mode True \

# # # direct mode
# python inference.py \
#     --video_path './test/videos/p7.mp4' \
#     --stride 1 \
#     --out_dir experiments \
#     --radius_scale 1 \
#     --camera 'target' \
#     --mode 'direct' \
#     --mask \
#     --target_pose 0 -30 0.3 0 0 \
#     --traj_txt 'test/trajs/loop2.txt' \
#     --low_gpu_memory_mode True 