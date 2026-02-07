import os
from pathlib import Path
import pickle

import torch
import numpy as np
import soundfile as sf
import torchaudio as ta

from groundinggpt.process_video import process_video, load_model
from mm_audio.generate import generate_audio_from_video
from mm_audio.demo import make_video, load_video
from audio_simulation import simulate_binaural_dynamic_scene, normalize_audio, extract_audio
from TrajectoryCrafter.demo_customized import TrajCrafter
from TrajectoryCrafter.models.utils import read_video_frames, save_video
from trajectory import optimize_and_scale_trajectories, arc_length_interpolation, arc_length_interpolation_with_directions

class Sonic4D:
    def __init__(self, opts):
        self.opts = opts
        self.scene = None
        self.grounding = None
        self.trajectory = None
        self.grounding_path = os.path.join(opts.save_dir, f"{opts.video_basename}_grounding.pkl")
        self.raw_audio_path = os.path.join(opts.save_dir, f"{opts.video_basename}.wav")
        self.trajectory_path = os.path.join(opts.save_dir, f"{opts.video_basename}_trajectory.pkl")
        self.processed_video_path = os.path.join(opts.save_dir, "processed.mp4")
        self.video_output_path = os.path.join(opts.save_dir, f"{opts.video_basename}_output.mp4")
        self.video_output_new_path = os.path.join(opts.save_dir, f"{opts.video_basename}_output_new.mp4")
        self.gen_video_path = os.path.join(opts.save_dir, "gen.mp4")
        self.spatial_audio_path = (
            opts.spatial_audio_path
            if opts.spatial_audio_path is not None
            else os.path.join(opts.save_dir, f"{opts.video_basename}_spatial.wav")
        )
        
    def get_grounding(self, frames, grounding_path = None):
        model, tokenizer, image_processor = load_model(self.opts.grounding_ckpt_path)
        prompt = self.opts.grounding_prompt
        output_video_path = os.path.join(self.opts.save_dir, "grounding.mp4")
        self.grounding = process_video(frames, prompt, model, tokenizer, image_processor, visualize_save_path = output_video_path)
        if grounding_path is not None:
            with open(grounding_path, 'wb') as f:
                pickle.dump(self.grounding, f)

    def get_trajectory(self, save_traj = False):
        self.trajectory_crafter = TrajCrafter(self.opts)
        if self.opts.mode == 'gradual' or self.opts.mode == 'fixed':
            self.trajectory = self.trajectory_crafter.infer_gradual(self.opts, self.grounding.original_positions)
        if save_traj:
            with open(self.trajectory_path, 'wb') as f:
                pickle.dump(self.trajectory, f)
        return self.trajectory

    def generate_audio(self, video_path, audio_save_path):
        generate_audio_from_video(video_path, 
                                  output_dir = self.opts.save_dir, 
                                  save_path=audio_save_path,
                                  prompt=self.opts.audio_prompt,
                                  negative_prompt=self.opts.audio_negative_prompt,
                                  skip_video_composite = True)

    def audio_simulation(self, audio_path, save_opt_traj = False):
         # Truncate raw audio to match output video duration
        video_duration = self.opts.video_length / self.opts.fps
        raw_audio, sr = sf.read(audio_path)
        num_samples = int(video_duration * sr)
        if raw_audio.shape[0] > num_samples:
            raw_audio = raw_audio[:num_samples]
        if raw_audio.ndim > 1:
            raw_audio = raw_audio.mean(axis=1)  # Convert to mono if stereo
        sf.write(audio_path, raw_audio, sr)

        source_signal = raw_audio
        source_signal = source_signal.flatten()
        src_traj, rsv_traj, mic_directions = self.trajectory["source_position"], self.trajectory["camera_position"], self.trajectory["mic_direction"]
        src_traj, rsv_traj, room_size = optimize_and_scale_trajectories(src_traj, rsv_traj, size_key = self.opts.size_key, src_scale = self.opts.src_traj_scale, rsv_scale= self.opts.rsv_traj_scale)
        if save_opt_traj:
            trajectory_path = os.path.join(self.opts.save_dir, f"{self.opts.video_basename}_opt_traj.pkl")
            opt_traj = {
                "source_position": src_traj,
                "camera_position": rsv_traj,
                "mic_direction": mic_directions,
                "camera_orientation": self.trajectory["camera_orientation"]
            }
            with open(trajectory_path, 'wb') as f:
                pickle.dump(opt_traj, f)

        if self.opts.simulation_points != 49:
            src_traj = arc_length_interpolation(src_traj, self.opts.simulation_points)
            rsv_traj ,mic_directions = arc_length_interpolation_with_directions(rsv_traj, mic_directions, self.opts.simulation_points)

        simulated_signal = simulate_binaural_dynamic_scene(
            source_signal=source_signal,
            src_traj=src_traj,
            rsv_traj=rsv_traj,
            mic_directions=mic_directions,
            room_size=room_size,
            fs=sr,
            T60=0.5,
            mic_pattern=self.opts.mic_pattern,
        )

        return simulated_signal, sr

    def run(self):
        frames = read_video_frames(
            self.opts.video_path, self.opts.video_length, self.opts.stride, self.opts.max_res
        )
        frames_norm = frames.astype("float32") / 255.0
        save_video(frames_norm, self.processed_video_path, fps=self.opts.fps)
        if self.opts.load_grounding:
            with open(self.grounding_path, 'rb') as f:
                self.grounding = pickle.load(f)
        else:       
            self.get_grounding(frames, grounding_path = None)

        if self.opts.load_trajectory:
            with open(self.trajectory_path, 'rb') as f:
                self.trajectory = pickle.load(f)
        else:
            self.get_trajectory(save_traj = False)
            
        if extract_audio(self.opts.video_path, self.raw_audio_path):
            print(f"Extracted audio from {self.opts.video_path} to {self.raw_audio_path}")
            
        if not Path(self.raw_audio_path).exists() or self.opts.regenerate_audio: 
            self.generate_audio(self.processed_video_path, self.raw_audio_path)
            
        audio, sr = self.audio_simulation(self.raw_audio_path, save_opt_traj = False)
        audio = normalize_audio(audio, type="mono")

        sf.write(self.spatial_audio_path, audio, sr)
        video_info = load_video(self.gen_video_path, duration_sec=8)
        
        make_video(video_info=video_info, audio=audio.T, output_path=self.video_output_path, sampling_rate=sr)

        raw_audio, sr = ta.load(self.raw_audio_path)
        make_video(video_info=video_info, audio=raw_audio, output_path=os.path.join(self.opts.save_dir, f"{self.opts.video_basename}_raw.mp4"), sampling_rate=sr)
    
    def run_audio_simulation(self):
        with open(self.trajectory_path, 'rb') as f:
            self.trajectory = pickle.load(f)
        
        if not Path(self.raw_audio_path).exists() or self.opts.regenerate_audio:
            self.generate_audio(self.opts.video_path, self.raw_audio_path) 

        # Perform audio simulation
        audio, sr = self.audio_simulation(self.raw_audio_path)
        audio = normalize_audio(audio, type="mono")
        sf.write(self.spatial_audio_path, audio, sr)

        video_info = load_video(self.gen_video_path, duration_sec=8)
        
        make_video(video_info=video_info, audio=audio.T, output_path=self.video_output_new_path, sampling_rate=sr)