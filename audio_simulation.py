import numpy as np
import gpuRIR
from moviepy import VideoFileClip

def simulate_binaural_dynamic_scene(source_signal, src_traj, rsv_traj, mic_directions, room_size=None, T60=None, fs=16000, mic_pattern="card"):
    # Validate trajectory lengths and directions.
    assert len(src_traj) == len(rsv_traj) == len(mic_directions), "Trajectory lengths must match"
    mic_norms = np.linalg.norm(mic_directions, axis=1)
    if np.any(mic_norms == 0):
        raise ValueError("mic_directions contains a zero vector")
    traj_pts = len(src_traj)
    
    # Randomize inter-aural distance.
    ear_distance = np.random.uniform(0.16, 0.18)
    
    # Compute left/right ear positions.
    mic_directions_norm = mic_directions / mic_norms[:, None]
    right_ear_pos = rsv_traj + 0.5 * ear_distance * mic_directions_norm
    left_ear_pos = rsv_traj - 0.5 * ear_distance * mic_directions_norm
    
    # Room acoustics.
    if room_size is not None:
        room_sz = np.array(room_size)
    else:
        room_sz = np.array([200, 200, 200])

    if T60 is None: 
        T60 = np.random.uniform(0.3, 0.6)
    abs_weights = [1.0]*6
    beta = gpuRIR.beta_SabineEstimation(room_sz, T60, abs_weights)
    
    # RIR time parameters.
    att_diff, att_max = 15.0, 60.0
    Tdiff = gpuRIR.att2t_SabineEstimator(att_diff, T60) if T60 > 0 else 0.0
    Tmax = gpuRIR.att2t_SabineEstimator(att_max, T60) if T60 > 0 else 0.1
    nb_img = gpuRIR.t2n(Tdiff, room_sz) if T60 > 0 else 0
    
    # Generate per-frame RIRs.
    RIRs = []
    if mic_pattern == "card":
        for i in range(traj_pts):
            rir = gpuRIR.simulateRIR(
                room_sz, beta, 
                src_traj[i].reshape(1,3),
                np.stack([left_ear_pos[i], right_ear_pos[i]]),
                nb_img, Tmax, fs,
                orV_rcv=np.array([-mic_directions_norm[i], mic_directions_norm[i]]),
                mic_pattern="card"
            )
            RIRs.append(rir[0])
    elif mic_pattern == "omni":
        for i in range(traj_pts):
            rir = gpuRIR.simulateRIR(
                room_sz, beta, 
                src_traj[i].reshape(1,3),
                np.stack([left_ear_pos[i], right_ear_pos[i]]),
                nb_img, Tmax, fs,
                mic_pattern="omni"
            )
            RIRs.append(rir[0])
    
    # Block-wise convolution aligned to trajectory time stamps.
    signal_len = len(source_signal)
    time_stamps = np.linspace(0, signal_len/fs, traj_pts+1)
    sample_indices = (time_stamps * fs).astype(int)
    sample_indices[-1] = signal_len
    
    binaural = np.zeros((signal_len, 2))
    for i in range(traj_pts):
        start = sample_indices[i]
        end = sample_indices[i+1]
        block = source_signal[start:end]
        
        if len(block) == 0:
            continue
            
        # Convolve block with left/right RIR.
        left_ir = RIRs[i][0]
        right_ir = RIRs[i][1]
        
        conv_left = np.convolve(block, left_ir, mode='full')
        conv_right = np.convolve(block, right_ir, mode='full')
        
        # Clip to output length.
        conv_len = len(conv_left)
        write_end = start + conv_len
        if write_end > signal_len:
            conv_left = conv_left[:signal_len-start]
            conv_right = conv_right[:signal_len-start]
            write_end = signal_len
        
        binaural[start:write_end, 0] += conv_left
        binaural[start:write_end, 1] += conv_right
    
    return binaural

def normalize_audio(audio, type="mono"):
    """Normalize mono or binaural audio to peak amplitude 1.0."""
    if type == "mono":
        max_val = np.max(np.abs(audio))
        if max_val > 0:
            normalized_audio = audio / max_val
        else:
            normalized_audio = audio
    elif type == "binaural":
        normalized_audio = np.zeros_like(audio)
        for channel in range(audio.shape[1]):
            max_val = np.max(np.abs(audio[:, channel]))
            if max_val > 0:
                normalized_audio[:, channel] = audio[:, channel] / max_val
    else:
        raise ValueError("Invalid type. Supported values are 'mono' and 'binaural'.")

    return normalized_audio

def extract_audio(video_path, audio_path):

    video = VideoFileClip(video_path)
    if video.audio is None:
        print("No audio stream found in the video.")
        return

    video.audio.write_audiofile(audio_path, codec='pcm_s16le')
    print(f"Audio extracted and saved to: {audio_path}")